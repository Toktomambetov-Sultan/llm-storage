import time

import pytest

from brain.evals import QUESTIONS, SESSIONS, score


def test_score_rules():
    assert score("Your dog is called Pixel.", [["pixel"]])
    assert not score("I don't know.", [["pixel"]])
    assert score("It's on March 14.", [["14"], ["march"]])
    assert not score("It's in March.", [["14"], ["march"]])
    assert score("I don’t know your cat's name.", [["don't know"]]), "curly apostrophes count"
    stale = {"words": ["berlin"], "unless": ["moved"]}
    assert not score("You live in Berlin. Also Lisbon?", [["lisbon"]], stale), "the old fact as current is wrong"
    assert score("You moved from Berlin to Lisbon.", [["lisbon"]], stale)


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("BRAIN_DATA", str(tmp_path))
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    import importlib

    from brain import config
    importlib.reload(config)
    from brain import server
    importlib.reload(server)
    server.init_state(load_model=False)
    server.S.agent.demo.delay = 0
    from fastapi.testclient import TestClient

    with TestClient(server.app) as c:
        yield c, tmp_path


def wait_done(c, rid, timeout=60):
    t0 = time.time()
    while time.time() - t0 < timeout:
        d = c.get(f"/api/evals/{rid}").json()
        if d["status"] != "running":
            return d
        time.sleep(0.1)
    raise AssertionError("benchmark did not finish")


def test_benchmark_runs_isolated_and_reports(client):
    c, tmp = client
    info = c.get("/api/evals").json()
    assert info["runs"] == [] and info["estimate"]["questions"] == len(QUESTIONS)

    run = c.post("/api/evals").json()
    assert c.post("/api/evals").status_code == 409, "one run at a time"
    d = wait_done(c, run["id"])
    assert d["status"] == "done", d.get("error")
    assert d["progress"]["done"] == d["progress"]["total"] == sum(map(len, SESSIONS)) * 2 + len(QUESTIONS) * 2
    assert len(d["questions"]) == len(QUESTIONS)
    s = d["summary"]
    assert set(s["by_condition"]) == {"memory", "baseline"}
    mem, base = s["by_condition"]["memory"], s["by_condition"]["baseline"]
    # the demo engine answers from recalled notes, so memory must find most facts
    assert mem["correct"] >= len(QUESTIONS) // 2, [(q["q"], q["memory"]["answer"]) for q in d["questions"]]
    # memory sends far less than the whole history
    assert mem["avg_context_tokens"] < base["avg_context_tokens"]
    assert s["notes"] > 0

    # the user's own memory and chats are untouched, and the work folder is cleaned up
    assert c.get("/api/memory/notes").json()["total"] == 0
    assert c.get("/api/chats").json() == []
    assert not (tmp / "evals" / run["id"]).exists()

    runs = c.get("/api/evals").json()["runs"]
    assert runs[0]["id"] == run["id"] and "questions" not in runs[0]
    assert c.delete(f"/api/evals/{run['id']}").json()["ok"]
    assert c.get(f"/api/evals/{run['id']}").status_code == 404


def test_benchmark_bad_ids(client):
    c, _ = client
    assert c.get("/api/evals/../secrets").status_code == 404
    assert c.get("/api/evals/ev-0000000000").status_code == 404
    assert c.delete("/api/evals/ev-0000000000").status_code == 404
    assert c.post("/api/evals/stop").json()["ok"] is False


def test_benchmark_among_real_memories_copies_and_leaves_them_alone(client):
    c, tmp = client
    for text in ["My name is Alex and I build sales software.", "I live in Lisbon.", "My dog is called Rex."]:
        assert c.post("/api/memory/notes", json={"content": text}).status_code == 200
    before = {n["id"]: (n["title"], n.get("updated")) for n in c.get("/api/memory/notes").json()["notes"]}
    files = {p.name: p.read_text(encoding="utf-8") for p in (tmp / "memory" / "notes").glob("n-*.md")}
    assert before and c.get("/api/evals").json()["notes"] == len(before)

    run = c.post("/api/evals", json={"background": True}).json()
    assert run["background"] is True
    d = wait_done(c, run["id"])
    assert d["status"] == "done", d.get("error")
    assert d["background_notes"] == len(before)
    assert d["summary"]["notes"] > 0                    # built from the script, the copies not counted
    # recall saw the copies: some memory-condition answers recalled a real note
    real_titles = {t for t, _ in before.values()}
    recalled = {r for q in d["questions"] for r in q["memory"].get("recalled") or []}
    assert recalled & real_titles, recalled
    # the real memory is exactly as it was
    after = {n["id"]: (n["title"], n.get("updated")) for n in c.get("/api/memory/notes").json()["notes"]}
    assert after == before
    assert {p.name: p.read_text(encoding="utf-8") for p in (tmp / "memory" / "notes").glob("n-*.md")} == files
    assert not (tmp / "evals" / run["id"]).exists()


def test_unknown_question_accepts_common_phrasings():
    cat = next(q for q in QUESTIONS if q["cat"] == "unknown")
    for a in ["You haven't mentioned a cat, only Pixel.", "You have not mentioned any cat.", "You never told me about a cat."]:
        assert score(a, cat["expect"]), a


LME_ITEM = {
    "question_id": "t1", "question_type": "knowledge-update", "question": "Which city do I live in now?",
    "answer": "Porto", "question_date": "2023/05/30 (Tue) 10:00",
    "haystack_dates": ["2023/05/20 (Sat) 09:00", "2023/05/01 (Mon) 09:00"],
    "haystack_sessions": [
        [{"role": "user", "content": "I just moved from Lisbon to Porto for my new job."},
         {"role": "assistant", "content": "Congratulations on the move to Porto!"}],
        [{"role": "user", "content": "I live in Lisbon and love the trams."},
         {"role": "assistant", "content": "Lisbon's trams are lovely."}],
    ],
}


def test_longmemeval_and_own_history_suites_run_isolated(client, monkeypatch):
    c, tmp = client
    from brain import benchmarks
    monkeypatch.setattr(benchmarks, "lme_sample", lambda *a, **k: [LME_ITEM])
    run = c.post("/api/evals", json={"suite": "longmemeval"}).json()
    d = wait_done(c, run["id"])
    assert d["status"] == "done", d.get("error")
    assert d["suite"] == "longmemeval" and d["grader"] == "keywords" and len(d["questions"]) == 1
    q = d["questions"][0]
    assert q["gold"] == "Porto" and q["cat"] == "knowledge-update" and "memory" in q and "baseline" in q
    assert d["summary"]["notes"] >= 1, "a memory was built from the sessions"
    assert not list((tmp / "evals").glob("ev-*/")), "the work folders are removed"
    assert benchmarks.lme_sessions(LME_ITEM)[0][0].startswith("2023-05-01"), "sessions in date order"

    # own history: needs questions first
    assert c.post("/api/evals", json={"suite": "own"}).status_code == 400
    monkeypatch.setattr(benchmarks, "own_questions", lambda: [{"q": "What does the shop run on?", "a": "Django", "note": "n-x"}])
    run = c.post("/api/evals", json={"suite": "own"}).json()
    d = wait_done(c, run["id"])
    assert d["status"] == "done", d.get("error")
    assert d["background"] and list(d["summary"]["by_condition"]) == ["memory"]


@pytest.mark.parametrize("kind", ["abstain", "temporal-reasoning", ""])
def test_judge_skips_without_a_model(kind):
    import asyncio

    from brain.benchmarks import judge
    from brain.llm import DemoLLM
    assert asyncio.run(judge(DemoLLM(0), "m", "q", "gold", "answer", kind)) == (None, "")
