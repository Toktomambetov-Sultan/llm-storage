"""Working in idle time: second thoughts about a prompt, practice with past requests, and checking notes against code."""
import asyncio
import os
import re
import sqlite3
import subprocess
import time
from types import SimpleNamespace as NS

import pytest

from brain import check, config, thought
from brain.check import Checker, Verdict, Verdicts, terms
from brain.importer import Conversation, Turn
from brain.llm import LLMError
from brain.practice import Calls, Imagined, ImaginedOut, Matters, MattersOut, Practice
from brain.sleep import AutoSleep
from brain.store import Store
from brain.thought import Picks

from test_bridge import client  # noqa: F401 - a fixture
from test_intuition import lanes  # noqa: F401 - a fixture
from test_reflect import add, mem  # noqa: F401 - a fixture


class LLM:
    """picks(prompt) -> [n]; imagines(prompt) -> [Imagined]; matters(prompt) -> [Matters]; first, second(prompt) -> [Verdict]"""
    mode = "api"

    def __init__(self, picks=None, imagines=None, matters=None, first=None, second=None, fail=()):
        self.by = {"Picks": picks, "ImaginedOut": imagines, "MattersOut": matters, "first": first, "second": second}
        self.fail, self.prompts = fail, []

    async def _structured(self, prompt, schema, model):
        name = schema.__name__
        if schema is Verdicts:
            name = "second" if prompt.startswith("Each note below was called") else "first"
        self.prompts.append((name, prompt))
        if name in self.fail:
            raise LLMError("usage limit reached", "rate")
        out = self.by[name](prompt) if self.by[name] else []
        return schema(**{"requests" if schema is MattersOut else "notes": out}), None

    def asked(self, name):
        return [p for n, p in self.prompts if n == name]


def limit(n):
    s = config.load_settings()
    s.daily_calls = n
    config.save_settings(s)


def talks(*requests, app="claude-code", project="shop", cwd=""):
    """One conversation for each request (or list of requests)."""
    cs = [Conversation(f"cc:{i}", app, project, "t", [Turn("2026-12-01T10:00:00Z", u, "ok") for u in ([r] if isinstance(r, str) else r)], "", cwd)
          for i, r in enumerate(requests)]
    return NS(scan=lambda: cs, _done=lambda key: 1)


def go(p, llm, **kw):
    return asyncio.run(p.run(llm, "m", **kw))


@pytest.fixture
def none_aside(monkeypatch):
    monkeypatch.setattr(Practice, "_aside", staticmethod(lambda src: False))


# ---------------- the limit ----------------
def test_the_days_calls_are_limited_and_start_again_tomorrow(mem):
    limit(12)
    data = {}
    c = Calls(data)
    assert c.left() == 12 and c.left("thought") == 8                       # a third is kept for practice
    assert [c.take("thought") for _ in range(9)] == [True] * 8 + [False]
    assert c.left() == 4 and [c.take("check") for _ in range(5)] == [True] * 4 + [False]
    data["calls"]["day"] = "2020-01-01"
    assert c.left() == 12
    limit(0)
    assert not c.take("practice") and not c.take("thought")
    limit(12)                                                              # practice had its part: nothing is kept back twice
    for _ in range(6):
        c.take("practice")
    assert c.left("thought") == 6


def test_nothing_runs_without_a_model_or_calls(mem):
    p = Practice(mem)
    assert "demo" in go(p, NS(mode="demo"))["skipped"]
    limit(0)
    assert "off" in go(p, LLM())["skipped"]
    limit(1)
    p.calls.take("check")
    assert "used up" in go(p, LLM())["skipped"] and p.data["journal"] == []


# ---------------- practice ----------------
def test_a_missed_request_is_learned_and_then_the_note_comes_up(mem, lanes, none_aside):
    gap = add(mem, "Leave space between boxes.", cues=["lay out a printed poster"], lasting=True)
    ask = "make a sales dashboard for me"
    p = Practice(mem, talks(ask))
    p.data["imagined"] = [gap.id]
    assert p.comes_up(ask) == []
    e = go(p, llm := LLM(matters=lambda t: [Matters(request=0, notes=[0, 7])]))
    assert (e["read"], e["learned"], e["calls"]) == (1, 1, 1)
    n = mem.store.get_note(gap.id)
    assert n.practice == [ask] and n.cues == ["lay out a printed poster"] and p.comes_up(ask) == [gap.id]
    # read once; nothing new: no call
    assert go(Practice(mem, talks(ask)), llm)["calls"] == 0 and len(llm.prompts) == 1
    # the file has it, and ordinary recall does not match requests that were only practised
    mem.store.clear_notes()
    mem.reindex()
    assert p.comes_up(ask) == [gap.id]
    assert ask not in {t for _, t in mem.cue_search(mem.embedder.embed_query(ask)).values()}


def test_requests_are_imagined_once_for_ways_of_working_only(mem, lanes):
    a = add(mem, "Leave space between boxes.", cues=[], lasting=True)
    add(mem, "The shop uses Django.", cues=[])
    add(mem, "Deploy without asking.", cues=[], lasting=True)              # a permission: never rehearsed
    p = Practice(mem)
    llm = LLM(imagines=lambda t: [Imagined(n=0, requests=["make a dashboard", " make a  dashboard ", "design a page", "log in with password=hunter2secret99"]),
                                  Imagined(n=5, requests=["x"])])
    e = go(p, llm)
    assert e["imagined"] == 1 and "Django" not in llm.prompts[0][1] and "without asking" not in llm.prompts[0][1]
    got = mem.store.get_note(a.id).practice
    assert got[:2] == ["make a dashboard", "design a page"] and len(got) == 3 and "hunter2" not in " ".join(got)
    assert go(p, llm)["calls"] == 0


def test_a_round_that_makes_it_worse_is_taken_back(mem, lanes, monkeypatch):
    n = add(mem, "Leave space.", cues=[], lasting=True, practice=["an old request"])
    p = Practice(mem)
    scores = iter([{"of": 9, "right": 5, "none": 0, "noise": 0}, {"of": 9, "right": 4, "none": 0, "noise": 0}])
    monkeypatch.setattr(p, "test", lambda: next(scores))
    e = go(p, LLM(imagines=lambda t: [Imagined(n=0, requests=["a new request"])]))
    assert e["undone"] and e["after"]["right"] == 5 and mem.store.get_note(n.id).practice == ["an old request"]
    monkeypatch.undo()
    assert go(p, LLM())["calls"] == 0                                      # and it is not tried again


def test_the_test_counts_right_notes_and_noise(mem, lanes):
    n = add(mem, "Leave space.", cues=["make a sales dashboard"], lasting=True)
    p = Practice(mem)
    p.data["exam"] = [{"src": "x", "key": str(i), "q": q, "want": w} for i, (q, w) in enumerate([
        ("make a sales dashboard", [n.id]), ("bake some bread", [n.id]), ("make a sales dashboard", []), ("bake some bread", []), ("bake some bread", ["gone"])])]
    assert p.test() == {"of": 2, "right": 1, "none": 2, "noise": 1}


def test_whole_conversations_are_put_aside_and_never_practised(mem, lanes):
    n = add(mem, "Leave space between boxes.", cues=[], lasting=True)
    p = Practice(mem, talks(*[f"please make the thing number {i}" for i in range(24)]))
    p.data["imagined"] = [n.id]
    go(p, LLM(matters=lambda t: [Matters(request=int(i), notes=[0]) for i in re.findall(r"^\[(\d+)\]", t, re.M)]))
    aside = {x["src"] for x in p.data["exam"]}
    assert aside and len(p.data["done"]) == 24 and all(p._aside(s) for s in aside)
    learned = set(mem.store.get_note(n.id).practice)
    assert learned and not learned & {x["q"] for x in p.data["exam"]}


def test_requests_come_from_every_conversation_first(mem):
    p = Practice(mem, talks(["first question of one", "second question of one"], ["first question of two", "second question of two"]))
    assert [x["q"] for x in p.unread()] == ["second question of two", "second question of one", "first question of two", "first question of one"]
    p.importer._done = lambda key: 0                                       # conversations nobody imported are not read
    assert p.unread() == []


def test_an_error_keeps_what_was_done(mem, lanes, none_aside):
    n = add(mem, "Leave space between boxes.", cues=[], lasting=True)
    p = Practice(mem, talks("make a sales dashboard for me"))
    e = go(p, LLM(matters=lambda t: [Matters(request=0, notes=[0])], fail=("ImaginedOut",)))
    assert "usage limit" in e["error"] and e["learned"] == 1 and mem.store.get_note(n.id).practice
    assert Practice(mem).data["journal"][0]["id"] == e["id"] and not p.running


def test_forgetting_a_conversation_takes_its_requests_back(mem, lanes, none_aside):
    n = add(mem, "Leave space between boxes.", cues=[], lasting=True, practice=["imagined"])
    p = Practice(mem, talks("make a sales dashboard for me"))
    p.data["imagined"] = [n.id]
    go(p, LLM(matters=lambda t: [Matters(request=0, notes=[0])]))
    p.data["exam"] = [{"src": "cc:0", "key": "k", "q": "q", "want": []}]
    p.forget_sources(["cc:0"])
    assert mem.store.get_note(n.id).practice == ["imagined"] and p.data["exam"] == [] and p.data["learned"] == {}
    p.erase()
    assert p.data["journal"] == [] and p.calls.today()["practice"] == 1    # the day's calls stay counted


def test_merged_notes_keep_what_both_practised(mem):
    a, b = (add(mem, "Leave space.", lasting=True, cues=[], practice=[x]) for x in ("one", "two"))
    kept = mem.store.get_note(mem._merge(a.id, b.id)["kept"])
    assert sorted(kept.practice) == ["one", "two"]


def test_an_index_from_before_gets_the_new_column(tmp_path):
    Store(tmp_path / "a.db").db.close()
    c = sqlite3.connect(tmp_path / "a.db")
    c.executescript("DROP TABLE cues; CREATE TABLE cues(id TEXT, text TEXT, model TEXT, dim INTEGER, vec BLOB, PRIMARY KEY(id, text)) WITHOUT ROWID;"
                    "INSERT INTO cues VALUES('n','make a page','',0,NULL);")
    c.commit()
    c.close()
    assert [tuple(r) for r in Store(tmp_path / "a.db").q("SELECT text, practised FROM cues")] == [("make a page", 0)]


def test_a_practised_request_that_becomes_a_situation(mem, lanes):
    ask = mem.embedder.embed_query("make a page")
    n = add(mem, "Leave space.", lasting=True, cues=[], practice=["make a page"])
    mem.fitting(["warm"])                                                  # the vectors are in memory from here
    assert mem.cue_search(ask) == {}
    n.cues = ["make a page"]
    mem.save(n, reembed=False)
    assert n.id in mem.cue_search(ask)
    mem.store._cues = None                                                 # and read from disk
    assert n.id in mem.cue_search(ask)
    n.lasting, n.cues = False, []                                          # no longer about ways of working: it stays quiet
    mem.save(n, reembed=False)
    assert mem.fitting(["make a page"]) == [] and mem.cue_search(ask) == {}


def test_only_the_automatic_deep_sleep_practises(mem):
    ran = []

    async def run(llm, model, auto):
        ran.append(auto)
        return {"read": 3, "doubted": [1], "calls": 2, "journal": "no"}
    s = AutoSleep(mem, lambda: False, lambda: NS(mode="demo"), practice=NS(run=run))
    asyncio.run(s.sleep_now(deep=True))
    asyncio.run(s.sleep_now(deep=False, auto=True))
    assert ran == []
    assert asyncio.run(s.sleep_now(deep=True, auto=True))["practice"] == {"read": 3, "doubted": 1, "calls": 2}
    limit(0)
    asyncio.run(s.sleep_now(deep=True, auto=True))
    assert ran == [True]


# ---------------- a second thought ----------------
def test_candidates_are_habits_and_this_projects_notes(mem):
    here, there = ({"app": "claude-code", "project": p} for p in ("shop", "blog"))
    a = add(mem, "Leave space between boxes.", lasting=True, origin=there)
    b = add(mem, "The shop uses Django.", origin=here)
    add(mem, "The blog uses Rails.", origin=there)
    add(mem, "Push without asking.", origin=here)
    add(mem, "Answer briefly.", kind="rule")
    old = add(mem, "The shop uses Flask.", origin=here)
    old.superseded_by = b.id
    mem.save(old)
    assert [n.id for n in thought.candidates(mem, "add a page", "shop")] == [a.id, b.id]
    assert [n.id for n in thought.candidates(mem, "add a page", "")] == [a.id]
    llm = LLM(picks=lambda t: [1, 1, 9, -1, 0])
    got = asyncio.run(thought.think(mem, llm, "m", "add a page", "shop", thought.candidates(mem, "add a page", "shop")))
    assert [n.id for n in got] == [b.id, a.id] and "(project shop): add a page" in llm.prompts[0][1]
    assert asyncio.run(thought.think(mem, llm, "m", "x", "", [])) == [] and len(llm.prompts) == 1


def wait_for(f, s=5):
    t = time.time()
    while not f():
        assert time.time() - t < s
        time.sleep(0.02)


def ask_hook(client, q, path):
    return client.post("/api/agent/recall", json={"query": q, "cwd": "C:/work/shop", "hook": True, "transcript": path, "min_score": 9}).json()


def act(client, path, **kw):
    return client.post("/api/agent/act", json={"tool": "Bash", "command": "ls", "cwd": "C:/work/shop", "transcript": path, **kw}).json()


def test_a_second_thought_arrives_with_the_next_tool_call(client):
    S = client.server.S
    n = add(S.memory, "Leave space between boxes.", cues=[], lasting=True, doubt="boxes are gone")
    llm = LLM(picks=lambda t: [0])
    S.bridge.llm_of = lambda: llm
    path = str(client.root / "C--work-shop" / "s1.jsonl")
    assert ask_hook(client, "make me a sales dashboard please", path)["fitting"] == []
    wait_for(lambda: S.practice.data["pending"])
    assert act(client, path, agent="a1")["context"] == ""                  # a subagent works on something else
    r = act(client, path)
    assert [x["id"] for x in r["notes"]] == [n.id] and "The code now: boxes are gone" in r["context"]
    assert act(client, path)["context"] == ""                              # once
    assert S.practice.data["pending"][0]["want"] == [n.id] and S.practice.calls.today()["thought"] == 1
    ask_hook(client, "make me a marketing dashboard please", path)         # the session has the note already
    wait_for(lambda: len(S.practice.data["pending"]) == 2)
    assert act(client, path)["context"] == ""


def test_a_go_ahead_is_no_new_job():
    from brain.bridge import GO_AHEAD
    assert all(GO_AHEAD.match(x) for x in ("yes, go on please", "ok push it", "Continue", "do it in one run"))
    assert not any(GO_AHEAD.match(x) for x in ("add a dark mode", "rename this setting", "note the date", "ok, now build a page that shows every order of last week"))


def test_decisions_of_other_projects_stay_out_of_the_moment_of_action(mem, lanes):
    for p in ("blog", "shop"):
        add(mem, f"Decided in the {p}: only fast checks.", kind="decision", cues=["run the tests"], lasting=True, origin={"app": "claude-code", "project": p})
    assert len(mem.fitting(["run the tests"], "shop")) == 2                 # for a prompt both count
    assert [mem.source_of(r.note) for r in mem.fitting(["run the tests"], "shop", own_choices=True)] == ["shop"]


def test_when_there_is_no_second_thought(client):
    S = client.server.S
    add(S.memory, "Leave space between boxes.", cues=[], lasting=True)
    path = str(client.root / "C--work-shop" / "s1.jsonl")
    llm = LLM(picks=lambda t: [0])
    S.bridge.llm_of = lambda: llm
    ask_hook(client, "yes, please go on", path)                            # too short to be a new job
    client.put("/api/settings", json={"settings": {"daily_calls": 0}})
    ask_hook(client, "make me a sales dashboard please", path)
    client.put("/api/settings", json={"settings": {"daily_calls": 30}})
    S.bridge.llm_of = lambda: NS(mode="demo")
    ask_hook(client, "make me a sales dashboard please", path)
    assert llm.prompts == [] and S.bridge.thoughts == {}
    S.bridge.llm_of = lambda: LLM(fail=("Picks",))                         # a failed one costs the session nothing
    ask_hook(client, "make me a sales dashboard please", path)
    wait_for(lambda: "thought_error" in S.bridge.stats and S.bridge.thinking == 0)
    assert act(client, path)["context"] == ""
    S.bridge.thoughts[path] = {"at": time.time() - 3600, "notes": S.store.q_ids("SELECT id FROM notes")}
    assert act(client, path)["context"] == ""                              # an old one is not handed over


# ---------------- are notes still true ----------------
def test_what_a_note_names():
    f, n = terms("In web/js/app.js the function load_page uses MAX_FILE and QueryRunner; see GitHub and v1.2. Run it.")
    assert f == ["web/js/app.js"] and n == ["load_page", "MAX_FILE", "QueryRunner"]
    assert terms("The user likes plain words.") == ([], [])


@pytest.fixture
def repo(tmp_path):
    d = tmp_path / "work" / "shop"
    (d / "src").mkdir(parents=True)

    def git(*a, day="2026-12-01"):
        env = {**os.environ, "GIT_AUTHOR_DATE": f"{day}T12:00:00", "GIT_COMMITTER_DATE": f"{day}T12:00:00"}
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *a], cwd=d, check=True, capture_output=True, env=env)

    def commit(msg, day):
        git("add", "-A")
        git("commit", "-m", msg, day=day)
    git("init", "-q")
    (d / "src" / "orders.py").write_text("RETRY_LIMIT = 3\ndef send_order():\n    pass\n")
    (d / "src" / "mail.py").write_text("def send_mail():\n    pass\n")
    (d / "same.py").write_text("x = 1\n")
    (d / "server.pem").write_text("PEM_CONTENT_LINE abcdef\n")
    commit("start", "2026-12-01")
    (d / "src" / "mail.py").unlink()
    (d / "src" / "orders.py").write_text("RETRY_LIMIT = 7\ndef send_order():\n    pass\n")
    commit("Drop mail, retry more", "2026-12-20")
    return NS(dir=str(d), commit=commit, path=d)


HERE = {"app": "claude-code", "project": "shop"}


def fact(mem, text, **kw):
    return add(mem, text, cues=[], created="2026-12-05T10:00:00+00:00", origin=HERE, **{"kind": "semantic", **kw})


def test_what_the_repository_shows(mem, repo):
    r = check.Repo.open(repo.dir)
    level, out = check.findings(r, fact(mem, "Mail goes out in src/mail.py with send_mail."))
    assert level == 2 and "taken out 2026-12-20" in out[0] and "nowhere in the code" in out[1]
    level, out = check.findings(r, fact(mem, "src/orders.py tries 3 times, set by RETRY_LIMIT."))
    assert level == 1 and "Drop mail, retry more" in out[0] and any("RETRY_LIMIT = 7" in x for x in out)
    assert check.findings(r, fact(mem, "same.py holds one number."))[0] == 0
    assert check.findings(r, fact(mem, "never_was_here and other/none.py are from elsewhere.")) == (0, [])
    assert "abcdef" not in str(check.findings(r, fact(mem, "The certificate has PEM_CONTENT_LINE.")))      # files with keys stay shut
    assert check.Repo.open(str(repo.path.parent)) is None


def outdated(p, now="It retries 7 times."):
    return [Verdict(note=int(i), verdict="outdated", now=now) for i in re.findall(r"^\[(\d+)\]", p, re.M)]


def with_checker(mem, repo):
    p = Practice(mem, talks("x", cwd=repo.dir))
    p.importer._done = lambda key: 0
    p.checker = Checker(mem, p.importer, p.data.setdefault("checked", {}))
    return p


def test_a_note_that_fails_twice_is_doubted_and_can_be_cleared(mem, repo):
    old = fact(mem, "src/orders.py tries 3 times, set by RETRY_LIMIT.")
    fact(mem, "same.py holds one number.")
    fact(mem, "Mail went out in src/mail.py.", kind="episodic")            # an event stays true
    p = with_checker(mem, repo)
    llm = LLM(first=outdated, second=outdated)
    e = go(p, llm)
    assert e["doubted"] == [{"id": old.id, "title": old.title, "doubt": "It retries 7 times."}] and e["checked"] == 1 and e["calls"] == 2
    n = mem.store.get_note(old.id)
    assert n.doubt == "It retries 7 times." and n.content == old.content and "may be out of date" in n.history[-1]["what"]
    assert len(llm.asked("first")) == 1 and "same.py" not in llm.asked("first")[0] and "mail.py" not in llm.asked("first")[0]
    assert p.view()["doubted"][0]["doubt"] == "It retries 7 times."
    assert go(p, llm)["calls"] == 0                                        # not again while nothing changed
    # the project moved on and some time went by: looked at again, and cleared
    (repo.path / "src" / "orders.py").write_text("RETRY_LIMIT = 3\n")
    repo.commit("Back to three", "2026-12-28")
    assert go(p, llm)["calls"] == 0
    p.data["checked"][old.id]["at"] -= 30 * 86400
    e = go(p, LLM(first=lambda t: [Verdict(note=0, verdict="true")]))
    assert e["cleared"] == 1 and mem.store.get_note(old.id).doubt == ""


def test_the_second_look_can_save_a_note(mem, repo):
    n = fact(mem, "src/orders.py tries 3 times, set by RETRY_LIMIT.")
    for v in (Verdict(note=0, verdict="unsure", now="?"), Verdict(note=0, verdict="outdated", now=" ")):
        p = with_checker(mem, repo)
        p.data["checked"].clear()
        assert go(p, LLM(first=outdated, second=lambda t, v=v: [v]))["doubted"] == [] and mem.store.get_note(n.id).doubt == ""


def test_a_note_waits_when_the_calls_run_out(mem, repo):
    n = fact(mem, "src/orders.py tries 3 times, set by RETRY_LIMIT.")
    p = with_checker(mem, repo)
    limit(2)
    p.calls.take("practice")
    e = go(p, LLM(first=outdated, second=outdated))
    assert e["doubted"] == [] and p.checker.due(mem.store.get_note(n.id), "x")


def test_the_user_has_the_last_word(client, repo):
    S = client.server.S
    n = fact(S.memory, "src/orders.py tries 3 times, set by RETRY_LIMIT.")
    S.practice.checker._set(n.id, "It retries 7 times.")
    v = client.get("/api/memory/practice").json()
    assert v["doubted"][0]["id"] == n.id and v["limit"] == 30 and v["today"] == {"thought": 0, "practice": 0, "check": 0}
    r = client.post(f"/api/memory/notes/{n.id}/confirm").json()
    assert r["doubt"] == "" and not S.practice.checker.due(S.store.get_note(n.id), "new head")
    S.practice.checker._set(n.id, "x")                                     # a changed text is a new claim
    assert client.patch(f"/api/memory/notes/{n.id}", json={"content": "It tries 7 times."}).json()["doubt"] == ""
    assert S.practice.checker.due(S.store.get_note(n.id), "new head")
    assert "demo" in client.post("/api/memory/practice").json()["skipped"]
    assert client.post("/api/memory/notes/nope/confirm").status_code == 404


def test_a_deleted_note_leaves_everything(client):
    S = client.server.S
    n = add(S.memory, "x", origin=HERE)
    S.practice.data["journal"] = [{"doubted": [{"id": n.id, "title": "x", "doubt": "y"}]}]
    S.practice.checker.data[n.id] = {"head": "", "at": 0}
    client.delete(f"/api/memory/notes/{n.id}")
    assert S.practice.data["journal"][0]["doubted"] == [] and n.id not in S.practice.data["checked"]


def test_the_limit_is_a_setting(client):
    client.put("/api/settings", json={"settings": {"daily_calls": 9999}})
    assert client.get("/api/memory/practice").json()["limit"] == 500
