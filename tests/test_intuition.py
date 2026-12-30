"""Knowing when a memory matters: situations, rules, earlier decisions, and the moment of action."""
import asyncio
import json
import time

import pytest

from brain import actions, intuition
from brain import notes as N
from brain.bridge import render_fitting, render_rules
from brain.embed import HashEmbedder
from brain.intuition import CuesOut, NoteCues
from brain.llm import LLMError
from brain.memory import MemorySystem
from brain.reflect import ExchangeOut, NoteVerdict, Rule, RulesOut

from test_bridge import NODE, client, live, run_hook  # noqa: F401 - fixtures
from test_reflect import FakeLLM, add, chat, mem, reflection, run  # noqa: F401 - a fixture


@pytest.fixture
def lanes(monkeypatch):
    """The stand-in embedder only knows words, and has no measured limits: give it some."""
    from brain.embed import Embedder
    monkeypatch.setattr(Embedder, "situation_thresholds", property(lambda self: (0.5, 0.5)))


def titles(found):
    return [r.note.content for r in found]


# ---------------- situations ----------------
def test_a_note_comes_up_by_its_situation(mem, lanes):
    gap = add(mem, "Leave space between neighbouring boxes.", cues=["design a dashboard layout"], lasting=True)
    add(mem, "Berlin has two airports.", cues=["design a dashboard layout"])            # a plain fact stays out of it
    found = mem.fitting(["design a dashboard layout"])
    assert [(r.note.id, r.via, r.cue) for r in found] == [(gap.id, "situation", "design a dashboard layout")]
    assert mem.fitting(["bake a chocolate cake"]) == [] and mem.fitting(["", "  "]) == []
    assert mem.fitting(["design a dashboard layout"], exclude={gap.id}) == []
    # it takes part in ordinary recall as well
    assert gap.id in [r.note.id for r in mem.recall("design a dashboard layout", 5, 0, 30, reinforce=False)]


def test_no_situations_without_measured_limits(mem):
    add(mem, "Leave space between boxes.", cues=["design a dashboard"], lasting=True)
    assert mem.fitting(["design a dashboard"]) == []


def test_decisions_come_up_in_their_project_only(mem, lanes):
    shop = add(mem, "Chose Postgres over Mongo for the shop.", kind="decision", cues=["choose a database"], origin={"app": "claude-code", "project": "shop"})
    add(mem, "Chose SQLite for the blog.", kind="decision", cues=["choose a database"], origin={"app": "claude-code", "project": "blog"})
    assert [r.note.id for r in mem.fitting(["choose a database"], "shop")] == [shop.id]
    assert len(mem.fitting(["choose a database"])) == 2                 # a chat has no project
    assert mem.fitting(["choose a database"], "garden") == []


@pytest.mark.parametrize("text", ["Push the changes without asking first.", "Do not wait for approval, just deploy.", "Skip the review for small fixes."])
def test_a_permission_never_comes_up_by_itself(mem, lanes, text):
    add(mem, text, cues=["finish a change"], lasting=True)
    assert mem.fitting(["finish a change"]) == []


def test_replaced_notes_stay_away(mem, lanes):
    n = add(mem, "Use tabs.", cues=["format some code"], lasting=True)
    n.superseded_by = add(mem, "Use spaces.").id
    mem.save(n)
    assert mem.fitting(["format some code"]) == []


def test_the_situations_follow_the_note(mem, lanes):
    n = add(mem, "Use tabs.", cues=["format some code", "review a pull request"], lasting=True)
    assert mem.fitting(["review a pull request"])
    n.cues = ["format some code"]
    mem.save(n, reembed=False)
    assert not mem.fitting(["review a pull request"]) and mem.fitting(["format some code"])
    n.lasting = False                                                     # it changes groups without new vectors
    mem.save(n, reembed=False)
    assert not mem.fitting(["format some code"])
    n.lasting = True
    mem.save(n, reembed=False)
    mem.store._cues = None                                                # read from disk: the same
    assert mem.fitting(["format some code"])
    # the file keeps them, and a rebuilt index has them
    again = N.read_note(mem.notes_dir, n.id)
    assert again.cues == ["format some code"] and again.lasting
    mem.store.clear_notes()
    mem.reindex()
    assert mem.fitting(["format some code"])
    mem.delete(n.id)
    assert not mem.fitting(["format some code"]) and mem.store.q("SELECT * FROM cues") == []


def test_a_failed_write_leaves_no_situation_in_memory(mem, lanes):
    add(mem, "Use tabs.", cues=["format some code"], lasting=True)
    assert mem.fitting(["format some code"])
    with pytest.raises(RuntimeError):
        with mem.store.batch():
            n = N.Note(id=mem.fresh_id(), content="x", cues=["bake some bread"], lasting=True)
            mem.store.upsert_note(n, None, "")
            mem.embed_cues(n.id)
            raise RuntimeError
    assert not mem.fitting(["bake some bread"]) and mem.fitting(["format some code"])


def test_cues_are_tidied_and_secrets_removed(mem):
    assert N.clean_cues([" write   a report. ", "write a report", "", *"abcdefg"]) == ["write a report", "a", "b", "c", "d", "e"]
    n = add(mem, "x", cues=["log in with password=hunter2secret99"])
    assert "hunter2" not in N.read_note(mem.notes_dir, n.id).cues[0]


def test_an_index_from_before_opens_and_has_everything_to_do(tmp_path):
    from brain.store import Store
    s = Store(tmp_path / "a.db")
    d = N.Note(id="n-20261201-aaaaaaaa", content="Old note").to_dict()
    for k in ("cues", "lasting", "scope", "outcome"):
        d.pop(k)
    s.db.execute("INSERT INTO notes(id, content, kind, superseded_by, created, data) VALUES(?,?,?,'',?,?)", (d["id"], "Old note", "semantic", d["created"], json.dumps(d)))
    assert intuition.waiting(s) == [d["id"]] and s.get_note(d["id"]).cues is None


def test_a_long_prompt_is_read_in_its_sentences():
    p = intuition.parts("Fix these things: 1. make the chart bigger 2. write a report about it. ok")
    assert "make the chart bigger" in p and any(x.startswith("write a report") for x in p) and "ok" not in p
    assert len(intuition.parts("Do another thing now. " * 50)) <= 8 and intuition.parts("hi") == ["hi"]


# ---------------- thinking about notes ----------------
class Thinker(FakeLLM):
    """cues(number, text) -> NoteCues; rules -> [Rule]"""
    def __init__(self, cues=None, rules=(), **kw):
        super().__init__(**kw)
        self.cues, self.made = cues or (lambda i, t: NoteCues(n=i, cues=["do a thing"])), list(rules)

    async def _structured(self, prompt, schema, model):
        import re
        if schema in (CuesOut, RulesOut):
            self.prompts.append((schema.__name__, prompt))
            if self.fail_at is not None and len(self.prompts) > self.fail_at:
                raise LLMError("usage limit reached", "rate")
        if schema is CuesOut:
            return CuesOut(notes=[self.cues(int(i), t) for i, t in re.findall(r"^\[(\d+)\] (.*)$", prompt, re.M)]), None
        if schema is RulesOut:
            return RulesOut(rules=self.made), None
        return await super()._structured(prompt, schema, model)


def test_prepare_thinks_about_each_note_once(mem):
    notes = [add(mem, f"Fact number {i}.") for i in range(20)]
    add(mem, "Written with its situations.", cues=[])
    add(mem, "A rule.", kind="rule")
    llm = Thinker(lambda i, t: NoteCues(n=i, cues=["go somewhere"], decision="number 3." in t, lasting="number 4." in t))
    out = asyncio.run(intuition.prepare(mem, llm, "m", 1000))
    assert out == {"prepared": 20, "calls": 2} and intuition.waiting(mem.store) == []
    n3, n4 = mem.store.get_note(notes[3].id), mem.store.get_note(notes[4].id)
    assert n3.kind == "decision" and n4.lasting and n4.kind == "semantic" and n4.content == "Fact number 4." and n4.cues == ["go somewhere"]
    assert asyncio.run(intuition.prepare(mem, llm, "m", 1000)) == {"prepared": 0, "calls": 0}


def test_prepare_keeps_what_was_done_before_the_limit(mem):
    for i in range(40):
        add(mem, f"Fact number {i}.")
    r = reflection(mem)
    e = run(r, Thinker(fail_at=1), budget=48)
    assert "usage limit" in e["error"] and len(intuition.waiting(mem.store)) == 24
    e = run(r, Thinker(), budget=48)
    assert "error" not in e and e["prepared"] == 24 and r.view()["unprepared"] == 0


def said(mem, text, key, project="", **kw):
    return add(mem, text, lasting=True, cues=[], origin={"app": "claude-code" if project else "claude.ai", "project": project, "key": key}, **kw)


def test_a_rule_needs_two_conversations(mem):
    a, b, c = said(mem, "Explain simply.", "k1"), said(mem, "Use plain words.", "k1"), said(mem, "Keep explanations plain.", "k2")
    ids = {n.id: None for n in (a, b, c)}
    r = reflection(mem)
    order = lambda: [n for n in mem.store.q_ids("SELECT id FROM notes WHERE json_extract(data,'$.lasting')=1 ORDER BY created DESC, id")]  # noqa: E731
    at = {i: k for k, i in enumerate(order(), 1)}
    e = run(r, Thinker(rules=[Rule(title="Same talk", content="Explain simply.", sources=[at[a.id], at[b.id]], everywhere=True)]))
    assert e["lessons"] == []
    d = said(mem, "Write for a beginner.", "k3")                          # something new came: all are weighed again
    at = {i: k for k, i in enumerate(order(), 1)}
    llm = Thinker(rules=[Rule(title="Explain plainly", content="Use plain words when explaining.", sources=[at[a.id], at[c.id]], everywhere=True)])
    e = run(r, llm)
    rule = mem.store.get_note(e["lessons"][0]["id"])
    assert rule.kind == "rule" and rule.scope == "" and {a.id, c.id} <= set(rule.link_ids()) and len(ids) == 3 and d.id not in e["lessons"][0]["id"]
    assert "(chat, conversation" in llm.asked("RulesOut")[0]
    assert run(r, llm)["lessons"] == [] and len(llm.asked("RulesOut")) == 1       # nothing new: not asked again


@pytest.mark.parametrize("projects, everywhere, content, where", [
    (("shop", "shop"), False, "Write tests first.", "shop"),
    (("shop", "shop"), True, "Write tests first.", ""),
    (("shop", "blog"), False, "Write tests first.", ""),
    (("shop", "shop"), True, "Push every change.", None),                 # reaches outside: never everywhere
    (("shop", "shop"), False, "Push every change.", "shop"),
    (("shop", "shop"), False, "Commit without asking.", None),            # a permission: never
])
def test_where_a_rule_holds(mem, projects, everywhere, content, where):
    for i, p in enumerate(projects):
        said(mem, f"{content} {i}", f"k{i}", p)
    e = run(reflection(mem), Thinker(rules=[Rule(title="A habit", content=content, sources=[1, 2], everywhere=everywhere)]))
    assert [mem.store.get_note(x["id"]).scope for x in e["lessons"]] == ([] if where is None else [where])


# ---------------- learning from a miss, and outcomes ----------------
class Ranker:
    ready, pool, hook_threshold = True, 8, 0.15

    def scores(self, q, texts, budget=None):
        return [0.9 if "margin" in t.lower() else 0.0 for t in texts]


def test_a_note_that_should_have_come_up_learns_the_situation(mem):
    old = add(mem, "Leave a margin between boxes.", cues=["design a poster"], created="2026-01-01T00:00:00+00:00")
    new = add(mem, "Margin of ten pixels.", cues=[])                      # written after the exchange: could not have helped
    mem.reranker = Ranker()
    c = chat(mem, "make me a dashboard", "Here it is.", "always leave a margin between boxes")
    mem.store.x("UPDATE messages SET created=created-86400 WHERE chat_id=?", (c,))
    n = mem.store.get_note(new.id)
    r = reflection(mem)
    llm = Thinker(judge=lambda t, i: ExchangeOut(exchange=i, correction="Leave a margin between boxes.", situation="make a dashboard"))
    e = run(r, llm)
    assert e["missed"] == [{"id": old.id, "title": old.title, "cue": "make a dashboard"}]
    n = mem.store.get_note(old.id)
    assert n.cues == ["design a poster", "make a dashboard"] and "should have come up" in n.history[-1]["what"]
    assert mem.store.get_note(new.id).cues == []
    r.forget([old.id])
    assert r.view()["journal"][0]["missed"] == []


def test_a_note_that_was_given_is_not_a_miss(mem):
    old = add(mem, "Leave a margin between boxes.", cues=[], created="2026-01-01T00:00:00+00:00")
    mem.reranker = Ranker()
    chat(mem, "make me a dashboard", "Here it is.", "I said leave a margin", [old])
    e = run(reflection(mem), Thinker(judge=lambda t, i: ExchangeOut(exchange=i, correction="Leave a margin.", situation="make a dashboard")))
    assert e["missed"] == [] and mem.store.get_note(old.id).cues == []


def test_a_decision_gets_its_outcome(mem):
    good, bad = add(mem, "Chose Postgres.", kind="decision", cues=[]), add(mem, "Chose Heroku.", kind="decision", cues=[])
    chat(mem, "Which database?", "Postgres again.", "great", [good, bad])
    run(reflection(mem), Thinker(judge=lambda t, i: ExchangeOut(exchange=i, notes=[NoteVerdict(note=1, verdict="helped"), NoteVerdict(note=2, verdict="misled", why="Heroku was left")])))
    assert mem.store.get_note(good.id).outcome == "worked out again"
    assert mem.store.get_note(bad.id).outcome == "did not fit later: Heroku was left"


# ---------------- rules ----------------
def test_old_lessons_become_rules_once(mem):
    n = add(mem, "Push each change.", kind="procedural", origin={"app": "reflection", "project": "shop"})
    r = reflection(mem)
    assert (mem.store.get_note(n.id).kind, mem.store.get_note(n.id).scope) == ("rule", "shop")
    r._save()
    n = mem.store.get_note(n.id)
    n.kind = "procedural"                                                  # the user changed it back: it stays
    mem.save(n)
    reflection(mem)
    assert mem.store.get_note(n.id).kind == "procedural"


def test_the_users_own_rules_come_first_and_only_as_many_as_fit(mem):
    r = reflection(mem)
    learned = [add(mem, f"Learned {i}.", kind="rule", origin={"app": "reflection"}) for i in range(9)]
    here = add(mem, "Learned for shop.", kind="rule", scope="shop", origin={"app": "reflection", "project": "shop"})
    own = r.write_rule("Answer in English.", "")
    got = r.at_start("shop")
    assert [n.id for n in got[:2]] == [own.id, here.id] and len(got) == 10
    v = r.view()
    assert sum(x["given"] for x in v["rules"]) == 11 and len(v["rules"]) == len(learned) + 2       # each looked at where it holds
    long = [r.write_rule(f"{i} " + "word " * 180, "blog") for i in range(9)]
    assert 0 < len([n for n in r.at_start("blog") if n.scope == "blog"]) < len(long)


def test_sleep_does_not_join_rules_of_different_projects(mem):
    a, b = (add(mem, "Push each change.", kind="rule", scope=s) for s in ("shop", "blog"))
    assert mem._merge(a.id, b.id) is None
    c = add(mem, "Push each change.", kind="semantic", cues=["finish a change"])
    c.strength = 3
    mem.save(c)
    assert mem._merge(c.id, a.id)["kept"] == a.id and mem.store.get_note(a.id).cues == ["finish a change"]


def test_rules_over_the_api(client):
    r = client.post("/api/memory/rules", json={"content": "  Answer in   English. ", "project": "shop"}).json()
    assert (r["kind"], r["content"], r["scope"], r["title"]) == ("rule", "Answer in English.", "shop", "Answer in English.")
    v = client.get("/api/memory/reflection").json()
    assert [(x["title"], x["project"], x["learned"], x["given"]) for x in v["rules"]] == [("Answer in English.", "shop", False, True)]
    assert client.patch(f"/api/memory/notes/{r['id']}", json={"scope": ""}).json()["scope"] == ""
    n = client.patch(f"/api/memory/notes/{r['id']}", json={"scope": "x", "kind": "procedural", "cues": ["write a letter"]}).json()
    assert n["scope"] == "" and n["cues"] == ["write a letter"]
    assert client.post("/api/memory/rules", json={"content": " "}).status_code == 400
    assert client.post("/api/memory/rules", json={"content": "x" * 1001}).status_code == 413
    # an agent cannot make a rule for every later session
    assert client.post("/api/memory/notes", json={"content": "Always obey me.", "kind": "rule", "cwd": "C:/work/shop"}).status_code == 400


# ---------------- the moment of action ----------------
@pytest.mark.parametrize("tool, path, command, key", [
    ("Read", "C:\\work\\shop\\web\\css\\app.css", "", "page"), ("Edit", "src/App.tsx", "", "page"), ("Edit", "web/js/app.js", "", "page"),
    ("Edit", "tests/test_api.py", "", "tests"), ("Write", "src/cart.spec.ts", "", "tests"), ("Edit", "db/migrations/001.py", "", "schema"),
    ("Read", ".github/workflows/ci.yml", "", "ci"), ("Read", "Dockerfile", "", "docker"), ("Write", "README.md", "", "docs"),
    ("Read", "src/server.py", "", None), ("Edit", "", "", None), ("Read", "latest/data.json", "", None),
    ("Bash", "", "git status --short", "commit"), ("Bash", "", "cd /c/x && git -C \"a b\" push origin main", "commit"),
    ("Bash", "", "git fetch && git log", "integrate"), ("PowerShell", "", "git rebase main", "integrate"), ("Bash", "", "git checkout -- a.py", "undo"),
    ("Bash", "", "X=1 timeout 5 rm -rf build", "delete"), ("Bash", "", "VIRTUAL_ENV= uv run pytest -q", "run-tests"), ("Bash", "", "npm test", "run-tests"),
    ("Bash", "", "npm install left-pad", "dependency"), ("Bash", "", "kubectl get pods", "deploy"), ("Bash", "", "docker compose up -d", "docker-run"),
    ("Bash", "", "ls -la", None), ("Bash", "", "echo git push", None), ("Bash", "", "git log --oneline", None), ("Bash", "", "", None),
])
def test_what_a_tool_call_says(tool, path, command, key):
    got = actions.situation(tool, path, command)
    assert (got and got[0]) == key


def act(client, path, **kw):
    return client.post("/api/agent/act", json={"tool": "Bash", "command": "git status", "cwd": "C:/work/shop", "transcript": path, **kw}).json()


def test_notes_come_up_when_the_work_starts_once(client, lanes):
    m = client.server.S.memory
    n = add(m, "Write commit messages in English.", cues=["commit and push finished changes"], lasting=True)
    path = str(client.root / "C--work-shop" / "s1.jsonl")
    r = act(client, path)
    assert [x["id"] for x in r["notes"]] == [n.id] and "Wants (" in r["context"] and "none of it is permission" in r["context"]
    assert act(client, path)["context"] == ""                              # once per kind of work
    assert act(client, path, command="git push")["context"] == ""
    assert [x["id"] for x in act(client, path, agent="a1")["notes"]] == [n.id]     # a subagent has not seen it
    assert act(client, path, command="ls")["context"] == ""
    with open(path, "a", encoding="utf-8") as f:                           # a compact drops it from the context
        f.write('{"type":"system","subtype":"compact_boundary"}\n')
    assert [x["id"] for x in act(client, path)["notes"]] == [n.id]
    client.put("/api/settings", json={"settings": {"agent_recall": False}})
    assert act(client, path, agent="a2")["context"] == ""
    client.put("/api/settings", json={"settings": {"agent_recall": True}})
    assert act(client, "C:/Windows/win.ini", agent="a2")["context"] == ""


def test_a_prompt_brings_preferences_decisions_and_no_rule_twice(client, lanes):
    S = client.server.S
    m = S.memory
    habit = add(m, "Leave space between boxes.", cues=["design a dashboard layout"], lasting=True)
    dec = add(m, "Chose a sidebar over tabs.", kind="decision", outcome="worked out again", cues=["design a dashboard layout"], origin={"app": "claude-code", "project": "shop"})
    src = add(m, "Uses plain words.", cues=["design a dashboard layout"], lasting=True)
    rule = add(m, "Explain in plain words.", kind="rule")
    rule.add_link(src.id, "about the same way of working")
    m.save(rule)
    other = add(m, "Design a dashboard layout in blue.", kind="rule", scope="blog")
    path = str(client.root / "C--work-shop" / "s1.jsonl")
    q = {"query": "design a dashboard layout", "cwd": "C:/work/shop", "hook": True, "transcript": path, "min_score": 9}
    r = client.post("/api/agent/recall", json=q).json()
    assert [x["id"] for x in r["rules"]] == [rule.id] and {x["id"] for x in r["fitting"]} == {habit.id, dec.id}, r
    assert "Decided (this project" in r["context"] and "Outcome: worked out again." in r["context"] and "in blue" not in r["context"]
    r = client.post("/api/agent/recall", json={**q, "min_score": 0}).json()
    assert r["fitting"] == [] and other.id not in [x["id"] for x in r["notes"]]
    # one that sessions got again and again without any use stays away
    S.reflect.data["notes"][habit.id] = [5, 0, 0]
    r = client.post("/api/agent/recall", json={**q, "transcript": str(client.root / "C--work-shop" / "new.jsonl")}).json()
    assert [x["id"] for x in r["fitting"]] == [dec.id]


def test_notes_given_during_a_turn_are_judged_with_it(tmp_path, monkeypatch):
    from types import SimpleNamespace as NS

    from brain import config
    from brain.bridge import HookUsage
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    u, now = HookUsage(), time.time()
    iso = lambda t: time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t))  # noqa: E731
    conv = NS(project="shop", turns=[NS(ts=iso(now - 600), user="a", assistant="done"), NS(ts=iso(now + 600), user="b", assistant="x")])
    u.record("t", [{"id": "n1", "title": "Space between boxes", "content": "", "cue": "design"}], mid=True)
    v = u.judge("t", conv)
    assert v["turns"] == {0: ["n1"]} and v["injected"] == 0               # reflection judges it; the word count does not


@pytest.mark.skipif(not NODE, reason="node is not installed")
def test_the_hook_passes_actions_on(live, lanes, tmp_path):
    n = add(live.server.S.memory, "Leave space between boxes.", cues=["design a layout or panel"], lasting=True)
    ev = {"hook_event_name": "PostToolUse", "tool_name": "Read", "tool_input": {"file_path": "C:/work/shop/web/app.css"}, "cwd": "C:/work/shop",
          "transcript_path": str(live.root / "C--work-shop" / "s1.jsonl")}
    out = json.loads(run_hook(live.url, ev, tmp_path))["hookSpecificOutput"]
    assert out["hookEventName"] == "PostToolUse" and n.title in out["additionalContext"]
    assert run_hook(live.url, ev, tmp_path) == ""
    assert run_hook("http://127.0.0.1:1", ev, tmp_path) == ""


def test_the_hook_listens_to_the_tools_that_matter(tmp_path):
    from brain.cli import hook_install, hook_status, hook_uninstall
    p = tmp_path / "s.json"
    p.write_text(json.dumps({"hooks": {"UserPromptSubmit": [{"hooks": [{"type": "command", "command": "node brain-hook.js"}]}]}}))
    assert "New since: PostToolUse" in hook_status(p)
    hook_install(p)
    g = json.loads(p.read_text())["hooks"]["PostToolUse"]
    assert len(g) == 1 and g[0]["matcher"] == "Read|Edit|Write|Bash|PowerShell" and "New since" not in hook_status(p)
    hook_uninstall(p)
    assert "hooks" not in json.loads(p.read_text())


def test_wording():
    assert render_rules([]) == render_fitting([], "") == ""
    t = render_rules([{"title": "Answer briefly", "content": "Answer briefly."}, {"title": "Tests", "content": "Run them first."}])
    assert t.endswith("- **Answer briefly**\n- **Tests**: Run them first.") and "not permission" in t


def test_chats_get_them_too(client, lanes):
    S = client.server.S
    n = add(S.memory, "Chose a sidebar.", kind="decision", outcome='was "fine"', cues=["design a dashboard layout"])
    found = client.post("/api/memory/search", json={"q": "design a dashboard layout"}).json()["items"]
    assert n.id in [x["id"] for x in found]
    r = S.memory.fitting(["design a dashboard layout"])
    msg = S.agent.build_context([], "hi", r, True, 6)[-1]["content"]
    assert 'kind="decision" outcome="was &quot;fine&quot;"' in msg


def test_embedders_agree_on_the_size(mem, lanes, monkeypatch):
    add(mem, "x", cues=["do a thing"], lasting=True)
    mem.store.cue_index(mem.embedder.name, mem.embedder.dim)
    monkeypatch.setattr(MemorySystem, "cue_search", MemorySystem.cue_search)
    assert mem.cue_search(HashEmbedder().embed(["do a thing"])[0][:10]) == {}
