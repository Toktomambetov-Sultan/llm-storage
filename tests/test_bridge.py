"""Brain for other agents: the /api/agent endpoints, the Claude Code hook script and the brain CLI."""
import json
import os
import shutil
import socket
import subprocess
import threading
import time

import pytest

from test_import import entry, wait_done, write_session

SHOP = [
    entry("user", "The shop API uses Django with Postgres and deploys with Helm to the staging cluster.", uid="u1"),
    entry("assistant", "Noted: Django, Postgres, Helm.", uid="a1"),
]
BLOG = [
    entry("user", "The blog uses Django too, but it deploys to a single VPS with rsync.", uid="b1",
          cwd="C:/work/blog", sid="s2"),
    entry("assistant", "Noted for the blog.", uid="b2", cwd="C:/work/blog", sid="s2"),
]


@pytest.fixture
def client(tmp_path, monkeypatch):
    root = tmp_path / "projects"
    write_session(root, "C--work-shop", "s1", SHOP, title="Shop")
    write_session(root, "C--work-blog", "s2", BLOG, title="Blog")
    monkeypatch.setenv("BRAIN_CLAUDE_PROJECTS", str(root))
    monkeypatch.setenv("BRAIN_DATA", str(tmp_path / "data"))
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    import importlib

    from brain import config
    importlib.reload(config)
    from brain import server
    importlib.reload(server)
    server.init_state(load_model=False)
    from fastapi.testclient import TestClient

    with TestClient(server.app) as c:
        c.root = root
        c.server = server
        yield c


def learn_all(client):
    client.post("/api/import/start", json={"keys": None})
    return wait_done(client)


def test_recall_puts_this_project_first_and_formats_context(client):
    learn_all(client)
    r = client.post("/api/agent/recall", json={"query": "How does it deploy? Django", "cwd": "C:/work/blog", "k": 5,
                                               "min_score": 0}).json()
    assert r["project"] == "blog" and r["notes"], r
    assert r["notes"][0]["source"] == "blog"
    assert r["context"].startswith("Brain (long-term memory")
    assert "(this project," in r["context"]
    r2 = client.post("/api/agent/recall", json={"query": "How does it deploy? Django", "cwd": "C:/work/shop", "k": 5,
                                                "min_score": 0}).json()
    assert r2["notes"][0]["source"] == "shop"


def test_recall_from_the_hook_honours_the_switch(client):
    learn_all(client)
    client.put("/api/settings", json={"settings": {"agent_recall": False}})
    r = client.post("/api/agent/recall", json={"query": "Django deploy", "hook": True}).json()
    assert r["notes"] == [] and r["off"] is True
    # an explicit ask (the CLI) still works
    assert "notes" in client.post("/api/agent/recall", json={"query": "Django deploy", "min_score": 0}).json()


def test_hook_recall_wants_notes_close_in_meaning(client, monkeypatch):
    learn_all(client)
    from brain import bridge
    q = {"query": "How does it deploy? Django", "cwd": "C:/work/shop", "min_score": 0, "hook": True}
    monkeypatch.setattr(type(client.server.S.embedder), "name", property(lambda self: "all-MiniLM-L6-v2"))  # MiniLM scale
    monkeypatch.setattr(bridge, "HOOK_MIN_VECTOR", 0.0)
    monkeypatch.setattr(bridge, "HOOK_MIN_VECTOR_SAME_PROJECT", 0.0)
    assert client.post("/api/agent/recall", json=q).json()["notes"]
    monkeypatch.setattr(bridge, "HOOK_MIN_VECTOR", 1.01)
    monkeypatch.setattr(bridge, "HOOK_MIN_VECTOR_SAME_PROJECT", 1.01)
    assert client.post("/api/agent/recall", json=q).json()["notes"] == []
    q["hook"] = False                                       # the CLI asks on purpose: keyword hits count
    assert client.post("/api/agent/recall", json=q).json()["notes"]


def test_recall_on_empty_memory_is_empty(client):
    r = client.post("/api/agent/recall", json={"query": "anything at all here", "cwd": "C:/work/shop"}).json()
    assert r["notes"] == [] and r["context"] == ""


@pytest.mark.parametrize("bad", ["C:/Windows/win.ini", "{root}/C--work-shop", "{root}/C--work-shop/s1/subagents/x.jsonl",
                                 "{root}/nope.jsonl"])
def test_learn_accepts_only_session_transcripts(client, bad):
    path = bad.format(root=client.root)
    r = client.post("/api/agent/learn", json={"transcript": path})
    assert r.status_code == 400


def test_learn_waits_for_quiet_then_imports_only_new_turns(client):
    path = str(client.root / "C--work-shop" / "s1.jsonl")
    client.put("/api/settings", json={"settings": {"agent_idle_min": 60}})
    assert client.post("/api/agent/learn", json={"transcript": path}).json()["queued"] == 1
    r = client.post("/api/agent/learn/run").json()
    assert r["started"] is False and r["pending"] == 1                  # the session is still busy

    client.put("/api/settings", json={"settings": {"agent_idle_min": 0}})
    r = client.post("/api/agent/learn/run").json()
    assert r["started"] is True and r["pending"] == 0
    d = wait_done(client)
    assert d["job"]["status"] == "done" and d["job"]["notes"]["created"] >= 1
    st = client.get("/api/agent").json()
    assert st["learned_sessions"] == 1

    # queued again with nothing new: nothing runs
    client.post("/api/agent/learn", json={"transcript": path})
    assert client.post("/api/agent/learn/run").json()["started"] is False


def test_session_end_is_learned_without_waiting(client):
    client.put("/api/settings", json={"settings": {"agent_idle_min": 600}})
    path = str(client.root / "C--work-blog" / "s2.jsonl")
    client.post("/api/agent/learn", json={"transcript": path, "final": True})
    assert client.post("/api/agent/learn/run").json()["started"] is True
    wait_done(client)


def test_learning_off_keeps_the_queue(client):
    client.put("/api/settings", json={"settings": {"agent_learn": False, "agent_idle_min": 0}})
    client.post("/api/agent/learn", json={"transcript": str(client.root / "C--work-shop" / "s1.jsonl")})
    r = client.post("/api/agent/learn/run").json()
    assert r["started"] is False and r["pending"] == 1 and r["learn"] is False


# ---- the hook script, against a real server ----
def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def live(client):
    import uvicorn

    port = free_port()
    srv = uvicorn.Server(uvicorn.Config(client.server.app, host="127.0.0.1", port=port, log_level="error", lifespan="off"))
    t = threading.Thread(target=srv.run, daemon=True)
    t.start()
    for _ in range(100):
        if srv.started:
            break
        time.sleep(0.05)
    client.url = f"http://127.0.0.1:{port}"
    yield client
    srv.should_exit = True
    t.join(5)


NODE = shutil.which("node")


def run_hook(url, event, home, **env):
    from brain.cli import HOOK
    e = {k: v for k, v in os.environ.items() if k != "BRAIN_HOOK_OFF"}
    e.update({"BRAIN_URL": url, "HOME": str(home), "USERPROFILE": str(home), **env})
    r = subprocess.run([NODE, str(HOOK)], input=json.dumps(event), capture_output=True, text=True, timeout=20, env=e)
    assert r.returncode == 0, r.stderr
    return r.stdout


@pytest.mark.skipif(not NODE, reason="node is not installed")
def test_hook_adds_context_and_queues_learning(live, tmp_path):
    learn_all(live)
    out = run_hook(live.url, {"hook_event_name": "UserPromptSubmit", "prompt": "how do we deploy the shop api with helm?",
                              "cwd": "C:/work/shop", "session_id": "x"}, tmp_path)
    ctx = json.loads(out)["hookSpecificOutput"]
    assert ctx["hookEventName"] == "UserPromptSubmit" and "Brain (long-term memory" in ctx["additionalContext"]

    assert run_hook(live.url, {"hook_event_name": "UserPromptSubmit", "prompt": "/clear", "cwd": "C:/work/shop"}, tmp_path) == ""
    assert run_hook(live.url, {"hook_event_name": "UserPromptSubmit", "prompt": "how do we deploy the shop api with helm?",
                               "cwd": "C:/work/shop"}, tmp_path, BRAIN_HOOK_OFF="1") == ""
    (tmp_path / ".brain-off").write_text("")
    assert run_hook(live.url, {"hook_event_name": "UserPromptSubmit", "prompt": "how do we deploy the shop api with helm?",
                               "cwd": "C:/work/shop"}, tmp_path) == ""
    (tmp_path / ".brain-off").unlink()

    path = str(live.root / "C--work-shop" / "s1.jsonl")
    assert run_hook(live.url, {"hook_event_name": "Stop", "transcript_path": path, "session_id": "s1"}, tmp_path) == ""
    assert live.get("/api/agent").json()["pending"] == 1


@pytest.mark.skipif(not NODE, reason="node is not installed")
def test_hook_is_silent_when_brain_is_down(tmp_path):
    t0 = time.time()
    out = run_hook(f"http://127.0.0.1:{free_port()}", {"hook_event_name": "UserPromptSubmit",
                                                       "prompt": "a long enough prompt here", "cwd": "."}, tmp_path)
    assert out == "" and time.time() - t0 < 10
    assert run_hook("http://127.0.0.1:1", "not json at all", tmp_path) == ""


# ---- hook wiring in a settings file ----
def test_hook_install_is_idempotent_and_uninstall_keeps_other_hooks(tmp_path):
    from brain.cli import hook_install, hook_status, hook_uninstall
    p = tmp_path / "settings.json"
    other = {"type": "command", "command": "node other-hook.js"}
    p.write_text(json.dumps({"model": "opus", "hooks": {"Stop": [{"hooks": [other]}]}}))
    hook_install(p)
    hook_install(p)
    d = json.loads(p.read_text())
    assert d["model"] == "opus"
    assert len(d["hooks"]["Stop"]) == 2 and d["hooks"]["Stop"][0]["hooks"][0] == other
    assert len(d["hooks"]["UserPromptSubmit"]) == 1 and len(d["hooks"]["SessionEnd"]) == 1
    assert (tmp_path / "settings.json.brain-backup").exists()
    assert "UserPromptSubmit" in hook_status(p)
    hook_uninstall(p)
    d = json.loads(p.read_text())
    assert d["hooks"] == {"Stop": [{"hooks": [other]}]} and hook_status(p) == "Hook not installed."


def test_autostart_writes_and_removes_a_login_script(tmp_path, monkeypatch):
    from brain.cli import autostart
    monkeypatch.setenv("BRAIN_STARTUP_DIR", str(tmp_path))
    assert autostart("status") == "Does not start at login."
    autostart("on")
    vbs = (tmp_path / "brain-memory.vbs").read_text()
    assert "serve" in vbs and ", 0, False" in vbs                     # hidden, does not wait
    assert autostart("status").startswith("Starts at login")
    autostart("off")
    assert not (tmp_path / "brain-memory.vbs").exists()


# ---- the MCP server, over stdio, against a real server ----
def test_mcp_server_recall_remember_get_forget(live, tmp_path):
    import asyncio
    import sys

    from mcp import ClientSession
    from mcp.client.stdio import StdioServerParameters, stdio_client

    learn_all(live)
    env = {**os.environ, "BRAIN_URL": live.url, "BRAIN_MCP_CWD": "C:/work/shop"}
    params = StdioServerParameters(command=sys.executable, args=["-m", "brain.mcp_server"], env=env)

    def text(res):
        return "".join(getattr(c, "text", "") for c in res.content)

    async def go():
        async with stdio_client(params) as (r, w):
            async with ClientSession(r, w) as s:
                await s.initialize()
                names = {t.name for t in (await s.list_tools()).tools}
                assert names == {"recall", "remember", "get_note", "forget", "search_repo", "read_repo"}
                got = text(await s.call_tool("recall", {"query": "How does the shop deploy? Django Helm"}))
                assert "shop" in got and "[n-" in got, got
                saved = text(await s.call_tool("remember", {"fact": "The shop's staging database moved to db-2 on 2026-12-20."}))
                assert "created" in saved, saved
                created = next(l for l in saved.splitlines() if l.startswith("created:"))
                nid = created.split("[")[-1].rstrip("]")
                note = text(await s.call_tool("get_note", {"note_id": nid}))
                assert "db-2" in note
                origin = live.get(f"/api/memory/notes/{nid}").json()["origin"]
                assert origin["project"] == "shop" and origin["via"] == "mcp"       # it records where it came from
                assert "Forgot" in text(await s.call_tool("forget", {"note_id": nid, "reason": "test"}))
                assert text(await s.call_tool("get_note", {"note_id": nid})).startswith("brain:")   # gone
    asyncio.run(go())


def _case(path, cid, status, title, fix):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"---\nid: {cid}\ntitle: {title}\nstatus: {status}\nplatform: windows\n"
                    f"where: tests\ncreated: 2026-11-02\n---\n\n## Checks\n- ran it\n\n"
                    f"## Cause\nThe database container was not running.\n\n## Fix\n{fix}\n", encoding="utf-8")


def test_troubleshooting_cases_become_notes_and_follow_their_status(client, tmp_path, monkeypatch):
    troot = tmp_path / "pipeline"
    monkeypatch.setenv("BRAIN_TROUBLE_ROOT", str(troot))
    repo = troot / "repos" / "acme__shop-api.troubleshooting"
    _case(repo / "T-001.md", "T-001", "approved", "Every PG test times out", "Start Docker Desktop, then rerun.")
    _case(repo / "T-002.md", "T-002", "draft", "Not yet approved", "Nothing.")
    _case(troot / "troubleshooting" / "M-001.md", "M-001", "approved", "Screenshots fail: no Edge", "Use Chromium.")

    r = client.post("/api/agent/trouble/sync").json()
    assert (r["cases"], r["added"]) == (2, 2), r
    mem = client.server.S.memory
    mine = [n for n in mem.store.all_notes() if "troubleshooting" in n.tags]
    assert len(mine) == 2
    pg = next(n for n in mine if "PG" in n.title)
    assert pg.kind == "procedural" and "shop-api" in pg.tags
    assert "Start Docker Desktop" in pg.content and "Cause:" in pg.content
    assert mem.source_of(pg) == "Troubleshooting · shop-api"
    pg = {"id": pg.id}

    # unchanged: nothing to do; changed: the same note is updated
    assert client.post("/api/agent/trouble/sync").json()["added"] == 0
    _case(repo / "T-001.md", "T-001", "approved", "Every PG test times out", "Start Docker Desktop and wait for it.")
    r = client.post("/api/agent/trouble/sync").json()
    assert (r["added"], r["updated"]) == (0, 1), r
    assert "wait for it" in client.server.S.memory.store.get_note(pg["id"]).content

    # retired: the note goes
    _case(repo / "T-001.md", "T-001", "retired", "Every PG test times out", "x")
    r = client.post("/api/agent/trouble/sync").json()
    assert r["removed"] == 1 and client.server.S.memory.store.get_note(pg["id"]) is None


def test_notes_learned_on_their_own_wait_for_review_but_are_recalled(client):
    assert client.get("/api/memory/review").json()["count"] == 0
    client.put("/api/settings", json={"settings": {"agent_idle_min": 0}})
    client.post("/api/agent/learn", json={"transcript": str(client.root / "C--work-shop" / "s1.jsonl"), "final": True})
    assert client.post("/api/agent/learn/run").json()["started"] is True
    wait_done(client)
    q = client.get("/api/memory/review").json()
    assert q["count"] >= 1 and q["since"], q
    first = q["notes"][0]
    assert first["review"] == "pending" and first["source"] == "shop"

    r = client.post("/api/agent/recall", json={"query": "How does the shop deploy? Helm", "cwd": "C:/work/shop",
                                               "min_score": 0}).json()
    assert any(n["id"] == first["id"] for n in r["notes"]), r        # used before it is reviewed

    r = client.post("/api/memory/review/approve", json={"ids": [first["id"]]}).json()
    assert r["approved"] == 1 and r["left"] == q["count"] - 1
    assert client.get(f"/api/memory/notes/{first['id']}").json()["review"] == ""
    client.post("/api/memory/review/approve", json={})
    assert client.get("/api/memory/review").json()["count"] == 0


def test_notes_the_user_imports_need_no_review(client):
    learn_all(client)
    assert client.server.S.store.note_count() and client.get("/api/memory/review").json()["count"] == 0


class FakeReranker:
    ready = True
    status = "ready"

    def scores(self, query, texts):            # relevant: the note names Helm and the prompt asks about it
        return [0.9 if "helm" in query.lower() and "helm" in t.lower() else 0.02 for t in texts]


def test_hook_keeps_only_notes_the_reranker_finds_relevant(client):
    learn_all(client)
    client.server.S.memory.reranker = FakeReranker()
    try:
        r = client.post("/api/agent/recall", json={"query": "which tool deploys the shop to staging: helm?",
                                                   "cwd": "C:/work/shop", "hook": True}).json()
        assert r["notes"] and all("helm" in (n["content"] + n["title"]).lower() for n in r["notes"]), r
        r = client.post("/api/agent/recall", json={"query": "write me a limerick about penguins and snow",
                                                   "cwd": "C:/work/shop", "hook": True}).json()
        assert r["notes"] == [], r
    finally:
        client.server.S.memory.reranker = None


def test_hook_usage_counts_notes_the_reply_drew_on(client):
    from datetime import datetime, timezone

    from test_import import write_session
    learn_all(client)
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    path = write_session(client.root, "C--work-shop", "s9", [
        entry("user", "How does the shop deploy, which cluster?", uid="q1", ts=now, sid="s9"),
        entry("assistant", "It deploys with Helm to the staging cluster; the shop API itself runs Django on Postgres.",
              uid="r1", ts=now, sid="s9"),
    ])
    r = client.post("/api/agent/recall", json={"query": "How does the shop deploy, which cluster? Helm",
                                               "cwd": "C:/work/shop", "hook": True, "transcript": str(path)}).json()
    assert r["notes"], r
    assert client.get("/api/agent").json()["usage"]["waiting"] == 1
    client.put("/api/settings", json={"settings": {"agent_idle_min": 0}})
    client.post("/api/agent/learn", json={"transcript": str(path), "final": True})
    client.post("/api/agent/learn/run")
    wait_done(client)
    u = client.get("/api/agent").json()["usage"]
    assert u["waiting"] == 0 and u["sessions"] == 1 and u["injected"] == len(r["notes"]), u
    assert u["used"] >= 1 and 0 < u["precision"] <= 1, u
