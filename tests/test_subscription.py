"""The subscription backend (Claude Code CLI), driven through a fake `claude` script."""
import json
import sys
import time
from pathlib import Path

import pytest

from brain.claude_code import ClaudeCodeLLM, find_claude, transcript

FAKE = str(Path(__file__).parent / "fixtures" / "fake_claude.py")


class Sub:
    """Stands in for SubscriptionInfo: logged in, no subprocess."""
    exe = "fake-claude"
    available = True
    logged_in = True
    plan = "max"

    def refresh(self, force=False):
        return self

    def to_dict(self):
        return {"installed": True, "logged_in": True, "plan": "max", "error": ""}


@pytest.fixture
def sub(tmp_path, monkeypatch):
    monkeypatch.setenv("BRAIN_DATA", str(tmp_path))
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    log = tmp_path / "calls.jsonl"
    monkeypatch.setenv("FAKE_LOG", str(log))
    import importlib

    from brain import config
    importlib.reload(config)
    from brain import server
    importlib.reload(server)
    server.init_state(load_model=False)
    agent = server.S.agent
    agent.sub = Sub()
    cc = ClaudeCodeLLM("fake-claude")
    cc.cmd = [sys.executable, FAKE]
    agent._cc = cc
    from fastapi.testclient import TestClient

    def calls():
        return [json.loads(l) for l in log.read_text(encoding="utf-8").splitlines()] if log.exists() else []

    with TestClient(server.app) as c:
        yield c, calls, monkeypatch


def send(c, cid, text, **kw):
    r = c.post(f"/api/chats/{cid}/send", json={"text": text, **kw})
    assert r.status_code == 200, r.text
    return [json.loads(l[6:]) for l in r.text.splitlines() if l.startswith("data: ")]


def test_auto_uses_subscription_without_key(sub):
    c, _, _ = sub
    s = c.get("/api/status").json()
    assert s["mode"] == "subscription" and s["subscription"]["plan"] == "max"
    assert "email" not in json.dumps(s), "no personal details from the CLI reach the browser"


def test_api_key_wins_in_auto_and_backend_setting_overrides(sub, monkeypatch):
    c, _, _ = sub
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-0000000000")
    assert c.get("/api/status").json()["mode"] == "live"
    c.put("/api/settings", json={"settings": {"backend": "subscription"}})
    assert c.get("/api/status").json()["mode"] == "subscription"
    c.put("/api/settings", json={"settings": {"backend": "demo"}})
    assert c.get("/api/status").json()["mode"] == "demo"
    c.put("/api/settings", json={"settings": {"backend": "nonsense"}})
    assert c.get("/api/settings").json()["settings"]["backend"] == "auto"


def test_turn_streams_isolated_cli_and_costs_nothing(sub, monkeypatch):
    c, calls, _ = sub
    note = {"notes": [{"title": "Has a dog called Pixel", "content": "The user has a dog called Pixel.", "kind": "semantic",
                       "keywords": ["dog", "pixel"], "tags": ["pets"], "context": "Pet.", "importance": 0.6}]}
    monkeypatch.setenv("FAKE_STRUCT", json.dumps(note))
    cid = c.post("/api/chats", json={}).json()["id"]
    ev = send(c, cid, "I have a dog called Pixel.")
    types = [e["type"] for e in ev]
    assert "thinking" in types and "text" in types and types[-1] == "end"
    mem = [e for e in ev if e["type"] == "memory"][0]
    assert [e["type"] for e in mem["events"]] == ["created"]

    answer_call, extract_call = calls()[0], calls()[1]
    a = answer_call["args"]
    # isolated: no tools, no settings/hooks/plugins, no MCP, no saved session; the chosen model and effort
    for flag in ("--no-session-persistence", "--strict-mcp-config"):
        assert flag in a
    assert a[a.index("--tools") + 1] == "" and a[a.index("--setting-sources") + 1] == ""
    assert a[a.index("--model") + 1] == "claude-opus-5-6" and a[a.index("--effort") + 1] == "medium"
    assert a[a.index("--output-format") + 1] == "stream-json"
    assert "<recalled_memories" in answer_call["prompt"]
    e = extract_call["args"]
    assert e[e.index("--model") + 1] == "claude-haiku-5-5" and "--json-schema" in e

    msg = c.get(f"/api/chats/{cid}").json()["messages"][1]
    assert msg["content"].startswith("You said:") and msg["meta"]["thinking"] == "Thinking it over."
    t = c.get("/api/metrics").json()["turns"][0]
    assert t["mode"] == "subscription" and t["cost"] == 0 and t["input_tokens"] == 12


def test_history_goes_in_as_a_transcript(sub):
    c, calls, _ = sub
    cid = c.post("/api/chats", json={}).json()["id"]
    send(c, cid, "First message here.")
    send(c, cid, "Second message here.")
    p = [x for x in calls() if "stream-json" in x["args"]][-1]["prompt"]
    assert "<conversation>" in p and "<user>\nFirst message here.\n</user>" in p and p.rstrip().endswith("Second message here.")


def test_usage_limit_is_a_clear_error(sub, monkeypatch):
    c, _, _ = sub
    monkeypatch.setenv("FAKE_CLAUDE", "limit")
    cid = c.post("/api/chats", json={}).json()["id"]
    ev = send(c, cid, "Hello")
    err = [e for e in ev if e["type"] == "error"][0]
    assert err["kind"] == "rate_limit" and "usage limit" in err["message"]


def test_crash_reports_stderr(sub, monkeypatch):
    c, _, _ = sub
    monkeypatch.setenv("FAKE_CLAUDE", "crash")
    cid = c.post("/api/chats", json={}).json()["id"]
    err = [e for e in send(c, cid, "Hello") if e["type"] == "error"][0]
    assert "boom" in err["message"]


def test_stop_kills_the_cli(sub, monkeypatch):
    c, _, _ = sub
    monkeypatch.setenv("FAKE_CLAUDE", "slow")
    cid = c.post("/api/chats", json={}).json()["id"]
    with c.stream("POST", f"/api/chats/{cid}/send", json={"text": "Tell me a long story"}) as r:
        seen = 0
        for line in r.iter_lines():
            if line.startswith("data: ") and json.loads(line[6:])["type"] == "text":
                seen += 1
                if seen == 3:
                    t0 = time.time()
                    assert c.post(f"/api/chats/{cid}/stop").json()["stopped"]
            if line.startswith("data: ") and json.loads(line[6:])["type"] == "end":
                break
    assert time.time() - t0 < 5, "stop ends the CLI run promptly"
    msg = c.get(f"/api/chats/{cid}").json()["messages"][1]
    assert msg["meta"]["stopped"] is True and len(msg["content"].split()) < 150


def test_transcript_and_find_claude(monkeypatch, tmp_path):
    assert transcript([{"role": "user", "content": "hi"}]) == "hi"
    t = transcript([{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}, {"role": "user", "content": "c"}])
    assert "<assistant>\nb\n</assistant>" in t and t.endswith("c")
    monkeypatch.setenv("BRAIN_CLAUDE_BIN", str(tmp_path / "missing"))
    assert find_claude() is None
    exe = tmp_path / "claude.exe"
    exe.write_text("")
    monkeypatch.setenv("BRAIN_CLAUDE_BIN", str(exe))
    assert find_claude() == str(exe)


def test_claude_code_gets_the_search_tool_and_nothing_else(sub):
    c, calls, _ = sub
    cid = c.post("/api/chats", json={}).json()["id"]
    send(c, cid, "Where do I live?")
    args = next(x["args"] for x in calls() if "stream-json" in x["args"])
    url = json.loads(args[args.index("--mcp-config") + 1])["mcpServers"]["brain"]["url"]
    assert url.startswith("http://127.0.0.1:") and "/api/agent/tools/" in url
    assert args[args.index("--allowedTools") + 1] == "mcp__brain__search_memory" and args[args.index("--tools") + 1] == ""
    assert "--strict-mcp-config" in args and c.post(url[url.index("/api"):], json={}).status_code == 404, "over with the answer"
    off = c.post("/api/chats", json={"memory_on": False}).json()["id"]
    send(c, off, "Where do I live?")
    assert "--allowedTools" not in [x["args"] for x in calls() if "stream-json" in x["args"]][-1]


def test_a_login_check_does_not_look_like_being_signed_out(monkeypatch):
    """The page asks for the status all the time; a message sent during a check was answered by the demo engine."""
    import subprocess
    import threading
    from types import SimpleNamespace as NS

    from brain import claude_code
    info, seen = claude_code.SubscriptionInfo(), []
    monkeypatch.setattr(claude_code, "find_claude", lambda: "claude")
    ok = NS(stdout='{"loggedIn": true, "authMethod": "claude.ai", "subscriptionType": "max"}')

    def slow(*a, **kw):
        time.sleep(0.3)
        return ok

    def ask():
        t = time.time()
        seen.append((info.refresh().available, time.time() - t))

    def both():
        seen.clear()
        ts = [threading.Thread(target=ask) for _ in range(3)]
        [t.start() for t in ts], [t.join() for t in ts]
        return sorted(seen, key=lambda x: x[1])

    monkeypatch.setattr(subprocess, "run", slow)
    assert all(a for a, _ in both()), "the first time they wait for the check"
    info.checked = 1.0                                 # a minute later
    again = both()
    assert all(a for a, _ in again) and again[0][1] < 0.2, "now they go on with what was known"

    def broken(*a, **kw):
        raise subprocess.TimeoutExpired("claude", 20)
    monkeypatch.setattr(subprocess, "run", broken)
    assert info.refresh(force=True).available and "Couldn't check" in info.error
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: NS(stdout='{"loggedIn": false}'))
    assert not info.refresh(force=True).available and "isn't signed in" in info.error
