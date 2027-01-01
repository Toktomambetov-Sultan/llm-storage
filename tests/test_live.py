"""The live (Claude) path, driven through a fake Anthropic client: no network, no key needed.

It checks what we send to the SDK and how its stream, usage, refusals, schema failures and
errors are turned into chat events, notes and metrics.
"""
import json
from types import SimpleNamespace as NS

import anthropic
import httpx
import pytest

from brain.adapt import Sign
from brain.llm import ClaudeLLM, Extraction, LinkChoice, LinkDecision, NoteDraft


def delta(kind, text):
    d = NS(type=kind, thinking=text) if kind == "thinking_delta" else NS(type=kind, text=text)
    return NS(type="content_block_delta", delta=d)


def usage(i=100, o=20, cr=0, cw=0):
    return NS(input_tokens=i, output_tokens=o, cache_read_input_tokens=cr, cache_creation_input_tokens=cw)


class FakeStream:
    def __init__(self, events, final, exc=None):
        self.events, self.final, self.exc = events, final, exc

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    def __aiter__(self):
        return self._gen()

    async def _gen(self):
        for e in self.events:
            yield e
        if self.exc:
            raise self.exc

    async def get_final_message(self):
        return self.final


class FakeClient:
    """Records calls; answers streams from `script` and parse() from `parsed`."""

    def __init__(self):
        self.calls = []
        self.script = []           # list of FakeStream factories, one per stream call
        self.parsed = []           # list of parse() results (or exceptions), one per call
        outer = self

        class _Msgs:
            def stream(self, **kw):
                outer.calls.append(("messages.stream", kw))
                return outer.script.pop(0)()

            async def parse(self, **kw):
                outer.calls.append(("messages.parse", kw))
                r = outer.parsed.pop(0) if outer.parsed else NS(parsed_output=None, stop_reason="end_turn", usage=usage(10, 2))
                if isinstance(r, Exception):
                    raise r
                return r

        class _BetaMsgs:
            def stream(self, **kw):
                outer.calls.append(("beta.messages.stream", kw))
                return outer.script.pop(0)()

        self.messages = _Msgs()
        self.beta = NS(messages=_BetaMsgs())


def answer(text="Hello there.", thinking="Considering.", stop="end_turn", model="claude-opus-5-6", u=None, exc=None):
    evs = ([delta("thinking_delta", thinking)] if thinking else []) + [delta("text_delta", w + " ") for w in text.split()]
    return lambda: FakeStream(evs, NS(usage=u or usage(), stop_reason=stop, model=model), exc)


def api_error(cls, status):
    req = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    return cls("boom", response=httpx.Response(status, request=req), body=None)


@pytest.fixture
def live(tmp_path, monkeypatch):
    monkeypatch.setenv("BRAIN_DATA", str(tmp_path))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-0000")
    import importlib

    from brain import config
    importlib.reload(config)
    from brain import server
    importlib.reload(server)
    server.init_state(load_model=False)
    llm = ClaudeLLM("sk-ant-test-0000")
    fake = FakeClient()
    llm.client = fake
    server.S.agent._claude = ("sk-ant-test-0000", llm)
    from fastapi.testclient import TestClient

    with TestClient(server.app) as c:
        yield c, fake


def send(c, cid, text, **kw):
    r = c.post(f"/api/chats/{cid}/send", json={"text": text, **kw})
    assert r.status_code == 200, r.text
    return [json.loads(l[6:]) for l in r.text.splitlines() if l.startswith("data: ")]


def note(title, content, kind="semantic", kw=("pixel", "dog")):
    return NoteDraft(title=title, content=content, kind=kind, keywords=list(kw), tags=["pets"], context="About the user's pet.", importance=0.6)


def test_status_is_live_with_key(live):
    c, _ = live
    assert c.get("/api/status").json()["mode"] == "live"


def test_live_turn_request_events_notes_and_cost(live):
    c, fake = live
    fake.script = [answer("Nice to meet Pixel!", u=usage(1000, 50, cr=2000, cw=500))]
    fake.parsed = [NS(parsed_output=Extraction(notes=[note("Has a dog called Pixel", "The user has a dog called Pixel.")]),
                      stop_reason="end_turn", usage=usage(300, 80))]
    cid = c.post("/api/chats", json={}).json()["id"]
    ev = send(c, cid, "I have a dog called Pixel.")
    types = [e["type"] for e in ev]
    assert types.index("thinking") < types.index("text") < types.index("done") < types.index("memory") < types.index("end")

    # the answer request: Opus goes through the beta endpoint with server-side fallbacks
    name, kw = fake.calls[0]
    assert name == "beta.messages.stream"
    assert kw["model"] == "claude-opus-5-6" and kw["fallbacks"] == "default"
    assert kw["betas"] == ["server-side-fallback-2026-07-01"]
    assert kw["thinking"] == {"type": "adaptive", "display": "summarized"}
    assert kw["output_config"] == {"effort": "medium"} and kw["cache_control"] == {"type": "ephemeral"}
    assert kw["messages"][-1]["role"] == "user" and "<recalled_memories" in kw["messages"][-1]["content"]

    # the extraction request: structured output on the memory model
    name, kw = fake.calls[1]
    assert name == "messages.parse" and kw["model"] == "claude-haiku-5-5" and kw["output_format"] is Extraction

    mem = [e for e in ev if e["type"] == "memory"][0]
    assert [e["type"] for e in mem["events"]] == ["created"]
    msg = c.get(f"/api/chats/{cid}").json()["messages"][1]
    assert msg["content"].strip() == "Nice to meet Pixel!"
    assert msg["meta"]["thinking"] == "Considering." and msg["meta"]["model"] == "claude-opus-5-6"

    t = c.get("/api/metrics").json()["turns"][0]
    # answer: 1000*4 + 2000*0.2 + 500*5 + 50*20 = 7900 per million; memory: 300*0.1 + 80*0.5 = 70
    assert t["cost"] == pytest.approx((7900 + 70) / 1e6)


def test_haiku_answers_without_fallbacks(live):
    c, fake = live
    cid = c.post("/api/chats", json={"model": "claude-haiku-5-5"}).json()["id"]
    fake.script = [answer("Hi.")]
    send(c, cid, "Hello")
    name, kw = fake.calls[0]
    assert name == "messages.stream" and "fallbacks" not in kw and "betas" not in kw


def test_fallback_model_is_recorded_and_priced(live):
    c, fake = live
    fake.script = [answer("Sure.", model="claude-opus-4-8", u=usage(1000, 100))]
    cid = c.post("/api/chats", json={}).json()["id"]
    send(c, cid, "What is two plus two?")
    msg = c.get(f"/api/chats/{cid}").json()["messages"][1]
    assert msg["meta"]["model"] == "claude-opus-4-8"
    t = c.get("/api/metrics").json()["turns"][0]
    assert t["cost"] == pytest.approx((1000 * 5 + 100 * 25) / 1e6 + (10 * 0.1 + 2 * 0.5) / 1e6)


def test_refusal_adds_a_note(live):
    c, fake = live
    fake.script = [answer("I", stop="refusal")]
    cid = c.post("/api/chats", json={}).json()["id"]
    send(c, cid, "something")
    msg = c.get(f"/api/chats/{cid}").json()["messages"][1]
    assert "can't help" in msg["content"] and msg["meta"]["stop_reason"] == "refusal"


def test_max_tokens_marks_truncated(live):
    c, fake = live
    fake.script = [answer("A long answer", stop="max_tokens")]
    cid = c.post("/api/chats", json={}).json()["id"]
    send(c, cid, "Write a lot")
    assert c.get(f"/api/chats/{cid}").json()["messages"][1]["meta"]["truncated"] is True


@pytest.mark.parametrize("cls,status,kind", [
    (anthropic.AuthenticationError, 401, "auth"),
    (anthropic.RateLimitError, 429, "rate_limit"),
    (anthropic.InternalServerError, 500, "server"),
])
def test_api_error_before_any_text_drops_the_reply(live, cls, status, kind):
    c, fake = live
    fake.script = [lambda: FakeStream([], None, api_error(cls, status))]
    cid = c.post("/api/chats", json={}).json()["id"]
    ev = send(c, cid, "Hello")
    err = [e for e in ev if e["type"] == "error"][0]
    assert err["kind"] == kind and err["message_id"] is None
    assert "memory" not in [e["type"] for e in ev], "a failed turn writes no memory"
    msgs = c.get(f"/api/chats/{cid}").json()["messages"]
    assert [m["role"] for m in msgs] == ["user"], "the empty reply is removed; the user's message stays"
    # retry: regenerate resends the same message
    fake.script = [answer("Recovered.")]
    send(c, cid, "", regenerate=True)
    msgs = c.get(f"/api/chats/{cid}").json()["messages"]
    assert [m["role"] for m in msgs] == ["user", "assistant"] and "Recovered" in msgs[1]["content"]


def test_connection_drop_mid_answer_keeps_partial_text(live):
    c, fake = live
    req = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    fake.script = [answer("Partial words here", exc=anthropic.APIConnectionError(request=req))]
    cid = c.post("/api/chats", json={}).json()["id"]
    ev = send(c, cid, "Hello")
    err = [e for e in ev if e["type"] == "error"][0]
    assert err["kind"] == "network" and err["message_id"]
    msg = c.get(f"/api/chats/{cid}").json()["messages"][1]
    assert msg["content"].startswith("Partial") and msg["meta"]["error"]["kind"] == "network"


def test_schema_failure_and_bad_json_write_nothing(live):
    c, fake = live
    fake.script = [answer("Ok."), answer("Ok.")]
    fake.parsed = [NS(parsed_output=None, stop_reason="schema_enforcement_failed", usage=usage(50, 5))]
    cid = c.post("/api/chats", json={}).json()["id"]
    ev = send(c, cid, "I live in Lisbon.")
    assert [e for e in ev if e["type"] == "memory"][0]["events"] == []
    fake.parsed = [ValueError("cut-off JSON")]     # parse() raising a validation error
    ev = send(c, cid, "I work at a bakery.")
    assert [e for e in ev if e["type"] == "memory"][0]["events"] == []
    assert c.get("/api/memory/notes").json()["total"] == 0


def test_memory_api_error_is_a_warning_not_a_lost_answer(live):
    c, fake = live
    fake.script = [answer("Noted.")]
    fake.parsed = [api_error(anthropic.RateLimitError, 429)]
    cid = c.post("/api/chats", json={}).json()["id"]
    ev = send(c, cid, "I live in Lisbon.")
    warn = [e for e in ev if e["type"] == "warning"]
    assert warn and "memory" in warn[0]["message"]
    assert "Noted" in c.get(f"/api/chats/{cid}").json()["messages"][1]["content"]


def test_link_decision_supersede_and_evolve(live):
    c, fake = live
    cid = c.post("/api/chats", json={}).json()["id"]
    fake.script = [answer("Ok."), answer("Ok.")]
    fake.parsed = [NS(parsed_output=Extraction(notes=[note("Lives in Lisbon", "The user lives in Lisbon.", kw=("lisbon", "home"))]),
                      stop_reason="end_turn", usage=usage(10, 2))]
    send(c, cid, "I live in Lisbon.")
    old = c.get("/api/memory/notes").json()["notes"][0]

    new = note("Lives in Porto", "The user moved from Lisbon to Porto.", kw=("porto", "lisbon", "home"))
    decision = LinkDecision(action="supersede", target_id=old["id"], merged_content="",
                            links=[LinkChoice(id=old["id"], why="same home, changed")],
                            evolve=[])
    fake.parsed = [NS(parsed_output=Sign(kind="none"), stop_reason="end_turn", usage=usage(10, 2)),       # adapt.py reads the message first
                   NS(parsed_output=Extraction(notes=[new]), stop_reason="end_turn", usage=usage(10, 2)),
                   NS(parsed_output=decision, stop_reason="end_turn", usage=usage(10, 2))]
    ev = send(c, cid, "I moved to Porto.")
    kinds = [e["type"] for e in [e for e in ev if e["type"] == "memory"][0]["events"]]
    assert "created" in kinds and "superseded" in kinds
    o = c.get(f"/api/memory/notes/{old['id']}").json()
    assert o["superseded_by"], o.keys()
