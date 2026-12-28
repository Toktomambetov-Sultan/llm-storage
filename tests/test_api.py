import json
import os

import pytest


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
        yield c


def events(resp):
    out = []
    for line in resp.text.splitlines():
        if line.startswith("data: "):
            out.append(json.loads(line[6:]))
    return out


def send(client, cid, text, **kw):
    r = client.post(f"/api/chats/{cid}/send", json={"text": text, **kw})
    assert r.status_code == 200, r.text
    return events(r)


def test_status_is_demo_without_key(client):
    s = client.get("/api/status").json()
    assert s["mode"] == "demo" and s["has_key"] is False


def test_full_turn_streams_and_remembers(client):
    cid = client.post("/api/chats", json={}).json()["id"]
    ev = send(client, cid, "My name is Sam and I live in Lisbon.")
    types = [e["type"] for e in ev]
    for t in ("user", "recall", "assistant_start", "text", "done", "memory", "end"):
        assert t in types, t
    mem = [e for e in ev if e["type"] == "memory"][0]
    assert any(e["type"] == "created" for e in mem["events"])
    chat = client.get(f"/api/chats/{cid}").json()
    assert chat["chat"]["title"].startswith("My name is Sam")
    assert [m["role"] for m in chat["messages"]] == ["user", "assistant"]
    assert chat["messages"][1]["content"]

    cid2 = client.post("/api/chats", json={}).json()["id"]
    ev = send(client, cid2, "Where do I live?")
    rec = [e for e in ev if e["type"] == "recall"][0]
    assert any("Lisbon" in i["content"] for i in rec["items"]), "a new chat recalls from long-term memory"
    text = "".join(e["text"] for e in ev if e["type"] == "text")
    assert "Lisbon" in text


def test_memory_off_chat_neither_recalls_nor_writes(client):
    cid = client.post("/api/chats", json={"memory_on": False}).json()["id"]
    ev = send(client, cid, "My favourite food is ramen.")
    assert not any(e["type"] == "memory" for e in ev)
    assert client.get("/api/status").json()["notes"] == 0


def test_empty_and_too_long_messages_are_refused(client):
    cid = client.post("/api/chats", json={}).json()["id"]
    assert client.post(f"/api/chats/{cid}/send", json={"text": "   "}).status_code == 400
    assert client.post(f"/api/chats/{cid}/send", json={"text": "x" * 40000}).status_code == 413
    assert client.post("/api/chats/nope/send", json={"text": "hi"}).status_code == 404


def test_regenerate_and_edit(client):
    cid = client.post("/api/chats", json={}).json()["id"]
    send(client, cid, "I have two cats.")
    send(client, cid, "regenerate placeholder", regenerate=True)
    msgs = client.get(f"/api/chats/{cid}").json()["messages"]
    assert [m["role"] for m in msgs] == ["user", "assistant"]
    assert msgs[0]["content"] == "I have two cats."
    send(client, cid, "I have three cats.", edit_of=msgs[0]["id"])
    msgs = client.get(f"/api/chats/{cid}").json()["messages"]
    assert len(msgs) == 2 and msgs[0]["content"] == "I have three cats."
    assert client.post(f"/api/chats/{cid}/send", json={"text": "x", "edit_of": "m-missing"}).status_code == 404


def test_regenerate_on_empty_chat(client):
    cid = client.post("/api/chats", json={}).json()["id"]
    assert client.post(f"/api/chats/{cid}/send", json={"regenerate": True}).status_code == 400


def test_chat_crud(client):
    c = client.post("/api/chats", json={"title": "  "}).json()
    assert c["title"] == "New chat"
    cid = c["id"]
    assert client.patch(f"/api/chats/{cid}", json={"title": ""}).status_code == 400
    assert client.patch(f"/api/chats/{cid}", json={"title": "Renamed", "pinned": True}).json()["pinned"] is True
    assert client.patch(f"/api/chats/{cid}", json={"model": "gpt-9"}).status_code == 400
    assert client.delete(f"/api/chats/{cid}").status_code == 200
    assert client.get(f"/api/chats/{cid}").status_code == 404


def test_notes_api(client):
    r = client.post("/api/memory/notes", json={"content": "I am allergic to shellfish."})
    assert r.status_code == 200
    nid = [e for e in r.json()["events"] if e["type"] == "created"][0]["id"]
    n = client.get(f"/api/memory/notes/{nid}").json()
    assert "shellfish" in n["markdown"]
    assert client.patch(f"/api/memory/notes/{nid}", json={"content": ""}).status_code == 400
    assert client.patch(f"/api/memory/notes/{nid}", json={"kind": "weird"}).status_code == 400
    n = client.patch(f"/api/memory/notes/{nid}", json={"content": "Allergic to shellfish and nuts.", "tags": ["health"]}).json()
    assert n["tags"] == ["health"]
    assert client.get("/api/memory/notes?q=nuts").json()["notes"][0]["id"] == nid
    assert client.post("/api/memory/search", json={"q": "allergy shellfish"}).json()["items"]
    assert client.get("/api/memory/graph").json()["nodes"]
    assert client.get("/api/memory/notes/..%2F..%2Fsecrets").status_code == 404
    assert client.delete(f"/api/memory/notes/{nid}").status_code == 200
    assert client.get(f"/api/memory/notes/{nid}").status_code == 404
    assert client.post("/api/memory/notes", json={"content": ""}).status_code == 400


def test_settings_validate_and_never_return_the_key(client):
    r = client.put("/api/settings", json={"api_key": "not-a-key"})
    assert r.status_code == 400
    r = client.put("/api/settings", json={"api_key": "sk-ant-api03-" + "a" * 40, "settings": {"recall_k": 999, "effort": "bogus"}})
    body = r.json()
    assert body["has_key"] is True and "sk-ant" not in r.text
    assert body["settings"]["recall_k"] == 20 and body["settings"]["effort"] == "medium"
    assert client.get("/api/status").json()["mode"] == "live"
    client.put("/api/settings", json={"settings": {"force_demo": True}})
    assert client.get("/api/status").json()["mode"] == "demo"
    client.put("/api/settings", json={"api_key": ""})
    assert client.get("/api/settings").json()["has_key"] is False


def test_metrics_record_turns(client):
    cid = client.post("/api/chats", json={}).json()["id"]
    send(client, cid, "I run every morning at six.")
    m = client.get("/api/metrics").json()
    assert m["all"]["turns"] == 1 and m["memory_on"]["turns"] == 1
    assert m["turns"][0]["notes_written"] >= 1


def test_resubscribe_when_idle(client):
    cid = client.post("/api/chats", json={}).json()["id"]
    ev = events(client.get(f"/api/chats/{cid}/stream"))
    assert ev[-1]["type"] == "end"


def test_pages_are_served(client):
    assert client.get("/").status_code == 200
    assert client.get("/how").status_code == 200
