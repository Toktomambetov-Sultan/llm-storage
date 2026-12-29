"""Importing past conversations: Claude Code transcripts and a claude.ai export."""
import io
import json
import time
import zipfile

import pytest

from brain.importer import parse_claude_ai, parse_claude_code, parts_of, project_name, redact


def entry(t, text=None, *, content=None, uid, ts="2026-11-02T10:00:00Z", cwd="C:/work/shop", **kw):
    if content is None:
        content = [{"type": "text", "text": text}]
    e = {"type": t, "uuid": uid, "timestamp": ts, "cwd": cwd, "sessionId": kw.pop("sid", "s1"),
         "isSidechain": False, "message": {"role": t, "content": content}}
    if t == "user":
        e["origin"] = {"kind": kw.pop("kind", "human")}
    e.update(kw)
    return e


def write_session(root, project, sid, entries, title=None):
    d = root / project
    d.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(e) for e in entries]
    if title:
        lines.append(json.dumps({"type": "ai-title", "aiTitle": title, "sessionId": sid}))
    (d / f"{sid}.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return d / f"{sid}.jsonl"


SESSION = [
    entry("user", "My shop runs on Django and Postgres. My dog Rex sleeps under the desk.", uid="u1"),
    entry("assistant", "Got it.", uid="a1", content=[{"type": "thinking", "thinking": "secret thoughts"},
                                                     {"type": "text", "text": "Got it, Django it is."},
                                                     {"type": "tool_use", "id": "t1", "name": "Bash", "input": {}}]),
    entry("user", None, uid="u2", content=[{"type": "tool_result", "tool_use_id": "t1", "content": "FILE CONTENTS"}]),
    entry("user", "Base directory for this skill: ...", uid="u3", isMeta=True),
    entry("user", "Run: bash svc.sh", uid="u4", kind="sdk"),
    entry("user", "Another Claude session sent a message", uid="u5", kind="peer"),
    entry("user", "<command-name>/clear</command-name>", uid="u6", kind=None),
    entry("user", "[Request interrupted by user]", uid="u7", kind=None),
    entry("user", "This session is being continued from a previous conversation", uid="u8", isCompactSummary=True),
    entry("user", "Copied from the original", uid="u9", forkedFrom={"sessionId": "s0"}),
    entry("user", "Deploy key is sk-ant-api03-AAAAAAAAAAAAAAAAAAAAAAAAAAAA, I prefer Fridays for deploys."
                  "<system-reminder>injected</system-reminder>", uid="u10", ts="2026-11-03T09:00:00Z"),
    entry("assistant", "Fridays noted.", uid="a10", ts="2026-11-03T09:00:05Z"),
    entry("user", "My shop runs on Django and Postgres.", uid="u1"),          # duplicate uuid
]


def test_parse_claude_code_keeps_only_what_was_said(tmp_path):
    conv = parse_claude_code(write_session(tmp_path, "p", "s1", SESSION, title="Shop setup"))
    assert conv.title == "Shop setup" and conv.key == "cc:s1" and conv.app == "claude-code"
    assert [t.user[:12] for t in conv.turns] == ["My shop runs", "Deploy key i"]
    assert conv.turns[0].assistant == "Got it, Django it is."           # no thinking, no tool calls
    assert "injected" not in conv.turns[1].user
    text = parts_of(conv)[0].text
    assert "sk-ant" not in text and "[api key removed]" in text
    for gone in ("FILE CONTENTS", "secret thoughts", "svc.sh", "skill", "/clear", "interrupted", "continued", "Copied"):
        assert gone not in text, gone


def test_scratch_sessions_and_empty_files_are_skipped(tmp_path):
    p = write_session(tmp_path, "t", "s2", [entry("user", "hi there friend", uid="x", cwd="C:/Users/me/AppData/Local/Temp/run1")])
    assert parse_claude_code(p) is None
    p = write_session(tmp_path, "t", "s3", [entry("user", "Run tests", uid="y", kind="sdk")])
    assert parse_claude_code(p) is None


def test_project_name_uses_git_root(tmp_path):
    repo = tmp_path / "3-shop-api"
    (repo / ".git").mkdir(parents=True)
    (repo / "apps" / "api").mkdir(parents=True)
    assert project_name(str(repo / "apps" / "api")) == "shop-api"
    assert project_name(str(tmp_path / "loose")) == "loose"


def test_project_name_of_a_path_from_another_system(tmp_path, monkeypatch):
    (tmp_path / ".git").mkdir()
    monkeypatch.chdir(tmp_path)                       # the folder the server runs in must not name the project
    assert project_name("work/shop") == "shop"
    assert project_name("work\\shop") == "shop"
    assert project_name("C:/work/shop") == "shop" and project_name("C:\\work\\shop") == "shop"


@pytest.mark.parametrize("raw,leak", [
    ("key sk-ant-api03-abcdefghijklmnopqrstuv", "abcdefghijklmnop"),
    ("token ghp_abcdefghijklmnopqrstuvwxyz0123", "ghp_abc"),
    ("AWS AKIAABCDEFGHIJKLMNOP here", "AKIAABCD"),
    ("DB_PASSWORD=hunter2hunter2", "hunter2"),
    ("postgres://admin:s3cretpass@db.local/x", "s3cretpass"),
    ("Authorization: Bearer abcdefghijklmnopqrstuvwxyz123456", "abcdefghijklmnopqrstuvwxyz"),
    ("-----BEGIN RSA PRIVATE KEY-----\nMIIEow\n-----END RSA PRIVATE KEY-----", "MIIEow"),
])
def test_redact(raw, leak):
    assert leak not in redact(raw)


def test_redact_keeps_ordinary_text():
    s = "The password reset page is at /reset and tokens expire after 24 hours."
    assert redact(s) == s


def web_export(convs):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("conversations.json", json.dumps(convs))
        z.writestr("users.json", "[]")
    return buf.getvalue()


WEB = [{"uuid": "w1", "name": "Trip to Porto", "created_at": "2026-10-01T08:00:00Z", "chat_messages": [
    {"uuid": "m1", "sender": "human", "created_at": "2026-10-01T08:00:00Z", "text": "",
     "content": [{"type": "text", "text": "I'm planning a trip to Porto in May with my sister Ana."}],
     "attachments": [{"file_name": "itinerary.pdf"}]},
    {"uuid": "m2", "sender": "assistant", "created_at": "2026-10-01T08:00:09Z", "text": "Porto in May is lovely.",
     "content": [{"type": "text", "text": "Porto in May is lovely."}]},
]}, {"uuid": "w2", "name": "", "chat_messages": []}]


def test_parse_claude_ai():
    convs = parse_claude_ai(WEB)
    assert len(convs) == 1
    c = convs[0]
    assert c.key == "web:w1" and c.title == "Trip to Porto" and c.app == "claude.ai"
    assert "[attached: itinerary.pdf]" in c.turns[0].user and c.turns[0].assistant == "Porto in May is lovely."


# ---------------- through the API (demo engine, so no model is called) ----------------
@pytest.fixture
def client(tmp_path, monkeypatch):
    root = tmp_path / "projects"
    write_session(root, "C--work-shop", "s1", SESSION, title="Shop setup")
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
        yield c


def wait_done(client, timeout=20):
    end = time.time() + timeout
    while time.time() < end:
        d = client.get("/api/import").json()
        if not d["running"]:
            return d
        time.sleep(0.05)
    raise AssertionError("import did not finish")


def test_import_end_to_end_incremental_and_forget(client):
    d = client.get("/api/import").json()
    g = d["sources"]["groups"]
    assert len(g) == 1 and g[0]["app"] == "claude-code" and g[0]["project"] == "shop"
    c = g[0]["conversations"][0]
    assert c["key"] == "cc:s1" and c["turns"] == 2 and c["new"] == 2 and c["parts"] == 1

    est = client.post("/api/import/estimate", json={"keys": None}).json()
    assert est["conversations"] == 1 and est["parts"] == 1

    client.post("/api/import/start", json={"keys": ["cc:s1"]})
    d = wait_done(client)
    job = d["job"]
    assert job["status"] == "done", job
    assert job["notes"]["created"] >= 2
    c = d["sources"]["groups"][0]["conversations"][0]
    assert c["new"] == 0 and c["notes"] == job["notes"]["created"]

    notes = client.get("/api/memory/notes").json()
    items = notes["notes"] if isinstance(notes, dict) else notes
    assert items, notes
    full = client.get(f"/api/memory/notes/{items[0]['id']}").json()
    assert full["origin"]["app"] == "claude-code" and full["origin"]["key"] == "cc:s1"
    assert full["created"].startswith("2026-11-0")                     # the date it was said
    body = json.dumps([client.get(f"/api/memory/notes/{n['id']}").json()["content"] for n in items])
    assert "sk-ant" not in body

    # nothing new: a second import does nothing
    again = client.post("/api/import/start", json={"keys": None}).json()
    assert again["status"] == "done" and again["parts"]["total"] == 0

    # the session goes on: only the new messages are read
    s = client.root / "C--work-shop" / "s1.jsonl"
    with s.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry("user", "My sister Ana moved to Berlin last month.", uid="u20",
                                 ts="2026-11-05T09:00:00Z")) + "\n")
    c = client.get("/api/import").json()["sources"]["groups"][0]["conversations"][0]
    assert c["turns"] == 3 and c["done"] == 2 and c["new"] == 1
    client.post("/api/import/start", json={"keys": ["cc:s1"]})
    d = wait_done(client)
    assert d["job"]["parts"]["total"] == 1
    assert d["sources"]["groups"][0]["conversations"][0]["new"] == 0

    # forget removes exactly the imported notes
    before = client.get("/api/status").json()["notes"]
    n_imported = d["sources"]["imported_notes"]
    assert n_imported > 0
    r = client.post("/api/import/forget", json={"keys": None}).json()
    assert r["notes"] == n_imported
    assert client.get("/api/status").json()["notes"] == before - n_imported
    assert client.get("/api/import").json()["sources"]["groups"][0]["conversations"][0]["new"] == 3


def test_upload_claude_ai_export(client):
    r = client.post("/api/import/upload?name=conversations-000.zip", content=web_export(WEB))
    assert r.status_code == 200, r.text
    assert r.json() == {"name": "conversations-000.zip", "conversations": 1}
    d = client.get("/api/import").json()
    web = [g for g in d["sources"]["groups"] if g["app"] == "claude.ai"]
    assert web and web[0]["conversations"][0]["key"] == "web:w1"
    assert d["sources"]["uploads"][0]["conversations"] == 1

    client.post("/api/import/start", json={"keys": ["web:w1"]})
    d = wait_done(client)
    assert d["job"]["status"] == "done" and d["job"]["notes"]["created"] >= 1

    # same name again is kept as a second file; the chat is not listed twice
    client.post("/api/import/upload?name=conversations-000.zip", content=web_export(WEB))
    d = client.get("/api/import").json()
    assert len(d["sources"]["uploads"]) == 2
    assert sum(len(g["conversations"]) for g in d["sources"]["groups"] if g["app"] == "claude.ai") == 1
    assert client.delete("/api/import/uploads/conversations-000-1.zip").status_code == 200
    assert client.delete("/api/import/uploads/nope.zip").status_code == 404


def zip_without_conversations():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("users.json", "[]")
    return buf.getvalue()


@pytest.mark.parametrize("payload,msg", [
    (b"", "empty"),
    (b"not a zip at all", "isn't a claude.ai export"),
    (b'{"not": "a list"}', "should hold a list"),
    (zip_without_conversations(), "no conversations.json"),
])
def test_upload_rejects_bad_files(client, payload, msg):
    r = client.post("/api/import/upload?name=x.zip", content=payload)
    assert r.status_code == 400 and msg in r.json()["detail"]
    assert client.get("/api/import").json()["sources"]["uploads"] == []


def test_reset_memory_lets_everything_import_again(client):
    client.post("/api/import/start", json={"keys": None})
    wait_done(client)
    assert client.post("/api/memory/reset").status_code == 200
    c = client.get("/api/import").json()["sources"]["groups"][0]["conversations"][0]
    assert c["new"] == 2 and c["notes"] == 0


def test_model_path_batches_links_and_drops_bad_ids(tmp_path):
    """With a real model: one extraction call and one link call per part; ids the model
    invents are dropped, a merge into a real candidate is applied."""
    import asyncio

    from brain import config
    from brain.embed import Embedder
    from brain.importer import Importer
    from brain.linking import BatchLinks, DraftDecision
    from brain.llm import Extraction, LinkChoice, NoteDraft, Usage
    from brain.memory import MemorySystem
    from brain.store import Store

    store = Store(tmp_path / "b.db")
    mem = MemorySystem(store, Embedder(load_model=False), tmp_path / "notes")
    old = NoteDraft(title="Shop runs on Django", content="The user's shop runs on Django and Postgres.", kind="semantic",
                    keywords=["django", "postgres", "shop"], tags=["shop"], context="Stack.", importance=0.6)
    vec = mem.embedder.embed_one(mem._embed_text(old))
    mem.apply_draft(old, vec, [], None, "chat", False)
    old_id = store.all_notes()[0].id

    calls = []

    class Fake:
        mode = "subscription"

        async def _structured(self, prompt, schema, model):
            calls.append(schema.__name__)
            if schema is Extraction:
                return Extraction(notes=[
                    NoteDraft(title="Shop uses Django", content="The user's shop runs on Django with Postgres.",
                              kind="semantic", keywords=["django", "postgres", "shop"], tags=["shop"], context="Stack.",
                              importance=0.6),
                    NoteDraft(title="Deploys on Fridays", content="The user prefers to deploy the shop on Fridays.",
                              kind="procedural", keywords=["deploy", "friday", "shop"], tags=["shop"], context="Habit.",
                              importance=0.5),
                    NoteDraft(title="Deploy checklist", content="Before deploying the shop the user runs the smoke tests.",
                              kind="procedural", keywords=["deploy", "smoke", "tests"], tags=["shop"], context="Habit.",
                              importance=0.5)]), Usage(100, 20)
            assert schema is BatchLinks and old_id in prompt
            return BatchLinks(decisions=[
                DraftDecision(draft=0, action="merge", target_id=old_id, merged_content="The user's shop runs on Django 5 and Postgres.",
                              links=[], evolve=[]),
                DraftDecision(draft=1, action="add", target_id="", merged_content="",
                              links=[LinkChoice(id=old_id, why="same shop"), LinkChoice(id="n-20990101-ffffff", why="made up"),
                                     LinkChoice(id="new-0", why="merged away, so no link"),
                                     LinkChoice(id="new-2", why="both about deploys")],
                              evolve=[]),
                DraftDecision(draft=2, action="merge", target_id="n-20990101-ffffff", merged_content="x", links=[], evolve=[]),
                DraftDecision(draft=7, action="skip", target_id="", merged_content="", links=[], evolve=[]),
            ]), Usage(200, 30)

    config.ensure_dirs()
    imp = Importer(mem, store, lambda: Fake())
    imp.dir = tmp_path / "imports"
    imp.state_path = imp.dir / "state.json"
    conv = parse_claude_ai(WEB)[0]
    imp.scan = lambda: [conv]

    async def go():
        imp.start(None)
        await imp.task

    asyncio.run(go())
    job = imp.job
    assert job["status"] == "done", job
    assert calls == ["Extraction", "BatchLinks"]
    assert job["notes"]["merged"] == 1 and job["notes"]["created"] == 2
    assert job["tokens"] == {"input": 300, "output": 50}
    merged = store.get_note(old_id)
    assert "Django 5" in merged.content
    by_title = {n.title: n for n in store.all_notes()}
    fri, chk = by_title["Deploys on Fridays"], by_title["Deploy checklist"]
    assert fri.link_ids() == [old_id, chk.id] and fri.origin["key"] == "web:w1"
    assert chk.link_ids() == [fri.id]                    # a merge into an invented id became a plain add
    assert job["notes"]["links"] == 2
    assert imp.state["conversations"]["web:w1"]["turns"] == 1


def test_graph_nodes_carry_their_source(client):
    client.post("/api/import/upload?name=c.zip", content=web_export(WEB))
    client.post("/api/import/start", json={"keys": None})
    wait_done(client)
    cid = client.post("/api/chats", json={}).json()["id"]
    client.post(f"/api/chats/{cid}/send", json={"text": "My favourite tea is sencha."})
    sources = {n["source"] for n in client.get("/api/memory/graph").json()["nodes"]}
    assert sources == {"shop", "claude.ai", "Chats here"}, sources


MEMORIES = {"account_uuid": "a1", "memory_files": [
    {"path": "/profile.md", "content": "Alex is a developer in Lisbon. Prefers short answers.", "updated_at": "2026-10-22T10:00:00Z"},
    {"path": "/empty.md", "content": "  ", "updated_at": "2026-10-22T10:00:00Z"}]}
DESIGN = {"uuid": "d1", "title": "Chat", "project": {"uuid": "p1", "name": "Passport Data Review Design"},
          "created_at": "2026-11-01T09:00:00Z", "messages": [
    {"uuid": "1", "role": "user", "created_at": "2026-11-01T09:00:00Z",
     "content": {"role": "user", "content": "Make the passport review screen calmer, more whitespace.", "contentBlocks": []}},
    {"uuid": "2", "role": "assistant", "created_at": "2026-11-01T09:01:00Z",
     "content": {"role": "assistant", "content": "", "contentBlocks": [{"type": "tool_call", "name": "edit"},
                                                                       {"type": "text", "text": "Done: more spacing."}]}}]}


def test_export_zip_with_memories_and_design_chats(tmp_path):
    from brain.importer import read_export
    p = tmp_path / "all.zip"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("memories/a1.json", json.dumps(MEMORIES))
        z.writestr("design_chats/d1.json", json.dumps(DESIGN))
        z.writestr("billing.json", '{"card": "secret"}')           # never read
    convs = {c.key: c for c in read_export(p)}
    assert set(convs) == {"mem:/profile.md", "design:d1"}
    m = convs["mem:/profile.md"]
    assert m.project == "claude.ai memory" and m.turns[0].label == "Memory file"
    assert "Memory file: Alex is a developer" in parts_of(m)[0].text and "User:" not in parts_of(m)[0].text
    d = convs["design:d1"]
    assert d.title == "Passport Data Review Design" and d.project == "Claude Design · Passport Data Review Design"
    assert d.turns[0].assistant == "Done: more spacing."


def test_memories_import_through_the_api(client):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("memories/a1.json", json.dumps(MEMORIES))
    r = client.post("/api/import/upload?name=memories-000.zip", content=buf.getvalue())
    assert r.json() == {"name": "memories-000.zip", "conversations": 1}
    client.post("/api/import/start", json={"keys": ["mem:/profile.md"]})
    d = wait_done(client)
    assert d["job"]["status"] == "done" and d["job"]["notes"]["created"] >= 1
    assert "claude.ai memory" in {n["source"] for n in client.get("/api/memory/graph").json()["nodes"]}
