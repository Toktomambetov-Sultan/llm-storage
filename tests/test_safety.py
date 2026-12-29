"""Requests from other websites, secrets in notes, and the text a merge replaces."""
import pytest

from brain import notes as N
from brain.embed import Embedder
from brain.llm import LinkDecision, NoteDraft
from brain.memory import MemorySystem
from brain.redact import redact
from brain.store import Store
from tests.test_api import client  # noqa: F401

TOKEN = "ghp_" + "a1B2" * 9


@pytest.fixture
def mem(tmp_path):
    return MemorySystem(Store(tmp_path / "b.db"), Embedder(load_model=False), tmp_path / "notes")


def files(mem):
    return "\n".join(p.read_text(encoding="utf-8") for p in mem.notes_dir.glob("*.md"))


# ---- who may talk to the server ----
@pytest.mark.parametrize("headers", [
    {"Origin": "https://evil.example"}, {"Origin": "null"}, {"Origin": "http://localhost:3000"},
    {"Host": "evil.example"}, {"Host": "evil.example:4800"}, {"Sec-Fetch-Site": "cross-site"}, {"Sec-Fetch-Site": "same-site"},
])
def test_other_websites_are_refused(client, headers):  # noqa: F811
    client.post("/api/memory/notes", json={"content": "Sam lives in Lisbon."})
    assert client.post("/api/memory/reset", headers=headers).status_code == 403
    assert client.get("/api/memory/notes", headers=headers).status_code == 403
    assert client.get("/api/status").json() and client.get("/api/memory/notes").json()["notes"]


@pytest.mark.parametrize("headers", [
    {}, {"Host": "127.0.0.1:4800"}, {"Host": "localhost:4800", "Origin": "http://localhost:4800", "Sec-Fetch-Site": "same-origin"},
    {"Host": "[::1]:4800"}, {"Sec-Fetch-Site": "none"},
])
def test_the_app_and_local_tools_are_served(client, headers):  # noqa: F811
    assert client.get("/api/status", headers=headers).status_code == 200


def test_a_link_from_another_site_may_open_the_page(client):  # noqa: F811
    h = {"Sec-Fetch-Site": "cross-site", "Sec-Fetch-Mode": "navigate"}
    assert client.get("/", headers=h).status_code == 200


# ---- secrets ----
def test_no_field_of_a_saved_note_keeps_a_secret(mem):
    n = N.Note(id=N.new_id(), content=f"Deploy with {TOKEN}.", title=f"Token {TOKEN}", context=TOKEN, keywords=[TOKEN, "deploy"],
               tags=[TOKEN], links=[N.Link("n-20260101-abcdef", f"same {TOKEN}")],
               history=[{"at": "x", "what": f"merged: {TOKEN}", "before": TOKEN}], origin={"conversation": f"about {TOKEN}"})
    mem.save(n)
    assert TOKEN not in files(mem) and TOKEN not in str(mem.store.get_note(n.id).to_dict())
    assert "deploy" in mem.store.get_note(n.id).keywords


def test_chat_and_remember_never_store_a_secret(client):  # noqa: F811
    from brain.server import S
    r = client.post("/api/memory/notes", json={"content": f"The staging deploy token is {TOKEN} for the server."})
    assert r.status_code == 200 and TOKEN not in r.text
    cid = client.post("/api/chats", json={}).json()["id"]
    client.post(f"/api/chats/{cid}/send", json={"text": f"My name is Sam and my deploy key is {TOKEN}."})
    assert S.store.note_count() and TOKEN not in files(S.memory)


def test_redact_leaves_token_counts_and_its_own_marks_alone():
    for t in ("max_tokens: 128000", "cache_read_tokens=20000", "token: [token removed]"):
        assert redact(t) == t
    assert "hunter22" not in redact("password: hunter22") and "987654321" not in redact("password=987654321")


# ---- the text a change replaces ----
def test_a_merge_keeps_the_text_it_replaced(mem):
    old = N.Note(id=N.new_id(), content="The API runs on port 4711 and logs to /var/log/api.", title="API port")
    mem.save(old)
    d = NoteDraft(title="API port", content="The API runs on port 4711.", kind="semantic", keywords=[], tags=[], context="", importance=.5)
    dec = LinkDecision(action="merge", target_id=old.id, merged_content="The API runs on port 4711.", links=[], evolve=[])
    mem.apply_draft(d, mem.embedder.embed_one(d.content), [(old, .9)], dec, "c", False)
    n = N.read_note(mem.notes_dir, old.id)
    assert n.content == "The API runs on port 4711." and "/var/log/api" in n.history[-1]["before"]


def test_an_edit_and_an_absorbed_duplicate_keep_the_old_text(client):  # noqa: F811
    from brain.server import S
    a = N.Note(id=N.new_id(), content="Rex is a brown dog who lives in Porto", title="Rex")
    b = N.Note(id=N.new_id(), content="Rex is a brown dog who lives in Porto.", title="Rex")
    S.memory.save(a); S.memory.save(b)
    client.post("/api/memory/consolidate", json={})
    left = S.store.all_notes()
    assert len(left) == 1 and "Porto" in left[0].history[-1]["before"]
    client.patch(f"/api/memory/notes/{left[0].id}", json={"content": "Rex moved to Faro"})
    assert "Porto" in S.store.get_note(left[0].id).history[-1]["before"]
