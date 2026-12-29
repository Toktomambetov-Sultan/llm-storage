"""One model call links all the notes of a message, small talk costs none, and links know how they were made."""
import asyncio

import pytest

from brain import notes as N
from brain.embed import Embedder
from brain.linking import BatchLinks, DraftDecision
from brain.llm import LinkChoice, LinkDecision, NoteDraft, Usage
from brain.memory import SMALL_TALK, MemorySystem
from brain.store import Store


@pytest.fixture
def mem(tmp_path):
    return MemorySystem(Store(tmp_path / "b.db"), Embedder(load_model=False), tmp_path / "notes")


def draft(t):
    return NoteDraft(title=t[:20], content=t, kind="semantic", keywords=[], tags=[], context="", importance=.5)


class Model:
    mode = "live"

    def __init__(self, drafts, decisions=()):
        self.drafts, self.decisions, self.calls = drafts, list(decisions), []

    async def extract_notes(self, user, assistant, known, model):
        self.calls.append("write")
        return self.drafts, Usage(100, 10)

    async def decide_links(self, d, c, model):
        self.calls.append("link one")
        return LinkDecision(action="add", target_id="", merged_content="", links=[], evolve=[]), Usage(50, 5)

    async def _structured(self, prompt, schema, model):
        assert schema is BatchLinks
        self.calls.append("link all")
        return BatchLinks(decisions=self.decisions), Usage(60, 6)


def memorize(mem, m, text="Four facts about Sam."):
    return asyncio.run(mem.memorize(m, text, "ok", "c", "x", 5, True, []))


def test_four_facts_take_two_calls_and_link_to_each_other(mem):
    m = Model([draft(f"Sam fact number {i} about the garden") for i in range(4)],
              [DraftDecision(draft=1, action="add", target_id="", merged_content="", evolve=[], links=[LinkChoice(id="new-0", why="same garden")])])
    events, usage = memorize(mem, m)
    assert m.calls == ["write", "link all"] and usage.input_tokens == 160
    made = [e for e in events if e["type"] == "created"]
    assert len(made) == 4 and made[0]["links"][0]["id"] == made[1]["id"] and made[1]["links"][0]["why"] == "same garden"
    assert mem.store.get_note(made[0]["id"]).link_ids() == [made[1]["id"]]


def test_one_fact_keeps_the_simple_question(mem):
    mem.save(N.Note(id=N.new_id(), content="Sam has a garden"))
    m = Model([draft("Sam planted a tree")])
    memorize(mem, m)
    assert m.calls == ["write", "link one"]


@pytest.mark.parametrize("text", ["thanks", "Thank you so much!", "ok", "OK, great 👍", "спасибо!", "Хорошо, понятно", "hi"])
def test_small_talk_calls_no_model(mem, text):
    m = Model([draft("x")])
    assert memorize(mem, m, text) == ([], Usage()) and m.calls == []


@pytest.mark.parametrize("text", ["ok, but use Postgres", "yes, do it", "thanks, I moved to Porto", "", "да, давай так", "no"])
def test_anything_more_is_read(text):
    assert not SMALL_TALK.match(text)


# ---- how links were made ----
def test_old_links_get_their_origin_from_the_reason_and_it_is_kept(tmp_path):
    n = N.Note.from_dict({"id": N.new_id(), "content": "x", "links": [
        {"id": "n-20260101-aaaaaa", "why": "found close during sleep"}, {"id": "n-20260101-bbbbbb", "why": "replaces an older fact"},
        {"id": "n-20260101-cccccc", "why": "same project"}]})
    assert [l.by for l in n.links] == ["similar", "exact", "model"]
    N.write_note(tmp_path, n)
    assert [l.by for l in N.read_note(tmp_path, n.id).links] == ["similar", "exact", "model"]


def test_a_reason_takes_the_place_of_mere_closeness():
    n = N.Note(id=N.new_id(), content="x")
    assert n.add_link("n-20260101-aaaaaa", "found close during sleep")
    assert n.add_link("n-20260101-aaaaaa", "same project") and [(l.why, l.by) for l in n.links] == [("same project", "model")]
    assert not n.add_link("n-20260101-aaaaaa", "found close during sleep") and len(n.links) == 1


def test_a_database_from_before_gets_the_column(tmp_path):
    import sqlite3
    db = sqlite3.connect(tmp_path / "old.db")
    db.executescript("CREATE TABLE links(src TEXT, dst TEXT, why TEXT, weight REAL, PRIMARY KEY(src, dst));"
                     "INSERT INTO links VALUES('a','b','found close during sleep',1),('a','c','same cat',1);")
    db.close()
    s = Store(tmp_path / "old.db")
    assert {r["dst"]: r["made_by"] for r in s.all_links()} == {"b": "similar", "c": "model"}


def test_recall_follows_a_reasoned_link_more_than_a_similar_one(mem):
    seed, a, b = (N.Note(id=N.new_id(), content=c, title=c) for c in ("quokka zoo visit", "blue lamp", "red chair"))
    seed.add_link(a.id, "same day"); seed.add_link(b.id, "found close during sleep")
    for n in (seed, a, b):
        mem.save(n)
    r = {x.note.id: x.score for x in mem.recall("quokka zoo", 5, 1, 30, reinforce=False)}
    assert r[a.id] > r.get(b.id, 0)


# ---- notes that replies use ----
def test_a_note_grows_stronger_only_after_a_second_session_used_it(tmp_path, monkeypatch):
    from brain import bridge, config
    from brain.importer import Conversation, Turn
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    u = bridge.HookUsage()
    note = {"id": "n1", "title": "Helm chart deploys", "content": "", "keywords": ["helm", "chart"]}

    def session(name, reply):
        u.record(name, [note, {**note, "id": "n2", "title": "Postgres backup", "keywords": ["postgres"]}])
        return u.judge(name, Conversation(name, "claude-code", "shop", "", [Turn("2099-01-01T00:00:00Z", "q", reply)]))["proven"]

    assert session("s1", "I used the helm chart, it deploys fine") == []
    assert session("s2", "nothing about it") == []
    assert session("s3", "the helm chart deploys") == ["n1"]
    assert u.data["notes"] == {"n1": [3, 2], "n2": [3, 0]}


def test_strengthen_keeps_a_note_from_fading(mem):
    from brain.memory import effective_strength
    n = N.Note(id=N.new_id(), content="x", last_accessed="2026-01-01T00:00:00+00:00")
    mem.save(n)
    before = effective_strength(mem.store.get_note(n.id), 30)
    mem.strengthen([n.id, "n-20260101-gone00"])
    assert effective_strength(mem.store.get_note(n.id), 30) > before and mem.store.get_note(n.id).access_count == 1
