import asyncio

import pytest

from brain import notes as N
from brain.embed import Embedder
from brain.llm import DemoLLM
from brain.memory import MemorySystem, effective_strength
from brain.store import Store


@pytest.fixture
def mem(tmp_path):
    store = Store(tmp_path / "b.db")
    return MemorySystem(store, Embedder(load_model=False), tmp_path / "notes")


def run(c):
    return asyncio.run(c)


def remember(mem, text):
    return run(mem.memorize(DemoLLM(0), text, "", "c1", "demo", 5, True, []))[0]


def test_note_roundtrip_keeps_every_field(tmp_path):
    n = N.Note(id=N.new_id(), content="Line one.\n\n## not a links header\nmore: yes", title="T: colon",
               keywords=["a", "b"], tags=["x"], context="ctx", importance=0.9)
    n.add_link("n-20260101-abcdef", "why: because")
    N.write_note(tmp_path, n)
    back = N.read_note(tmp_path, n.id)
    assert back.content == n.content
    assert back.title == n.title
    assert back.link_ids() == ["n-20260101-abcdef"]
    assert back.links[0].why == "why: because"
    assert back.importance == 0.9


def test_bad_note_ids_are_rejected(tmp_path):
    with pytest.raises(ValueError):
        N.note_path(tmp_path, "../../etc/passwd")


def test_memorize_writes_notes_and_links_related_ones(mem):
    ev1 = remember(mem, "My dog Rex loves playing fetch in the park.")
    ev2 = remember(mem, "My dog Rex is afraid of thunderstorms.")
    created = [e for e in ev1 + ev2 if e["type"] == "created"]
    assert len(created) == 2
    second = mem.store.get_note(created[1]["id"])
    assert created[0]["id"] in second.link_ids()
    first = mem.store.get_note(created[0]["id"])
    assert created[1]["id"] in first.link_ids(), "links are written both ways"
    assert (mem.notes_dir / f"{created[0]['id']}.md").exists()


def test_questions_and_greetings_are_not_stored(mem):
    assert remember(mem, "Hello!") == []
    assert remember(mem, "What is my dog's name?") == []


def test_duplicate_merges_instead_of_adding(mem):
    remember(mem, "I work as a data engineer at Acme.")
    ev = remember(mem, "I work as a data engineer at Acme.")
    assert [e["type"] for e in ev] == ["merged"]
    assert mem.store.note_count() == 1


def test_changed_fact_supersedes_old_one(mem):
    remember(mem, "My favourite colour is blue.")
    ev = remember(mem, "My favourite colour is green.")
    types = [e["type"] for e in ev]
    assert "superseded" in types
    old = [n for n in mem.store.all_notes() if "blue" in n.content][0]
    assert old.superseded_by


def test_recall_finds_by_keyword_and_spreads_over_links(mem):
    remember(mem, "My sister Anna lives in Berlin.")
    remember(mem, "Anna works as a nurse at Charite hospital.")
    remember(mem, "I am learning to play the guitar.")
    res = mem.recall("Where does Anna live?", k=5, hops=2, half_life_days=30)
    assert res, "something is recalled"
    assert "Berlin" in res[0].note.content
    contents = " ".join(r.note.content for r in res)
    assert "guitar" not in contents


def test_recall_reinforces_and_strength_decays(mem):
    remember(mem, "My passport number ends with 4471.")
    n = mem.store.all_notes()[0]
    before = n.strength
    mem.recall("passport number", 3, 1, 30)
    after = mem.store.get_note(n.id)
    assert after.strength > before and after.access_count == 1
    old = N.Note(id=N.new_id(), content="x", last_accessed="2020-01-01T00:00:00+00:00", importance=0.5)
    assert effective_strength(old, 30) < 0.01


def test_recall_on_empty_memory_and_empty_query(mem):
    assert mem.recall("anything", 5, 2, 30) == []
    remember(mem, "I like green tea in the morning.")
    assert mem.recall("   ", 5, 2, 30) == []
    assert mem.recall("tea", 0, 2, 30) == []


def test_delete_removes_links_pointing_at_the_note(mem):
    remember(mem, "My cat Luna is twelve years old.")
    remember(mem, "My cat Luna sleeps on the sofa.")
    a, b = mem.store.all_notes()
    mem.delete(a.id)
    b2 = mem.store.get_note(b.id)
    assert a.id not in b2.link_ids()
    assert not (mem.notes_dir / f"{a.id}.md").exists()


def test_reindex_rebuilds_from_files_and_survives_a_broken_file(mem):
    remember(mem, "I am allergic to peanuts.")
    remember(mem, "My brother Tom plays football on weekends.")
    (mem.notes_dir / "n-20260101-ffffff.md").write_text("garbage without frontmatter", encoding="utf-8")
    r = mem.reindex()
    assert r["notes"] == 2
    assert r["errors"] and r["errors"][0][0] == "n-20260101-ffffff.md"


def test_sync_picks_up_notes_added_and_removed_outside_the_app(mem):
    remember(mem, "I prefer dark roast coffee.")
    n = N.Note(id=N.new_id(), content="Hand written note about chess openings.", title="Chess")
    N.write_note(mem.notes_dir, n)
    first = mem.store.all_notes()[0]
    (mem.notes_dir / f"{first.id}.md").unlink()
    r = mem.sync()
    assert r == {"added": 1, "changed": 0, "removed": 1}
    assert mem.store.get_note(n.id)


def test_consolidate_merges_duplicates(mem):
    for text in ("My son plays the violin.", "My son plays the violin!"):
        n = N.Note(id=N.new_id(), content=text, title=text, keywords=["son", "violin"])
        mem.save(n)
    out = mem.consolidate(30)
    assert len(out["merged"]) == 1
    assert mem.store.note_count() == 1


def test_unicode_and_long_text(mem):
    ev = remember(mem, "Я живу в Москве и работаю программистом. " + "Очень длинный текст. " * 50)
    assert any(e["type"] == "created" for e in ev)
    res = mem.recall("Москве", 3, 1, 30)
    assert res


def test_write_note_retries_a_briefly_locked_file(tmp_path, monkeypatch):
    """Windows: antivirus or an editor can hold a fresh file for a moment; the write must ride it out."""
    import os
    n = N.Note(id=N.new_id(), content="hello")
    N.write_note(tmp_path, n)
    real, fails = os.replace, {"left": 2}

    def flaky(src, dst):
        if fails["left"]:
            fails["left"] -= 1
            raise PermissionError(5, "Access is denied")
        return real(src, dst)

    monkeypatch.setattr(N.os, "replace", flaky)
    n.content = "hello again"
    N.write_note(tmp_path, n)
    assert N.read_note(tmp_path, n.id).content == "hello again"
    assert not list(tmp_path.glob("*.tmp"))                    # no temp files left behind


def test_many_threads_saving_the_same_note(mem):
    """Sleep, the importer and chats can save one note at once."""
    import threading
    remember(mem, "My cat Tom is grey.")
    nid = mem.store.all_notes()[0].id
    errors = []

    def work(i):
        try:
            for _ in range(15):
                n = mem.store.get_note(nid)
                n.access_count += 1
                mem.save(n)
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    ts = [threading.Thread(target=work, args=(i,)) for i in range(6)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert not errors, errors
    assert N.read_note(mem.notes_dir, nid).id == nid
    assert not list(mem.notes_dir.glob("*.tmp"))


def test_sleep_merges_duplicates_without_leaving_dangling_links(mem):
    for text in ["The user's sister Maria lives in Madrid.", "The user's brother Tom runs marathons.",
                 "The user likes hiking in the Alps."]:
        remember(mem, text)
    # three copies of one note, each linked to the others and to a fourth note, as an import can leave them
    base = mem.store.all_notes()[0]
    copies = []
    for _ in range(3):
        c = N.Note(id=N.new_id(), content=base.content, title=base.title, keywords=base.keywords, tags=base.tags)
        copies.append(c)
    others = [n for n in mem.store.all_notes() if n.id != base.id]
    for c in copies:
        for o in copies + others[:1]:
            c.add_link(o.id, "test")
        mem.save(c)
    out = mem.consolidate(30)
    assert len(out["merged"]) >= 3
    ids = {n.id for n in mem.store.all_notes()}
    for n in mem.store.all_notes():
        assert all(l.id in ids for l in n.links), (n.id, n.link_ids())
        file_links = N.read_note(mem.notes_dir, n.id).link_ids()
        assert all(l in ids for l in file_links)
    assert {p.stem for p in mem.notes_dir.glob("n-*.md")} == ids


class FakeModel:
    """Stands in for MiniLM: 384-dim vectors."""
    def embed(self, texts):
        import numpy as np
        for t in texts:
            v = np.zeros(384, dtype=np.float32)
            for w in t.lower().split():
                v[hash(w) % 384] += 1
            yield v + 0.001


def test_on_ready_runs_even_when_the_model_was_already_ready():
    import threading
    e = Embedder(load_model=False)
    e._model = FakeModel()
    done = threading.Event()
    e.on_ready(done.set)
    assert done.wait(2)


def test_vectors_from_the_stand_in_are_redone_once_the_model_is_ready(mem):
    import numpy as np
    for t in ["My cat Tom is grey.", "My sister Maria lives in Madrid.", "I like hiking in the Alps."]:
        remember(mem, t)                                   # embedded by the hash stand-in
    ids = [n.id for n in mem.store.all_notes()]
    # the old race: a stand-in vector stored under the model's name
    mem.store.x("UPDATE vectors SET model=? WHERE id=?", (mem.embedder.label, ids[0]))
    mem.embedder._model = FakeModel()
    assert mem.vector_search(mem.embedder.embed_one("cat"), 5) == []   # nothing usable yet, and no crash
    assert mem.reembed_missing() == len(ids)
    got, mat = mem.store.vectors(mem.embedder.label, 384)
    assert sorted(got) == sorted(ids) and mat.shape == (len(ids), 384)
    # a vector made before the model was ready is not stored under the model's name
    n = mem.store.get_note(ids[1])
    mem.save(n, np.ones(256, dtype=np.float32) / 16)
    assert mem.store.q("SELECT model, dim FROM vectors WHERE id=?", (ids[1],))[0]["dim"] == 384
