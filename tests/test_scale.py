"""What keeps a large memory fast and safe: ids, the vector index, keyword search, start, sleep, pages, folders."""
import sqlite3

import numpy as np
import pytest

from brain import notes as N
from brain import store as store_mod
from brain.embed import Embedder
from brain.memory import MemorySystem, effective_strength
from brain.notes import Link, Note
from brain.store import Store, rare_words
from brain.vectors import VectorIndex
from tests.test_api import client  # noqa: F401


@pytest.fixture
def mem(tmp_path):
    return MemorySystem(Store(tmp_path / "b.db"), Embedder(load_model=False), tmp_path / "notes")


def add(mem, text, **kw):
    n = Note(id=mem.fresh_id(), content=text, title=kw.pop("title", text[:40]), **kw)
    mem.save(n)
    return n


def unit(n, dim=64, seed=0):
    v = np.random.default_rng(seed).standard_normal((n, dim)).astype(np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


# ---- ids ----
def test_an_id_that_is_taken_is_never_given_again(mem, monkeypatch):
    a = add(mem, "first")
    on_disk = "n-20260101-aaaaaaaa"
    N.write_note(mem.notes_dir, Note(id=on_disk, content="not indexed yet"))
    ids = iter([a.id, on_disk, "n-20260101-bbbbbbbb"])
    monkeypatch.setattr(N, "new_id", lambda: next(ids))
    assert mem.fresh_id() == "n-20260101-bbbbbbbb"


def test_old_and_new_ids_are_both_valid_and_nothing_else_is():
    assert N.ID_RE.match("n-20260101-abcdef") and N.ID_RE.match(N.new_id()) and len(N.new_id()) == 19
    for bad in ("n-20260101-abcde", "n-20260101-../../x", "n-20260101-abcdefg1", "n-20260101-" + "a" * 17):
        assert not N.ID_RE.match(bad)


# ---- the vector index ----
@pytest.mark.parametrize("exact_max", [10_000, 100])                # exact, and compact
def test_vectors_stay_right_through_adding_replacing_and_removing(exact_max):
    ix, v = VectorIndex(64, 16, exact_max), unit(600)
    truth = {}
    for i in range(400):
        ix.put(i, v[i], group=i % 3)
        truth[i] = v[i]
    for i in range(0, 400, 7):
        ix.remove(i)
        truth.pop(i)
    ix.remove("never there")
    for i in range(1, 400, 9):
        if i in truth:
            ix.put(i, v[400 + i % 200], group=i % 3)
            truth[i] = v[400 + i % 200]
    assert ix.compact == (exact_max == 100) and len(ix) == len(truth)
    keys = list(truth)
    m = np.stack([truth[k] for k in keys])
    for q in unit(20, seed=5):
        sims = m @ q
        best = [keys[i] for i in np.argsort(-sims)[:10]]
        got = ix.search(q, 10)
        assert [k for k, _ in got][:3] == best[:3] and len({k for k, _ in got} & set(best)) >= 9
        assert got[0][1] == pytest.approx(sims.max(), abs=0.01)
        only = ix.search(q, 10, groups=[1])
        assert only and all(k % 3 == 1 for k, _ in only)
    assert ix.search(unit(1, 32)[0], 5) == [] and ix.search(unit(1)[0], 5, groups=[99]) == []


def test_near_finds_the_same_pairs_as_comparing_all():
    v = unit(300, 16, seed=3)
    for exact_max in (10_000, 100):
        ix = VectorIndex(16, 16, exact_max)
        ix.put_many(list(range(300)), v)
        sims = v @ v.T
        # leave out pairs right at the limit, where the byte form may round to the other side
        want = {(i, j) for i in range(300) for j in range(300) if i != j and sims[i, j] >= 0.51}
        sure = {(i, j) for i in range(300) for j in range(300) if i != j and sims[i, j] >= 0.49}
        got = {(a, b) for a, found in ix.near(list(range(300)), 0.5, cap=300, step=70) for b, _ in found}
        assert want <= got <= sure
        assert all(len(f) <= 2 and f == sorted(f, key=lambda x: -x[1]) for _, f in ix.near([1, 2, 3], 0.1, cap=2))


def test_the_index_in_memory_follows_every_write_and_a_failed_one_changes_nothing(mem):
    a, b = add(mem, "a grey cat named Tom"), add(mem, "a red bicycle")
    ask = lambda t: [i for i, _ in mem.vector_search(mem.embedder.embed_one(t), 5)]  # noqa: E731
    assert ask("grey cat")[0] == a.id
    ix = mem.store.index(mem.embedder.name, mem.embedder.dim)
    b.content = b.title = "a grey cat named Tom, asleep"
    mem.save(b)
    assert set(ask("cat asleep")) == {a.id, b.id} and ask("cat asleep")[0] == b.id
    mem.delete(b.id)
    c = add(mem, "a blue lamp")
    assert ask("blue lamp")[0] == c.id and b.id not in ask("cat asleep")
    assert mem.store.index(mem.embedder.name, mem.embedder.dim) is ix, "read again although it was kept up to date"
    with pytest.raises(RuntimeError):
        with mem.store.batch():
            mem.store.set_vector(c.id, mem.embedder.embed_one("a grey cat"), mem.embedder.name)
            raise RuntimeError
    assert ask("blue lamp")[0] == c.id and mem.vector_search(mem.embedder.embed_one("a blue lamp"), 1)[0][1] > 0.9


# ---- keyword search ----
def test_a_saved_deleted_or_changed_note_leaves_no_old_words(mem):
    a = add(mem, "zebra crossing")
    a.content = a.title = "giraffe house"
    mem.save(a)
    assert mem.store.fts("zebra") == [] and [i for i, _ in mem.store.fts("giraffe")] == [a.id]
    mem.strengthen([a.id])
    assert mem.store.q("SELECT count(*) n FROM notes_fts")[0]["n"] == 1
    mem.delete(a.id)
    assert mem.store.fts("giraffe") == [] and mem.store.q("SELECT count(*) n FROM fts_rows")[0]["n"] == 0


def test_common_words_are_left_out_only_when_there_are_too_many_entries(mem):
    for i in range(30):
        add(mem, f"deploying the server number{i} on tuesday" + (" with kubernetes" if i < 2 else ""))
    db, words = mem.store.db, ["deployed", "server", "tuesday", "kubernetes", "nowhere"]
    assert rare_words(db, "notes_fts", words) == words                                    # small: all of them
    got = rare_words(db, "notes_fts", words, budget=25, keep=1)
    assert got == ["kubernetes"], "the rarest first, stemmed like the index, unknown words dropped"
    assert len(rare_words(db, "notes_fts", words, budget=25, keep=3)) == 3                # but never fewer than keep


# ---- start ----
def test_a_start_reads_only_files_that_changed_and_embeds_nothing_twice(mem, monkeypatch):
    a, b, c = add(mem, "alpha note"), add(mem, "beta note"), add(mem, "gamma note")
    embedded, read = [], []
    o, r = mem.embedder.embed, N.read_note
    monkeypatch.setattr(mem.embedder, "embed", lambda t: (embedded.extend(t), o(t))[1])
    monkeypatch.setattr(N, "read_note", lambda d, i: (read.append(i), r(d, i))[1])
    assert mem.sync() == {"added": 0, "changed": 0, "removed": 0} and not embedded and not read
    p = N.note_path(mem.notes_dir, b.id)
    p.write_text(p.read_text(encoding="utf-8").replace("beta note", "beta note, edited by hand"), encoding="utf-8")
    assert mem.sync() == {"added": 0, "changed": 1, "removed": 0}
    assert read == [b.id] and len(embedded) == 2 and all(t.startswith("beta note, edited by hand") for t in embedded)   # the note and its sentence
    assert "edited by hand" in mem.store.get_note(b.id).content and mem.store.fts("edited")
    embedded.clear()
    assert mem.reindex()["notes"] == 3 and not embedded, "a rebuild keeps the vectors of notes that are the same"
    assert {i for i, _ in mem.vector_search(mem.embedder.embed_one("gamma"), 5)} == {a.id, b.id, c.id}


@pytest.mark.parametrize("status", ["loading", "fallback"])
def test_a_start_never_replaces_good_vectors_with_the_stand_ins(mem, status):
    a = add(mem, "alpha note")
    mem.store.set_vector(a.id, unit(1, 384)[0], mem.embedder.label)       # made by the real model before
    mem.embedder.status = status
    mem.sync()
    assert mem.store.q("SELECT model, dim FROM vectors")[0]["dim"] == 384


def test_an_index_of_the_version_before_is_brought_up_to_date(tmp_path):
    n = Note(id="n-20260101-abcdef", content="walrus on the ice", title="Walrus", origin={"app": "claude-code", "project": "zoo"})
    s = Store(tmp_path / "old.db")
    s.upsert_note(n, unit(1, 256)[0], "hash-256")
    s.db.close()
    db = sqlite3.connect(tmp_path / "old.db")
    for t in ("fts_rows", "files", "compared"):
        db.execute(f"DROP TABLE {t}")
    db.execute("DROP INDEX notes_source")
    db.execute("ALTER TABLE notes DROP COLUMN source")
    db.commit()
    db.close()
    s = Store(tmp_path / "old.db")
    assert s.q("SELECT source FROM notes")[0]["source"] == "zoo"
    n.content = "seal on the ice"
    n.title = "Seal"
    s.upsert_note(n, None, "")
    assert s.fts("walrus") == [] and len(s.fts("seal")) == 1 and s.q("SELECT count(*) n FROM vectors")[0]["n"] == 1


# ---- sleep ----
def test_a_second_sleep_compares_only_what_is_new(mem):
    for i in range(6):
        add(mem, f"topic{i} subject{i} matter{i}")
    assert mem.consolidate(30)["counts"]["compared"] == 6
    assert mem.consolidate(30)["counts"]["compared"] == 0
    a = add(mem, "topic3 subject3 matter3")                              # the same as an old note
    r = mem.consolidate(30)
    assert r["counts"]["merged"] == 1 and mem.store.note_count() == 6
    assert r["merged"][0]["dropped"] == a.id or not mem.store.get_note(r["merged"][0]["dropped"])


def test_a_note_changed_while_sleep_runs_is_compared_next_time(mem, monkeypatch):
    a, b = add(mem, "one thing here"), add(mem, "other stuff there")
    real = VectorIndex.near

    def near(self, *args):
        yield from real(self, *args)
        a.content = a.title = "other stuff there"
        mem.save(a)
    monkeypatch.setattr(VectorIndex, "near", near)
    assert mem.consolidate(30)["counts"]["merged"] == 0
    monkeypatch.setattr(VectorIndex, "near", real)
    assert mem.consolidate(30)["counts"]["merged"] == 1 and b.id


def test_a_well_linked_note_gets_no_more_links_for_being_close(mem, monkeypatch):
    from brain import memory
    monkeypatch.setattr(memory, "SIMILAR_MAX", 3)
    monkeypatch.setattr(type(mem.embedder), "dup_threshold", property(lambda s: 0.999))
    for i in range(12):
        add(mem, f"the lighthouse keeper paints the northern door green again word{i}")
    r = mem.consolidate(30)
    assert r["counts"]["linked"] and max(len(n.links) for n in mem.store.all_notes()) <= 3
    for n in mem.store.all_notes():
        assert N.read_note(mem.notes_dir, n.id).link_ids() == n.link_ids()
        assert all(n.id in mem.store.get_note(i).link_ids() for i in n.link_ids())


# ---- pages and the graph ----
def test_strength_in_sql_is_the_same_as_in_python(mem):
    for i, (when, imp) in enumerate([("2026-12-01T10:00:00+00:00", 0.1), ("2026-06-01T10:00:00Z", 0.9), ("2099-01-01T00:00:00+00:00", 0.5)]):
        add(mem, f"note {i}", last_accessed=when, importance=imp, strength=1.5)
    from brain.memory import strength_sql
    for r in mem.store.q(f"SELECT id, {strength_sql()} s FROM notes", (30,)):
        assert r["s"] == pytest.approx(effective_strength(mem.store.get_note(r["id"]), 30), rel=1e-3, abs=1e-6)


def test_notes_come_in_pages_that_together_hold_each_note_once(client):  # noqa: F811
    from brain.server import S
    for i in range(25):
        add(S.memory, f"Заметка номер {i} про маяк", title=f"T{i:02}", kind="episodic" if i % 5 == 0 else "semantic",
            created=f"2026-01-{i + 1:02}T00:00:00+00:00", tags=["Маяк"] if i < 3 else [], strength=1 + i / 100)
    get = lambda **p: client.get("/api/memory/notes", params=p).json()  # noqa: E731
    for sort, first in (("recent", "T24"), ("title", "T00"), ("strength", "T24"), ("links", None), ("accessed", None)):
        pages = [get(sort=sort, limit=10, offset=o) for o in (0, 10, 20)]
        ids = [n["id"] for p in pages for n in p["notes"]]
        assert [len(p["notes"]) for p in pages] == [10, 10, 5] and len(set(ids)) == 25
        assert pages[0]["matched"] == pages[0]["total"] == 25 and (not first or pages[0]["notes"][0]["title"] == first)
    assert get(kind="episodic")["matched"] == 5 and get(q="МАЯК")["matched"] == 25 and get(q="t07")["matched"] == 1
    assert get(q="маяк", kind="episodic", limit=2)["matched"] == 5 and get(q="100% nothing")["matched"] == 0
    assert get(q="t07 маяк", limit=1)["matched"] == 25 and get(q="t07", sort="match")["notes"][0]["title"] == "T07"
    add(S.memory, "T07 is only mentioned here", title="Newest", created="2026-05-01T00:00:00+00:00")
    assert [n["title"] for n in get(q="T07", sort="match")["notes"]] == ["T07", "Newest"]
    S.memory.delete(get(q="only mentioned")["notes"][0]["id"])
    assert len(get(limit=100000)["notes"]) == 25 and len(get(limit=-5, offset=-5)["notes"]) == 1


def test_a_large_graph_is_drawn_in_part_and_any_note_can_be_brought_in(client):  # noqa: F811
    from brain.server import S
    m = S.memory
    lone = [add(m, f"lone {i}", origin={"app": "claude-code", "project": "shop"} if i < 4 else {}) for i in range(12)]
    hub = add(m, "hub", links=[Link(id=n.id, why="x") for n in lone[:3]])
    g = client.get("/api/memory/graph?limit=5").json()
    assert len(g["nodes"]) == 5 and g["total"] == 13 and hub.id in {n["id"] for n in g["nodes"]}
    shown = {n["id"] for n in g["nodes"]}
    assert all(e["source"] in shown and e["target"] in shown for e in g["edges"])
    assert sorted(g["sources"]) == [["Chats here", 9], ["shop", 4]]
    s = client.get("/api/memory/graph", params={"source": "shop"}).json()
    assert {n["id"] for n in s["nodes"]} == {n.id for n in lone[:4]}
    a = client.get("/api/memory/graph", params={"around": lone[0].id}).json()
    assert {n["id"] for n in a["nodes"]} == {hub.id, *(n.id for n in lone[:3])} and len(a["edges"]) == 3
    assert client.get("/api/memory/graph?around=n-20200101-abcdef").status_code == 404


# ---- folders ----
def test_a_large_folder_is_split_and_everything_still_works(client, monkeypatch):  # noqa: F811
    from brain.server import S
    m = S.memory
    notes = [add(m, f"lighthouse number {i}") for i in range(8)]
    assert client.post("/api/memory/backup").json()["changed"] == 8
    old = client.get("/api/memory/backup").json()["commits"][0]["id"]
    monkeypatch.setattr(N, "FLAT_MAX", 5)
    assert m.sync() == {"added": 0, "changed": 0, "removed": 0}
    assert not list(m.notes_dir.glob("*.md")) and len(list(m.notes_dir.glob("??/*.md"))) == 8
    a = notes[0]
    assert N.note_path(m.notes_dir, a.id).parent.name == a.id[-2:] and N.read_note(m.notes_dir, a.id).content == a.content
    new = add(m, "written after the split")
    assert N.note_path(m.notes_dir, new.id).parent != m.notes_dir
    by_hand = Note(id="n-20260101-abcdef", content="put in the main folder by hand")
    (m.notes_dir / f"{by_hand.id}.md").write_text(N.to_markdown(by_hand), encoding="utf-8")
    assert m.sync()["added"] == 1 and m.sync() == {"added": 0, "changed": 0, "removed": 0} and m.reindex()["notes"] == 10
    assert client.get(f"/api/memory/notes/{new.id}").json()["markdown"].startswith("---")
    # the backup follows the move, brings back a note from before it, and still forgets for good
    assert client.post("/api/memory/backup").json()["changed"]
    assert client.post("/api/memory/backup/restore", json={"id": a.id, "commit": old}).status_code == 200
    assert not (m.notes_dir / f"{a.id}.md").exists()
    client.delete(f"/api/memory/notes/{a.id}")
    assert not S.backup._ever({a.id}) and S.backup._ever({notes[1].id})
    client.post("/api/memory/reset")
    assert not list(N.scan(m.notes_dir)) and m.store.note_count() == 0


def test_the_backup_takes_many_notes_in_batches(client, monkeypatch):  # noqa: F811
    from brain import backup
    from brain.server import S
    monkeypatch.setattr(backup, "BATCH", 3)
    notes = [add(S.memory, f"note {i}") for i in range(10)]
    assert client.post("/api/memory/backup").json()["changed"] == 10
    S.memory.delete(notes[0].id)
    notes[1].content = "changed"
    S.memory.save(notes[1])
    assert client.post("/api/memory/backup").json()["changed"] == 2


def test_the_budget_is_large_enough_to_leave_todays_searches_alone():
    assert store_mod.FTS_BUDGET >= 20_000
