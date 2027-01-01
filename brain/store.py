"""SQLite: the notes index (rebuilt from the markdown files at will), chats and metrics.

The notes folder is the truth; the notes tables here are an index for keyword search
(FTS5), vector search (embeddings as blobs) and link walking. Chats, messages and turn
metrics live only here.
"""
from __future__ import annotations

import json
import re
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from .notes import PLAYBOOK_SOURCE, Note, link_origin, source_of
from .vectors import VectorIndex

SCHEMA = """
PRAGMA journal_mode=WAL;
CREATE TABLE IF NOT EXISTS notes(
  id TEXT PRIMARY KEY, title TEXT, kind TEXT, content TEXT, context TEXT,
  keywords TEXT, tags TEXT, created TEXT, updated TEXT, last_accessed TEXT,
  access_count INTEGER, strength REAL, importance REAL, source_chat TEXT, superseded_by TEXT,
  data TEXT);
CREATE VIRTUAL TABLE IF NOT EXISTS notes_fts USING fts5(id UNINDEXED, title, content, context, keywords, tags,
  tokenize='porter unicode61');
CREATE TABLE IF NOT EXISTS fts_rows(id TEXT PRIMARY KEY, n INTEGER) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS files(id TEXT PRIMARY KEY, mtime INTEGER, size INTEGER) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS compared(id TEXT PRIMARY KEY) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS vectors(id TEXT PRIMARY KEY, model TEXT, dim INTEGER, vec BLOB);
CREATE TABLE IF NOT EXISTS cues(id TEXT, text TEXT, model TEXT, dim INTEGER, vec BLOB,
  practised INTEGER DEFAULT 0, PRIMARY KEY(id, text)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS links(src TEXT, dst TEXT, why TEXT, weight REAL, made_by TEXT, PRIMARY KEY(src, dst));
CREATE INDEX IF NOT EXISTS links_dst ON links(dst);
CREATE TABLE IF NOT EXISTS chats(
  id TEXT PRIMARY KEY, title TEXT, created REAL, updated REAL, memory_on INTEGER DEFAULT 1,
  pinned INTEGER DEFAULT 0, model TEXT DEFAULT '');
CREATE TABLE IF NOT EXISTS messages(
  id TEXT PRIMARY KEY, chat_id TEXT, role TEXT, content TEXT, created REAL, meta TEXT DEFAULT '{}');
CREATE INDEX IF NOT EXISTS messages_chat ON messages(chat_id, created);
CREATE TABLE IF NOT EXISTS turns(
  id TEXT PRIMARY KEY, chat_id TEXT, message_id TEXT, created REAL, mode TEXT, memory_on INTEGER,
  model TEXT, input_tokens INTEGER, output_tokens INTEGER, cache_read_tokens INTEGER,
  memory_input_tokens INTEGER, memory_output_tokens INTEGER, context_tokens INTEGER,
  full_history_tokens INTEGER, recalled INTEGER, notes_written INTEGER, latency_ms INTEGER,
  first_token_ms INTEGER, recall_ms INTEGER, memorize_ms INTEGER, cost REAL, stopped INTEGER, error TEXT,
  cache_write_tokens INTEGER);
"""


# the notes table: a note's own fields, then "source" (added later, so always the last column)
NOTE_COLS = "id,title,kind,content,context,keywords,tags,created,updated,last_accessed,access_count,strength,importance,source_chat,superseded_by,data,source"
UNCUED = "superseded_by='' AND kind!='rule' AND json_extract(data, '$.cues') IS NULL"      # intuition.py has not seen it
# keyword search: when the words of a question are in more entries than this together, the most common are left out
FTS_BUDGET = 50_000


# groups of situations, searched apart (memory.fitting). PRACTISED: requests learned by practice, for how the user
# wants things done; IDLE: practised ones of a note that no longer says that; FACT: the sentences of a note that
# states facts; BOOK: those of a note on how a kind of thing is built (playbook.py). A note about ten things is close to none of them, so memory.look_up() compares each sentence
HABIT, CHOICE, HOWTO, PRACTISED, IDLE, FACT, BOOK = 1, 2, 3, 4, 5, 6, 7
OWN_CUES = [0, HABIT, CHOICE, HOWTO]


CUE, LEARNED, SENTENCE = 0, 1, 2          # what a row of the cues table is (column "practised")
FACTS_MAX = 12                            # sentences indexed per note
_END = re.compile(r"(?<=[.!?…])\s+|\n+")


def sentences(kind: str, content: str) -> list[str]:
    if kind != "semantic":
        return []
    return list(dict.fromkeys(x[:400] for s in _END.split(content) if len(x := " ".join(s.split())) >= 15))[:FACTS_MAX]


def cue_group(kind: str, lasting: bool, practised: int = 0, source: str = "") -> int:
    if practised == SENTENCE:
        return FACT
    if source == PLAYBOOK_SOURCE:
        return BOOK
    if practised:
        return PRACTISED if lasting and kind != "rule" else IDLE
    return 0 if kind == "rule" else HABIT if lasting else CHOICE if kind == "decision" else HOWTO if kind == "procedural" else 0


def _now() -> float:
    return time.time()


def has_text(q: str, *texts) -> bool:
    """For SQL: one of the texts contains q (lower case, in any alphabet; SQLite's own only knows a-z)."""
    return any(q in (t or "").lower() for t in texts)


def rare_words(db: sqlite3.Connection, table: str, words: list[str], budget: int = FTS_BUDGET, keep: int = 3) -> list[str]:
    """The words worth searching for in a large full-text index. Ranking reads every entry that has any of the
    words, and a word that is in a tenth of a million notes says little about any of them. So: the rarest
    words, as many as fit the budget and at least `keep`. In a small index that is all of them."""
    size = db.execute(f"SELECT max(id) FROM {table}_docsize").fetchone()[0] or 0
    if size <= budget or len(words) <= keep:
        return words
    db.execute(f"CREATE VIRTUAL TABLE IF NOT EXISTS temp.{table}_words USING fts5vocab('main', '{table}', 'row')")
    db.execute("CREATE VIRTUAL TABLE IF NOT EXISTS temp.stems USING fts5(w, tokenize='porter unicode61')")
    db.execute("CREATE VIRTUAL TABLE IF NOT EXISTS temp.stem_of USING fts5vocab('temp', 'stems', 'instance')")
    db.execute("DELETE FROM temp.stems")
    db.executemany("INSERT INTO temp.stems(rowid, w) VALUES(?,?)", list(enumerate(words, 1)))
    count: dict[int, int] = {}
    for i, term in db.execute("SELECT doc, term FROM temp.stem_of").fetchall():
        r = db.execute(f"SELECT doc FROM temp.{table}_words WHERE term=?", (term,)).fetchone()
        n = r[0] if r else 0
        count[i] = min(count.get(i, n), n)            # a word the index splits in two is as rare as its rarest part
    out, total = [], 0
    for i in sorted((i for i in count if count[i]), key=count.get):
        if len(out) >= keep and total + count[i] > budget:
            break
        out.append(words[i - 1])
        total += count[i]
    return out


class Store:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None)
        self.db.row_factory = sqlite3.Row
        self.lock = threading.RLock()
        self._index: tuple | None = None         # ((model, dim), VectorIndex)
        self._cues: tuple | None = None          # the same for the situations notes matter in: (note id, text) -> vector
        self._batch = 0                          # depth of batch()
        self.touched: set[str] = set()           # notes whose vector changed; sleep empties it when it starts
        self.db.create_function("tags_text", 1, lambda t: "\n".join(json.loads(t or "[]")), deterministic=True)
        self.db.create_function("has_text", -1, has_text, deterministic=True)
        with self.lock:
            self.db.executescript(SCHEMA)
            if "made_by" not in [r["name"] for r in self.db.execute("PRAGMA table_info(links)")]:
                self.db.execute("ALTER TABLE links ADD COLUMN made_by TEXT")
                self.db.executemany("UPDATE links SET made_by=? WHERE src=? AND dst=?",
                                    [(link_origin(r["why"] or ""), r["src"], r["dst"]) for r in
                                     self.db.execute("SELECT src, dst, why FROM links").fetchall()])
            if "cache_write_tokens" not in [r["name"] for r in self.db.execute("PRAGMA table_info(turns)")]:
                self.db.execute("ALTER TABLE turns ADD COLUMN cache_write_tokens INTEGER")
            self._upgrade()

    def _upgrade(self) -> None:
        """Bring the index of an earlier version up to date."""
        with self.batch():
            if "source" not in [r["name"] for r in self.db.execute("PRAGMA table_info(notes)")]:
                self.db.execute("ALTER TABLE notes ADD COLUMN source TEXT")
                for (nid,) in self.db.execute("SELECT id FROM notes").fetchall():
                    self.db.execute("UPDATE notes SET source=? WHERE id=?", (source_of(self.get_note(nid)), nid))
            if "practised" not in [r["name"] for r in self.db.execute("PRAGMA table_info(cues)")]:
                self.db.execute("ALTER TABLE cues ADD COLUMN practised INTEGER DEFAULT 0")
            if self.db.execute("PRAGMA user_version").fetchone()[0] < 1:            # sentences were not indexed yet
                for nid, text in self.db.execute("SELECT id, content FROM notes WHERE kind='semantic'").fetchall():
                    self.db.executemany("INSERT OR IGNORE INTO cues(id, text, model, dim, practised) VALUES(?,?,'',0,?)",
                                        [(nid, s, SENTENCE) for s in sentences("semantic", text)])
                self.db.execute("PRAGMA user_version=1")
            if not self.db.execute("SELECT 1 FROM fts_rows LIMIT 1").fetchone():
                self.db.execute("INSERT OR REPLACE INTO fts_rows SELECT id, rowid FROM notes_fts")
            for col in ("created", "last_accessed", "source"):
                self.db.execute(f"CREATE INDEX IF NOT EXISTS notes_{col} ON notes({col})")
            # small ones, for questions asked often about a few of many notes (reflect.py, intuition.py)
            for name, which in (("rule", "kind='rule'"), ("lasting", "json_extract(data, '$.lasting')=1"), ("uncued", UNCUED)):
                self.db.execute(f"CREATE INDEX IF NOT EXISTS notes_{name} ON notes(created) WHERE {which}")

    @contextmanager
    def batch(self):
        """Several writes as one transaction: all of them or none, and one wait for the disk."""
        with self.lock:
            if self._batch:                      # inside another batch: that one commits
                self._batch += 1
                try:
                    yield
                finally:
                    self._batch -= 1
                return
            self.db.execute("BEGIN")
            self._batch = 1
            try:
                yield
                self.db.execute("COMMIT")
            except BaseException:
                self.db.execute("ROLLBACK")
                self._index = self._cues = None  # they may hold vectors that were rolled back
                raise
            finally:
                self._batch = 0

    def q(self, sql: str, args=()) -> list[sqlite3.Row]:
        with self.lock:
            return self.db.execute(sql, args).fetchall()

    def q_ids(self, sql: str, args=()) -> list[str]:
        with self.lock:
            return [r[0] for r in self.db.execute(sql, args)]

    def x(self, sql: str, args=()) -> None:
        with self.lock:
            if "vectors" in sql.lower():
                self._index = None
            self.db.execute(sql, args)

    # ---------------- notes index ----------------
    def upsert_note(self, n: Note, vec: np.ndarray | None, model: str, rebuild: bool = False) -> None:
        """vec None: keep the stored vector. rebuild: write the keyword index even if the text is the same."""
        kw, tags = json.dumps(n.keywords), json.dumps(n.tags)
        with self.batch():
            old = self.db.execute("SELECT title, content, context, keywords, tags FROM notes WHERE id=?", (n.id,)).fetchone()
            self.db.execute(
                f"INSERT OR REPLACE INTO notes({NOTE_COLS}) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (n.id, n.title, n.kind, n.content, n.context, kw, tags,
                 n.created, n.updated, n.last_accessed, n.access_count, n.strength, n.importance,
                 n.source_chat, n.superseded_by, json.dumps(n.to_dict()), source_of(n)),
            )
            if rebuild or not old or tuple(old) != (n.title, n.content, n.context, kw, tags):
                self._drop_words(n.id)
                row = self.db.execute(
                    "INSERT INTO notes_fts(id,title,content,context,keywords,tags) VALUES(?,?,?,?,?,?)",
                    (n.id, n.title, n.content, n.context, " ".join(n.keywords), " ".join(n.tags))).lastrowid
                self.db.execute("INSERT OR REPLACE INTO fts_rows VALUES(?,?)", (n.id, row))
            if vec is not None:
                self.set_vector(n.id, vec, model)
            texts = {**dict.fromkeys(sentences(n.kind, n.content), SENTENCE), **dict.fromkeys(n.practice, LEARNED), **dict.fromkeys(n.cues or [], CUE)}
            self._put_cues(n.id, texts)
            for t, practised in texts.items() if self._cues else []:
                self._cues[1].regroup((n.id, t), cue_group(n.kind, n.lasting, practised, source_of(n)))
            self.db.execute("DELETE FROM links WHERE src=?", (n.id,))
            self.db.executemany("INSERT OR REPLACE INTO links VALUES(?,?,?,?,?)",
                                [(n.id, l.id, l.why, l.weight, l.by) for l in n.links])

    def _put_cues(self, note_id: str, texts: dict[str, int]) -> None:
        """The situations and sentences of a note. New ones get their vector from set_cue_vectors()."""
        have = {r[0]: int(r[1] or 0) for r in self.db.execute("SELECT text, practised FROM cues WHERE id=?", (note_id,))}
        for t in have.keys() - texts.keys():
            self.db.execute("DELETE FROM cues WHERE id=? AND text=?", (note_id, t))
            if self._cues:
                self._cues[1].remove((note_id, t))
        self.db.executemany("INSERT INTO cues(id, text, model, dim, practised) VALUES(?,?,'',0,?)", [(note_id, t, p) for t, p in texts.items() if t not in have])
        self.db.executemany("UPDATE cues SET practised=? WHERE id=? AND text=?", [(p, note_id, t) for t, p in texts.items() if have.get(t, p) != p])

    def cues_missing_vectors(self, model: str, dim: int, note_id: str | None = None) -> list[tuple[str, str]]:
        one, args = (" AND id=?", (note_id,)) if note_id else ("", ())
        return [(r[0], r[1]) for r in self.q(f"SELECT id, text FROM cues WHERE (model!=? OR dim!=?){one}", (model, dim, *args))]

    def set_cue_vectors(self, keys: list[tuple[str, str]], vecs: np.ndarray, model: str) -> None:
        with self.batch():
            for (nid, text), v in zip(keys, vecs):
                v, dim = np.asarray(v, dtype=np.float32), int(v.shape[0])
                cur = self.db.execute("UPDATE cues SET model=?, dim=?, vec=? WHERE id=? AND text=?", (model, dim, v.tobytes(), nid, text))
                if cur.rowcount and self._cues and self._cues[0] == (model, dim):
                    r = self.db.execute("SELECT n.kind, json_extract(n.data, '$.lasting'), c.practised, n.source FROM notes n JOIN cues c ON c.id=n.id WHERE n.id=? AND c.text=?", (nid, text)).fetchone()
                    self._cues[1].put((nid, text), v, cue_group(r[0], bool(r[1]), r[2], r[3]) if r else 0)

    def cue_index(self, model: str, dim: int) -> VectorIndex:
        """The vectors of the situations, in memory, like index()."""
        with self.lock:
            if not self._cues or self._cues[0] != (model, dim):
                rows = self.db.execute("SELECT c.id, c.text, c.vec, n.kind, json_extract(n.data, '$.lasting'), c.practised, n.source FROM cues c JOIN notes n ON n.id=c.id "
                                       "WHERE c.model=? AND c.dim=?", (model, dim)).fetchall()
                ix = VectorIndex(dim, len(rows) + len(rows) // 20 + 256)
                if rows:
                    ix.put_many([(r[0], r[1]) for r in rows], np.frombuffer(b"".join(r[2] for r in rows), dtype=np.float32).reshape(-1, dim),
                                [cue_group(r[3], bool(r[4]), r[5], r[6]) for r in rows])
                self._cues = ((model, dim), ix)
            return self._cues[1]

    def _drop_words(self, note_id: str) -> None:
        # by row number: the index has no other way to find a note than reading all of them
        r = self.db.execute("SELECT n FROM fts_rows WHERE id=?", (note_id,)).fetchone()
        if r:
            self.db.execute("DELETE FROM notes_fts WHERE rowid=?", (r[0],))
            self.db.execute("DELETE FROM fts_rows WHERE id=?", (note_id,))

    def set_vector(self, note_id: str, vec: np.ndarray, model: str) -> None:
        vec = np.asarray(vec, dtype=np.float32)
        with self.batch():
            self.db.execute("INSERT OR REPLACE INTO vectors VALUES(?,?,?,?)", (note_id, model, int(vec.shape[0]), vec.tobytes()))
            self.db.execute("DELETE FROM compared WHERE id=?", (note_id,))
            self.touched.add(note_id)
            if self._index:
                if self._index[0] == (model, int(vec.shape[0])):
                    self._index[1].put(note_id, vec)
                else:
                    self._index[1].remove(note_id)

    def delete_note(self, note_id: str) -> None:
        with self.batch():
            self._drop_words(note_id)
            self._put_cues(note_id, {})
            for t, c in (("notes", "id"), ("vectors", "id"), ("compared", "id"), ("files", "id"), ("links", "src"), ("links", "dst")):
                self.db.execute(f"DELETE FROM {t} WHERE {c}=?", (note_id,))
            if self._index:
                self._index[1].remove(note_id)

    def clear_notes(self) -> None:
        with self.batch():
            self._index = self._cues = None
            for t in ("notes", "notes_fts", "fts_rows", "vectors", "cues", "links", "files", "compared"):
                self.db.execute(f"DELETE FROM {t}")

    def set_file(self, note_id: str, mtime: int, size: int) -> None:
        with self.lock:
            self.db.execute("INSERT OR REPLACE INTO files VALUES(?,?,?)", (note_id, mtime, size))

    def get_note(self, note_id: str) -> Note | None:
        r = self.q("SELECT data FROM notes WHERE id=?", (note_id,))
        return Note.from_dict(json.loads(r[0]["data"])) if r else None

    def all_notes(self) -> list[Note]:
        return [Note.from_dict(json.loads(r["data"])) for r in self.q("SELECT data FROM notes")]

    def has_notes(self) -> bool:
        return bool(self.q("SELECT 1 FROM notes LIMIT 1"))

    def titles(self, ids) -> dict[str, str]:
        ids, out = list(ids), {}
        for i in range(0, len(ids), 500):
            part = ids[i:i + 500]
            out.update((r["id"], r["title"]) for r in self.q(f"SELECT id, title FROM notes WHERE id IN ({','.join('?' * len(part))})", part))
        return out

    def note_count(self) -> int:
        return self.q("SELECT count(*) c FROM notes")[0]["c"]

    def index(self, model: str, dim: int) -> VectorIndex:
        """The vectors of a model, in memory. Read once; after that every change is made in place."""
        with self.lock:
            if not self._index or self._index[0] != (model, dim):
                n = self.db.execute("SELECT count(*) FROM vectors WHERE model=? AND dim=?", (model, dim)).fetchone()[0]
                ix = VectorIndex(dim, n + n // 20 + 1024)
                cur = self.db.execute("SELECT id, vec FROM vectors WHERE model=? AND dim=?", (model, dim))
                while rows := cur.fetchmany(10_000):
                    ix.put_many([r[0] for r in rows], np.frombuffer(b"".join(r[1] for r in rows), dtype=np.float32).reshape(-1, dim))
                self._index = ((model, dim), ix)
            return self._index[1]

    def vectors(self, model: str, dim: int) -> tuple[list[str], np.ndarray]:
        """Every vector of a model, as (ids, matrix): a copy, for checks. Searches use index()."""
        return self.index(model, dim).matrix()

    def ids_missing_vectors(self, model: str, dim: int | None = None) -> list[str]:
        """Notes with no vector from this model (or one of the wrong size, which another embedder made)."""
        if dim is None:
            return [r["id"] for r in self.q(
                "SELECT n.id FROM notes n LEFT JOIN vectors v ON v.id=n.id AND v.model=? WHERE v.id IS NULL", (model,))]
        return [r["id"] for r in self.q(
            "SELECT n.id FROM notes n LEFT JOIN vectors v ON v.id=n.id AND v.model=? AND v.dim=? WHERE v.id IS NULL",
            (model, dim))]

    def fts(self, query: str, limit: int = 20) -> list[tuple[str, float]]:
        from .embed import content_words

        words = list(dict.fromkeys(content_words(query)))[:24]
        if not words:
            return []
        try:
            with self.lock:
                words = rare_words(self.db, "notes_fts", words)
            if not words:
                return []
            expr = " OR ".join('"' + w.replace('"', "") + '"' for w in words)
            rows = self.q(
                "SELECT id, bm25(notes_fts, 0, 3.0, 1.0, 1.0, 2.0, 2.0) s FROM notes_fts WHERE notes_fts MATCH ? "
                "ORDER BY s LIMIT ?", (expr, limit))
        except sqlite3.OperationalError:
            return []
        return [(r["id"], -float(r["s"])) for r in rows]

    def links_of(self, note_id: str) -> list[sqlite3.Row]:
        return self.q("SELECT src, dst, why, weight, made_by FROM links WHERE src=? OR dst=?", (note_id, note_id))

    def all_links(self) -> list[sqlite3.Row]:
        return self.q("SELECT src, dst, why, weight, made_by FROM links")

    # ---------------- chats ----------------
    def create_chat(self, title: str = "New chat", memory_on: bool = True) -> dict:
        cid = "c-" + uuid.uuid4().hex[:10]
        t = _now()
        self.x("INSERT INTO chats(id,title,created,updated,memory_on,pinned,model) VALUES(?,?,?,?,?,0,'')",
               (cid, title, t, t, 1 if memory_on else 0))
        return self.get_chat(cid)

    def get_chat(self, cid: str) -> dict | None:
        r = self.q("SELECT * FROM chats WHERE id=?", (cid,))
        return self._chat(r[0]) if r else None

    def _chat(self, r) -> dict:
        d = dict(r)
        d["memory_on"] = bool(d["memory_on"])
        d["pinned"] = bool(d["pinned"])
        return d

    def list_chats(self) -> list[dict]:
        rows = self.q(
            "SELECT c.*, (SELECT count(*) FROM messages m WHERE m.chat_id=c.id) n, "
            "(SELECT content FROM messages m WHERE m.chat_id=c.id ORDER BY created DESC LIMIT 1) last "
            "FROM chats c ORDER BY pinned DESC, updated DESC")
        out = []
        for r in rows:
            d = self._chat(r)
            d["last"] = (d.get("last") or "")[:140]
            out.append(d)
        return out

    def update_chat(self, cid: str, **kw) -> dict | None:
        allowed = {"title", "memory_on", "pinned", "model", "updated"}
        sets = {k: v for k, v in kw.items() if k in allowed and v is not None}
        if sets:
            cols = ", ".join(f"{k}=?" for k in sets)
            vals = [int(v) if isinstance(v, bool) else v for v in sets.values()]
            self.x(f"UPDATE chats SET {cols} WHERE id=?", (*vals, cid))
        return self.get_chat(cid)

    def touch_chat(self, cid: str) -> None:
        self.x("UPDATE chats SET updated=? WHERE id=?", (_now(), cid))

    def delete_chat(self, cid: str) -> None:
        with self.lock:
            self.db.execute("DELETE FROM messages WHERE chat_id=?", (cid,))
            self.db.execute("DELETE FROM chats WHERE id=?", (cid,))

    def add_message(self, cid: str, role: str, content: str, meta: dict | None = None) -> dict:
        mid = "m-" + uuid.uuid4().hex[:12]
        t = _now()
        # keep order stable even within the same clock tick
        last = self.q("SELECT max(created) t FROM messages WHERE chat_id=?", (cid,))[0]["t"]
        if last is not None and t <= last:
            t = last + 0.000001
        self.x("INSERT INTO messages VALUES(?,?,?,?,?,?)", (mid, cid, role, content, t, json.dumps(meta or {})))
        self.touch_chat(cid)
        return self.get_message(mid)

    def update_message(self, mid: str, content: str | None = None, meta: dict | None = None) -> dict | None:
        m = self.get_message(mid)
        if not m:
            return None
        if content is not None:
            self.x("UPDATE messages SET content=? WHERE id=?", (content, mid))
        if meta is not None:
            merged = {**m["meta"], **meta}
            self.x("UPDATE messages SET meta=? WHERE id=?", (json.dumps(merged), mid))
        return self.get_message(mid)

    def get_message(self, mid: str) -> dict | None:
        r = self.q("SELECT * FROM messages WHERE id=?", (mid,))
        if not r:
            return None
        d = dict(r[0])
        d["meta"] = json.loads(d["meta"] or "{}")
        return d

    def messages(self, cid: str) -> list[dict]:
        out = []
        for r in self.q("SELECT * FROM messages WHERE chat_id=? ORDER BY created", (cid,)):
            d = dict(r)
            d["meta"] = json.loads(d["meta"] or "{}")
            out.append(d)
        return out

    def delete_messages_from(self, cid: str, mid: str) -> int:
        """Delete a message and everything after it in its chat (edit / regenerate)."""
        m = self.get_message(mid)
        if not m or m["chat_id"] != cid:
            return 0
        with self.lock:
            cur = self.db.execute("DELETE FROM messages WHERE chat_id=? AND created>=?", (cid, m["created"]))
            return cur.rowcount

    # ---------------- metrics ----------------
    def add_turn(self, row: dict) -> None:
        cols = ["id", "chat_id", "message_id", "created", "mode", "memory_on", "model", "input_tokens",
                "output_tokens", "cache_read_tokens", "memory_input_tokens", "memory_output_tokens",
                "context_tokens", "full_history_tokens", "recalled", "notes_written", "latency_ms",
                "first_token_ms", "recall_ms", "memorize_ms", "cost", "stopped", "error", "cache_write_tokens"]
        row = {"id": "t-" + uuid.uuid4().hex[:10], "created": _now(), **row}
        self.x(f"INSERT INTO turns({','.join(cols)}) VALUES({','.join('?' * len(cols))})",
               [row.get(c) for c in cols])

    def update_turn_memory(self, message_id: str, **kw) -> None:
        sets = ", ".join(f"{k}=?" for k in kw)
        self.x(f"UPDATE turns SET {sets} WHERE message_id=?", (*kw.values(), message_id))

    def add_turn_memory(self, message_id: str, tokens_in: int, tokens_out: int, cost: float) -> None:
        self.x("UPDATE turns SET memory_input_tokens=memory_input_tokens+?, memory_output_tokens=memory_output_tokens+?, cost=cost+? WHERE message_id=?",
               (tokens_in, tokens_out, cost, message_id))

    def turns(self, limit: int = 500) -> list[dict]:
        return [dict(r) for r in self.q("SELECT * FROM turns ORDER BY created DESC LIMIT ?", (limit,))]

    def clear_turns(self) -> None:
        self.x("DELETE FROM turns")
