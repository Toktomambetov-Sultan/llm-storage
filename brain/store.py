"""SQLite: the notes index (rebuilt from the markdown files at will), chats and metrics.

The notes folder is the truth; the notes tables here are an index for keyword search
(FTS5), vector search (embeddings as blobs) and link walking. Chats, messages and turn
metrics live only here.
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from pathlib import Path

import numpy as np

from .notes import Note, link_origin

SCHEMA = """
PRAGMA journal_mode=WAL;
CREATE TABLE IF NOT EXISTS notes(
  id TEXT PRIMARY KEY, title TEXT, kind TEXT, content TEXT, context TEXT,
  keywords TEXT, tags TEXT, created TEXT, updated TEXT, last_accessed TEXT,
  access_count INTEGER, strength REAL, importance REAL, source_chat TEXT, superseded_by TEXT,
  data TEXT);
CREATE VIRTUAL TABLE IF NOT EXISTS notes_fts USING fts5(id UNINDEXED, title, content, context, keywords, tags,
  tokenize='porter unicode61');
CREATE TABLE IF NOT EXISTS vectors(id TEXT PRIMARY KEY, model TEXT, dim INTEGER, vec BLOB);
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


def _now() -> float:
    return time.time()


class Store:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None)
        self.db.row_factory = sqlite3.Row
        self.lock = threading.RLock()
        self._vgen = 0                    # bumped whenever a vector is written or removed
        self._vcache = None               # ((model, dim, gen), ids, matrix)
        with self.lock:
            self.db.executescript(SCHEMA)
            if "made_by" not in [r["name"] for r in self.db.execute("PRAGMA table_info(links)")]:
                self.db.execute("ALTER TABLE links ADD COLUMN made_by TEXT")
                self.db.executemany("UPDATE links SET made_by=? WHERE src=? AND dst=?",
                                    [(link_origin(r["why"] or ""), r["src"], r["dst"]) for r in
                                     self.db.execute("SELECT src, dst, why FROM links").fetchall()])
            if "cache_write_tokens" not in [r["name"] for r in self.db.execute("PRAGMA table_info(turns)")]:
                self.db.execute("ALTER TABLE turns ADD COLUMN cache_write_tokens INTEGER")

    def q(self, sql: str, args=()) -> list[sqlite3.Row]:
        with self.lock:
            return self.db.execute(sql, args).fetchall()

    def x(self, sql: str, args=()) -> None:
        with self.lock:
            if "vectors" in sql.lower():
                self._vgen += 1
            self.db.execute(sql, args)

    # ---------------- notes index ----------------
    def upsert_note(self, n: Note, vec: np.ndarray | None, model: str) -> None:
        with self.lock:
            self.db.execute("BEGIN")
            try:
                self.db.execute(
                    "INSERT OR REPLACE INTO notes VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (n.id, n.title, n.kind, n.content, n.context, json.dumps(n.keywords), json.dumps(n.tags),
                     n.created, n.updated, n.last_accessed, n.access_count, n.strength, n.importance,
                     n.source_chat, n.superseded_by, json.dumps(n.to_dict())),
                )
                self.db.execute("DELETE FROM notes_fts WHERE id=?", (n.id,))
                self.db.execute(
                    "INSERT INTO notes_fts(id,title,content,context,keywords,tags) VALUES(?,?,?,?,?,?)",
                    (n.id, n.title, n.content, n.context, " ".join(n.keywords), " ".join(n.tags)),
                )
                if vec is not None:
                    self._vgen += 1
                    self.db.execute(
                        "INSERT OR REPLACE INTO vectors VALUES(?,?,?,?)",
                        (n.id, model, int(vec.shape[0]), vec.astype(np.float32).tobytes()),
                    )
                self.db.execute("DELETE FROM links WHERE src=?", (n.id,))
                for l in n.links:
                    self.db.execute("INSERT OR REPLACE INTO links VALUES(?,?,?,?,?)", (n.id, l.id, l.why, l.weight, l.by))
                self.db.execute("COMMIT")
            except Exception:
                self.db.execute("ROLLBACK")
                raise

    def delete_note(self, note_id: str) -> None:
        with self.lock:
            self._vgen += 1
            for t, c in (("notes", "id"), ("notes_fts", "id"), ("vectors", "id"), ("links", "src")):
                self.db.execute(f"DELETE FROM {t} WHERE {c}=?", (note_id,))
            self.db.execute("DELETE FROM links WHERE dst=?", (note_id,))

    def clear_notes(self) -> None:
        with self.lock:
            self._vgen += 1
            for t in ("notes", "notes_fts", "vectors", "links"):
                self.db.execute(f"DELETE FROM {t}")

    def get_note(self, note_id: str) -> Note | None:
        r = self.q("SELECT data FROM notes WHERE id=?", (note_id,))
        return Note.from_dict(json.loads(r[0]["data"])) if r else None

    def all_notes(self) -> list[Note]:
        return [Note.from_dict(json.loads(r["data"])) for r in self.q("SELECT data FROM notes")]

    def note_count(self) -> int:
        return self.q("SELECT count(*) c FROM notes")[0]["c"]

    def vectors(self, model: str, dim: int | None = None) -> tuple[list[str], np.ndarray]:
        """Every vector of a model, as (ids, matrix). Kept in memory until a vector changes, so a
        search costs one matrix product, not a read of the whole table."""
        key = (model, dim, self._vgen)
        c = self._vcache
        if c and c[0] == key:
            return c[1], c[2]
        ids, mat = self._read_vectors(model, dim)
        self._vcache = (key, ids, mat)
        return ids, mat

    def _read_vectors(self, model: str, dim: int | None) -> tuple[list[str], np.ndarray]:
        if dim is None:
            rows = self.q("SELECT id, dim, vec FROM vectors WHERE model=?", (model,))
        else:
            rows = self.q("SELECT id, dim, vec FROM vectors WHERE model=? AND dim=?", (model, dim))
        if not rows:
            return [], np.zeros((0, 1), dtype=np.float32)
        ids = [r["id"] for r in rows]
        mat = np.stack([np.frombuffer(r["vec"], dtype=np.float32) for r in rows])
        return ids, mat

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
        expr = " OR ".join('"' + w.replace('"', "") + '"' for w in words)
        try:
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

    def turns(self, limit: int = 500) -> list[dict]:
        return [dict(r) for r in self.q("SELECT * FROM turns ORDER BY created DESC LIMIT ?", (limit,))]

    def clear_turns(self) -> None:
        self.x("DELETE FROM turns")
