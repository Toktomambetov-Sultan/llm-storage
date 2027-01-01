"""Long-term memory: A-MEM note writing, linking and evolution, plus brain-like recall.

memorize(): after each exchange
  1. note construction  - the memory model turns the exchange into self-contained notes
                          with keywords, tags, a context sentence, kind and importance
  2. link generation    - the new note's nearest neighbours (by embedding) go to the model,
                          which picks real links, or says the note merges into / supersedes one
  3. memory evolution   - linked neighbours can get an updated context and tags

recall(): before each reply
  1. cues               - vector search and keyword search (FTS5) find seed notes, fused by rank
  2. spreading activation - activation flows from seeds along links for `hops` steps
  3. strength & recency - a forgetting curve weights notes that were used recently / often
  4. reinforcement      - recalled notes get stronger; links used together get heavier
"""
from __future__ import annotations

import functools
import json
import math
import re
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import intuition, playbook
from . import notes as N
from .embed import Embedder
from .linking import batch_links
from .llm import LinkDecision, NoteDraft, Usage
from .notes import Note
from .redact import redact, scrub
from .store import BOOK, CHOICE, FACT, HABIT, HOWTO, OWN_CUES, PRACTISED, Store


MIN_RECALL_SCORE = 0.12
SIMILAR_LINK = 0.5        # activation a link made only because two notes are close passes on, next to a reasoned one
NEAR_MAX = 50             # sleep looks at this many nearest neighbours of a new note
SIMILAR_MAX = 25          # a note with this many links gets no more only for being close to another
LIST_MAX = 500
BOOK_FITS, BOOK_LEAD = 0.5, 0.08     # how like a request a note on building that kind of thing must be, and by how much more than the next kind:
                           # the wrong kind is worse than none, and a second thought (thought.py) sorts out the unclear ones
HOW_WE = re.compile(r"\bhow (?:we|the user|they) (?:builds?|makes?|writes?|creates?)\b", re.I)
WISH_SAME = 0.6         # a note this close to a wish said in the same message only repeats it
LOOK_POOL, LOOK_CHARS = 14, 160      # sentences the re-ranker reads for one worded search, and how much of each
RERANK_WEIGHT = 0.7
RERANK_CHARS = 700       # its share of the final score; the rest is how the note was found


# the whole message, not its start: "ok, but use Postgres" and "yes, do it" may hold a decision
SMALL_TALK = re.compile(r"^\W*(?:(?:hi|hello|hey|thanks?|thank you|thx|ty|ok|okay|cool|nice|great|perfect|awesome|got it|bye|"
                        r"(?:good )?(?:morning|evening|night)|so much|very much|a lot|"
                        r"привет|здравствуйте|спасибо|большое|благодарю|ок|окей|хорошо|понятно|понял|поняла|ясно|супер|отлично|класс|пока)"
                        r"\W*){1,4}$", re.I)


def _parse(ts: str) -> float:
    try:
        return datetime.fromisoformat(ts).timestamp()
    except (TypeError, ValueError):
        return time.time()


def effective_strength(n: Note, half_life_days: float, now: float | None = None) -> float:
    """Strength after forgetting: halves every half-life without use; importance slows it."""
    now = now or time.time()
    days = max(0.0, (now - _parse(n.last_accessed)) / 86400)
    hl = half_life_days * (0.5 + n.importance)            # important notes fade slower
    return float(n.strength * 0.5 ** (days / max(hl, 0.1)))


@dataclass
class Recalled:
    note: Note
    score: float
    vector: float = 0.0
    keyword: float = 0.0
    via: str = "cue"            # cue | link | situation
    path: list[str] = field(default_factory=list)
    strength: float = 1.0
    relevance: float | None = None    # the re-ranker's 0..1 judgement of how well it answers the query
    cue: str = ""               # the situation of the note that is most like the query
    fit: float = 0.0            # how much alike the two are

    def to_dict(self) -> dict:
        return {
            "id": self.note.id, "title": self.note.title, "content": self.note.content,
            "kind": self.note.kind, "tags": self.note.tags, "keywords": self.note.keywords,
            "created": self.note.created, "score": round(self.score, 4), "vector": round(self.vector, 4),
            "keyword": round(self.keyword, 4), "via": self.via, "path": self.path,
            "strength": round(self.strength, 3),
            "relevance": None if self.relevance is None else round(self.relevance, 3),
            "cue": self.cue, "fit": round(self.fit, 3),
        }


def strength_sql() -> str:
    """effective_strength() in SQL, for sorting and filtering without reading every note. Takes one
    parameter, the half-life in days."""
    return ("(strength * pow(0.5, max(0.0, coalesce(julianday('now') - julianday(last_accessed), 0)) "
            "/ max(? * (0.5 + importance), 0.1)))")


def _locked(fn):
    """Changes to notes take turns: chats, the importer and sleep can run at the same time, and two
    writers working on the same note would undo each other's change (or, on Windows, fail)."""
    @functools.wraps(fn)
    def run(self, *a, **kw):
        with self.lock:
            return fn(self, *a, **kw)
    return run


class MemorySystem:
    reranker = None                   # set by the app: a rerank.Reranker, or None

    def __init__(self, store: Store, embedder: Embedder, notes_dir: Path):
        self.store = store
        self.embedder = embedder
        self.notes_dir = notes_dir
        self.lock = threading.RLock()
        notes_dir.mkdir(parents=True, exist_ok=True)

    # ---------------- index ----------------
    def fresh_id(self) -> str:
        """An id no note has: a repeated one would write over the older note."""
        while True:
            nid = N.new_id()
            if not self.store.q("SELECT 1 FROM notes WHERE id=?", (nid,)) and not N.note_path(self.notes_dir, nid).exists():
                return nid

    @_locked
    def reindex(self) -> dict:
        """Rebuild the SQLite index from the markdown files (the source of truth). A note whose text is
        the same keeps its vector: making vectors is the slow part."""
        known = {nid for nid, _, _ in N.scan(self.notes_dir)}
        for r in self.store.q("SELECT id FROM notes"):
            if r["id"] not in known:
                self.store.delete_note(r["id"])
        have = set(self.store.q_ids("SELECT id FROM vectors WHERE model=? AND dim=?", (self.embedder.name, self.embedder.dim)))
        done, part = 0, []

        def flush() -> None:
            new = [n for n, keep in part if not keep]
            vecs = iter(self.embedder.embed([self._embed_text(n) for n in new]) if new else [])
            with self.store.batch():
                for n, keep in part:
                    v = None if keep else next(vecs)
                    self.store.upsert_note(n, v, "" if v is None else self.embedder.name_for(v), rebuild=True)
            self.embed_cues()
            part.clear()

        for n in N.iter_notes(self.notes_dir):
            n.links = [l for l in n.links if l.id in known]      # drop links to deleted notes
            old = self.store.get_note(n.id) if n.id in have else None
            part.append((n, bool(old) and self._embed_text(old) == self._embed_text(n)))
            done += 1
            if len(part) >= 256:
                flush()
        flush()
        errors = list(N.iter_notes.last_errors)
        for name, _ in errors:                                   # what the index still had of an unreadable file
            self.store.delete_note(name.removesuffix(".md"))
        self._note_files()
        return {"notes": done, "errors": errors, "embedder": self.embedder.name}

    def _note_files(self) -> None:
        with self.store.batch():
            for nid, _, st in N.scan(self.notes_dir):
                self.store.set_file(nid, st.st_mtime_ns, st.st_size)

    @_locked
    def sync(self) -> dict:
        """Index changes made to the folder outside the app: files added, changed or removed. Only those
        files are read."""
        on_disk = {nid: (st.st_mtime_ns, st.st_size) for nid, _, st in N.scan(self.notes_dir)}
        if len(on_disk) > N.FLAT_MAX and not N.is_split(self.notes_dir):
            N.split_folder(self.notes_dir)
        indexed = set(self.store.q_ids("SELECT id FROM notes"))
        seen = {r["id"]: (r["mtime"], r["size"]) for r in self.store.q("SELECT id, mtime, size FROM files")}
        stale = indexed - on_disk.keys()
        for nid in stale:
            self.store.delete_note(nid)
        added, changed, read, same = 0, 0, [], []
        for nid in sorted(on_disk):
            if nid in indexed and nid not in seen:
                same.append(nid)                       # indexed before files were tracked
            elif nid not in indexed or seen[nid] != on_disk[nid]:
                read.append(nid)
        for i in range(0, len(read), 64):
            part = []
            for nid in read[i:i + 64]:
                try:
                    part.append(N.read_note(self.notes_dir, nid))
                except Exception:  # noqa: BLE001
                    continue
            old = {n.id: self.store.get_note(n.id) for n in part if n.id in indexed}
            new = [n for n in part if n.id not in old or self._embed_text(old[n.id]) != self._embed_text(n)]
            vecs = dict(zip([n.id for n in new], self.embedder.embed([self._embed_text(n) for n in new]) if new else []))
            with self.store.batch():
                for n in part:
                    v = vecs.get(n.id)
                    self.store.upsert_note(n, v, "" if v is None else self.embedder.name_for(v))
                    self.store.set_file(n.id, *on_disk[n.id])
                    if n.cues or n.practice or n.kind == "semantic":
                        self.embed_cues(n.id)
            added += len(part) - len(old)
            changed += len(old)
        if same:
            with self.store.batch():
                for nid in same:
                    self.store.set_file(nid, *on_disk[nid])
        # not while the model loads (that is done once it is ready), nor if it could not: vectors of the
        # stand-in would take the place of good ones, and at the next start all would be made again
        if self.embedder.status in ("ready", "off"):
            self.reembed_missing()
        return {"added": added, "changed": changed, "removed": len(stale)}

    def reembed_missing(self) -> int:
        """Vectors for the notes that have none from the current model. Also brings the index into memory."""
        name, dim, done = self.embedder.name, self.embedder.dim, 0
        missing = self.store.ids_missing_vectors(name, dim)
        for i in range(0, len(missing), 64):
            texts = {n.id: self._embed_text(n) for nid in missing[i:i + 64] if (n := self.store.get_note(nid))}
            vecs = self.embedder.embed(list(texts.values())) if texts else []
            with self.lock, self.store.batch():
                for (nid, text), v in zip(texts.items(), vecs):
                    now = self.store.get_note(nid)     # it may have been changed or deleted meanwhile
                    if now and self._embed_text(now) == text:
                        self.store.set_vector(nid, v, self.embedder.name_for(v))
                        done += 1
        self.store.index(name, dim)
        self.embed_cues()
        self.store.cue_index(self.embedder.name, self.embedder.dim)
        return done

    def embed_cues(self, note_id: str | None = None) -> None:
        """Vectors for the situations that have none from the current model (of one note, or of all)."""
        keys = self.store.cues_missing_vectors(self.embedder.name, self.embedder.dim, note_id)
        for i in range(0, len(keys), 64):
            vecs = self.embedder.embed([t for _, t in keys[i:i + 64]])
            self.store.set_cue_vectors(keys[i:i + 64], vecs, self.embedder.name_for(vecs[0]))

    @staticmethod
    def _embed_text(n: Note | NoteDraft) -> str:
        # A-MEM embeds the content together with its generated keywords, tags and context
        return f"{n.title}. {n.content} {n.context} {' '.join(n.keywords)} {' '.join(n.tags)}"

    @_locked
    def save(self, n: Note, vec: np.ndarray | None = None, reembed: bool = True) -> None:
        """reembed=False: only fields the vector doesn't read changed; keep the vector."""
        n.updated = N.now_iso()
        if scrub(n):                      # every way of saving a note comes through here
            vec, reembed = None, True     # the vector was made from the text with the secret
        if vec is not None and vec.shape[0] != self.embedder.dim:
            vec = None                    # made by the stand-in embedder before the model was ready
        if vec is None and reembed:
            vec = self.embedder.embed_one(self._embed_text(n))
        self._write(n, vec)

    def _write(self, n: Note, vec: np.ndarray | None) -> None:
        """The file, then the index."""
        st = N.write_note(self.notes_dir, n).stat()
        with self.store.batch():
            self.store.upsert_note(n, vec, "" if vec is None else self.embedder.name_for(vec))
            self.store.set_file(n.id, st.st_mtime_ns, st.st_size)
        if n.cues or n.practice or n.kind == "semantic":
            self.embed_cues(n.id)

    @_locked
    def delete(self, note_id: str, into: str = "") -> bool:
        """into: the note that has absorbed it."""
        n = self.store.get_note(note_id)
        if not n:
            return False
        # remove the links other notes hold to it, in their files too
        for r in self.store.q("SELECT src FROM links WHERE dst=?", (note_id,)):
            other = self.store.get_note(r["src"])
            if other:
                other.links = [l for l in other.links if l.id != note_id]
                if N.is_playbook(other) and playbook.forget_source(other, note_id, into):
                    if not other.origin["lines"]:
                        self.delete(other.id)             # nothing it was drawn from is left
                        continue
                    self.save(other)
                else:
                    self.save(other, reembed=False)
        N.delete_note_file(self.notes_dir, note_id)
        self.store.delete_note(note_id)
        return True

    @_locked
    def reset(self) -> None:
        for _, p, _ in list(N.scan(self.notes_dir)):
            p.unlink()
        self.store.clear_notes()

    # ---------------- search primitives ----------------
    def vector_search(self, query_vec: np.ndarray, k: int = 20, exclude: set | None = None) -> list[tuple[str, float]]:
        if query_vec.shape[0] != self.embedder.dim:
            return []
        exclude = exclude or set()
        hits = self.store.index(self.embedder.name, self.embedder.dim).search(query_vec, k + len(exclude))
        return [h for h in hits if h[0] not in exclude][:k]

    def cue_search(self, query_vec: np.ndarray, k: int = 25) -> dict[str, tuple[float, str]]:
        """Notes that matter in a situation like the query: id -> (similarity, that situation), best first."""
        if query_vec.shape[0] != self.embedder.dim:
            return {}
        out: dict[str, tuple[float, str]] = {}
        for (nid, text), s in self.store.cue_index(self.embedder.name, self.embedder.dim).search(query_vec, k * 2, OWN_CUES):
            if nid not in out and len(out) < k:
                out[nid] = (s, text)
        return out

    def fitting(self, texts: list[str], project: str = "", exclude=(), habits: int = 3, choices: int = 2, howtos: int = 0,
                stricter: float = 0.0, own_choices: bool = False, books: bool = True) -> list[Recalled]:
        """Notes that matter in this situation although the words don't show it. Searched apart from the rest, for
        among hundreds of facts about a topic a preference never comes first:
          habits   how the user generally wants things done, wherever it was said
          choices  what they decided before in a similar case, in this project (without one: anywhere, if closer)
          howtos   how something is done in this project
          books    how they build this kind of thing (playbook.py), when the first text asks for a new one
        own_choices: no decision of another project, not even one that is said to hold for all work"""
        limits = self.embedder.situation_thresholds
        texts = [t for t in texts if t.strip()]
        if not limits or not texts:
            return []
        vecs = self.embedder.embed(texts)
        ix = self.store.cue_index(self.embedder.name, self.embedder.dim)
        out, seen = [], set(exclude)
        # in another alphabet this match is wrong too often (2 of 5 in Russian), so that is left to the second thought
        if books and not any(c.isalpha() and c > "\u024f" for c in texts[0][:300]) and intuition.starts_work(texts[0]) and (hit := self.book_for(vecs, BOOK_FITS, BOOK_LEAD)) and hit[0].id not in seen:
            out.append(Recalled(hit[0], hit[1], via="situation", path=[hit[0].id], cue=hit[2], fit=hit[1]))
            seen |= {hit[0].id, *hit[0].link_ids()}            # it says what these say
        for group, k, least in ((HABIT, habits, limits[0]), (CHOICE, choices, limits[1] + (0 if project else 0.12)), (HOWTO, howtos, limits[0])):
            if not k:
                continue
            best: dict[str, tuple[float, str]] = {}
            for v in vecs:
                if v.shape[0] != ix.dim:                       # the model became ready just now
                    return []
                for (nid, cue), s in ix.search(v, 120, [HABIT, PRACTISED] if group == HABIT else [group]):
                    if s >= least + stricter and s > best.get(nid, (0.0, ""))[0]:
                        best[nid] = (s, cue)
            for nid, (s, cue) in sorted(best.items(), key=lambda x: -x[1][0]):
                n = self.store.get_note(nid) if nid not in seen else None
                if not n or n.superseded_by or intuition.PERMISSION.search(f"{n.title}. {n.content}"):
                    continue
                if group != HABIT and project and self.source_of(n) not in (project, f"Troubleshooting · {project}"):
                    continue
                if own_choices and n.kind == "decision" and self.source_of(n) != project:
                    continue
                seen.add(nid)
                out.append(Recalled(n, s, via="situation", path=[nid], cue=cue, fit=s))
                k -= 1
                if not k:
                    break
        return out

    def book_for(self, vecs, least: float, lead: float = 0.0) -> tuple[Note, float, str] | None:
        """The note on how the kind of thing is built that the texts are about, with its closest situation."""
        ix = self.store.cue_index(self.embedder.name, self.embedder.dim)
        best: dict[str, tuple[float, str]] = {}
        for v in vecs:
            for (nid, cue), s in ix.search(v, 60, [BOOK]) if v.shape[0] == ix.dim else ():
                if s > best.get(nid, (0.0, ""))[0]:
                    best[nid] = (s, cue)
        top = sorted(best.items(), key=lambda x: -x[1][0])
        if not top or top[0][1][0] < least or (len(top) > 1 and top[0][1][0] - top[1][1][0] < lead):
            return None
        n = self.store.get_note(top[0][0])
        return (n, *top[0][1]) if n and not n.superseded_by else None

    def look_up(self, searches: list[str], exclude=(), k: int = 14, facts: int = 3, notes: int = 2) -> list[Recalled]:
        """Notes that answer searches somebody worded on purpose (the chat's search tool, an agent's recall). For each:
          facts   the ones with a sentence that says it. The nearest sentences are read by the re-ranker, which is
                  what tells "based in Lisbon" from other sentences on places and users
          notes   the ones about it as a whole: by meaning, words and situation"""
        searches = [s.strip()[:300] for s in dict.fromkeys(searches) if s.strip()][:6]
        if not searches or not self.store.has_notes():
            return []
        ix = self.store.cue_index(self.embedder.name, self.embedder.dim)
        gone, lists = set(exclude), []

        def current(ids, most: int) -> list[Note]:
            out = []
            for i in ids:
                if len(out) >= most:
                    break
                if i not in gone and (n := self.store.get_note(i)) and not n.superseded_by:
                    out.append(n)
            return out

        for text in searches:
            v = self.embedder.embed_query(text)
            if v.shape[0] != ix.dim:
                return []                                      # the model became ready just now
            line: dict[str, tuple[str, float]] = {}            # note -> its sentence closest to the search
            for (nid, s), sim in ix.search(v, LOOK_POOL * 4, [FACT]) if facts else []:
                line.setdefault(nid, (s, sim))
            pool = current(line, LOOK_POOL)
            rel = self.reranker.scores(text, [line[n.id][0][:LOOK_CHARS] for n in pool]) if self.reranker is not None and self.reranker.ready else None
            said = [Recalled(n, line[n.id][1] if rel is None else rel[i], vector=line[n.id][1], via="search", path=[n.id],
                             relevance=None if rel is None else rel[i], cue=text) for i, n in enumerate(pool)]
            rank: dict[str, float] = {}
            for ids in ([i for i, _ in self.vector_search(v, 12)], [i for i, _ in self.store.fts(text, 8)], list(self.cue_search(v, 8))) if notes else ():
                for i, nid in enumerate(ids):
                    rank[nid] = rank.get(nid, 0.0) + 1 / (4 + i)
            best = max(rank.values(), default=1.0)
            whole = [Recalled(n, 0.5 * rank[n.id] / best, via="search", path=[n.id], cue=text) for n in current(sorted(rank, key=rank.get, reverse=True), notes)]
            if notes and HOW_WE.search(text) and (hit := self.book_for([v], 0.0)) and hit[0].id not in gone:
                whole = [Recalled(hit[0], 1.0, via="search", path=[hit[0].id], cue=text), *(r for r in whole if r.note.id != hit[0].id)][:notes]
                said, pool = [], []                            # asked by name: it goes first
                lists.append(whole)
                continue
            lists.append(sorted(said, key=lambda r: -r.score)[:facts] + whole)
        found: dict[str, Recalled] = {}
        for i in range(facts + notes):                         # the best of every search first
            for r in (x[i] for x in lists if i < len(x)):
                found.setdefault(r.note.id, r)
        return list(found.values())[:k]

    def neighbours(self, text: str, k: int, exclude: set | None = None) -> list[tuple[Note, float]]:
        qv = self.embedder.embed_one(text)
        out = []
        for nid, s in self.vector_search(qv, k * 2, exclude):
            n = self.store.get_note(nid)
            if n and not n.superseded_by:
                out.append((n, s))
            if len(out) >= k:
                break
        return out

    def link_threshold(self) -> float:
        return self.embedder.link_threshold

    # ---------------- recall ----------------
    def recall(self, query: str, k: int, hops: int, half_life_days: float, reinforce: bool = True,
               rerank: bool = True, exclude: set[str] | None = None, budget: float | None = None) -> list[Recalled]:
        """exclude: notes to leave out (the session already has them). budget: seconds the re-ranker may take."""
        if k <= 0 or not query.strip() or not self.store.has_notes():
            return []
        now = time.time()
        qv = self.embedder.embed_query(query)
        vec_hits = self.vector_search(qv, 25)
        kw_hits = self.store.fts(query, 25)
        vmap = dict(vec_hits)
        kmap = dict(kw_hits)
        kmax = max(kmap.values()) if kmap else 1.0
        cues = self.cue_search(qv)

        # reciprocal-rank fusion of the two cue lists, scaled by how good each hit is
        rrf: dict[str, float] = {}
        floor = self.link_threshold() * 0.6
        for rank, (nid, s) in enumerate(vec_hits):
            if s >= floor:
                rrf[nid] = rrf.get(nid, 0) + (1 / (10 + rank)) * (0.5 + s)
        for rank, (nid, s) in enumerate(kw_hits):
            rrf[nid] = rrf.get(nid, 0) + (1 / (10 + rank)) * (0.5 + s / (kmax or 1))
        for rank, (nid, (s, _)) in enumerate(cues.items()):
            if s >= floor:
                rrf[nid] = rrf.get(nid, 0) + (1 / (10 + rank)) * (0.5 + s)
        if not rrf:
            return []
        top = max(rrf.values())
        activation = {nid: v / top for nid, v in rrf.items()}
        via = {nid: ("cue", [nid]) for nid in activation}

        # spreading activation along links (both directions), decaying each hop
        frontier = dict(sorted(activation.items(), key=lambda x: -x[1])[: max(k, 6)])
        for _ in range(hops):
            nxt: dict[str, float] = {}
            paths: dict[str, list[str]] = {}
            for nid, a in frontier.items():
                for l in self.store.links_of(nid):
                    other = l["dst"] if l["src"] == nid else l["src"]
                    spread = a * 0.5 * min(float(l["weight"] or 1.0), 2.0) * (SIMILAR_LINK if l["made_by"] == "similar" else 1.0)
                    if spread < 0.05 or spread <= activation.get(other, 0) or spread <= nxt.get(other, 0):
                        continue
                    nxt[other] = spread
                    paths[other] = via[nid][1] + [other]
            for nid, a in nxt.items():
                activation[nid] = a
                via[nid] = ("link", paths[nid])
            frontier = nxt
            if not frontier:
                break

        # weight by strength (forgetting curve); superseded notes are kept but rank low
        results: list[Recalled] = []
        for nid, a in activation.items():
            n = self.store.get_note(nid) if not exclude or nid not in exclude else None
            if not n:
                continue
            st = effective_strength(n, half_life_days, now)
            score = a * (0.55 + 0.45 * min(st, 2.0))     # faded 0.55x, fresh 1x, well-used up to 1.45x
            if n.superseded_by:
                score *= 0.35
            fit, cue = cues.get(nid, (0.0, ""))
            results.append(Recalled(n, score, vmap.get(nid, 0.0), kmap.get(nid, 0.0) / (kmax or 1),
                                    via[nid][0], via[nid][1], st, cue=cue if fit >= floor else "", fit=fit))
        results.sort(key=lambda r: -r.score)
        if rerank and self.reranker is not None and self.reranker.ready and results:
            results = self._rerank(query, results, k, budget)
        results = [r for r in results if r.score >= MIN_RECALL_SCORE][:k]

        if reinforce and results:
            self._reinforce(results)
        return results

    def _rerank(self, query: str, results: list[Recalled], k: int, budget: float | None = None) -> list[Recalled]:
        """Re-score the best candidates with the cross-encoder, blended with how they were found."""
        # the cross-encoder reads every pair in full, so its cost grows with the pool and the note length:
        # a fixed pool and the start of each note (where its point is) keep a hook call near half a second
        pool = results[: max(k, self.reranker.pool)]
        # with the situation it fits: "leave space between boxes" says nothing about a dashboard by itself
        rel = self.reranker.scores(query, [f"{r.cue + ': ' if r.cue else ''}{r.note.title}. {r.note.content}"[:RERANK_CHARS] for r in pool], budget)
        if not rel:
            return results
        top = max(r.score for r in pool) or 1.0
        for r, x in zip(pool, rel):
            r.relevance = x
            r.score = RERANK_WEIGHT * x + (1 - RERANK_WEIGHT) * (r.score / top)
        return sorted(pool, key=lambda r: -r.score)

    def _reinforce(self, results: list[Recalled]) -> None:
        """Using a memory strengthens it; notes recalled together strengthen their link."""
        self.strengthen([r.note.id for r in results], together=True)

    @_locked
    def strengthen(self, ids: list[str], together: bool = False) -> None:
        ts = N.now_iso()
        with self.store.batch():
            self._strengthen(ids, together, ts)

    def _strengthen(self, ids: list[str], together: bool, ts: str) -> None:
        for i in ids:
            n = self.store.get_note(i)
            if not n:
                continue
            n.strength = min(3.0, effective_strength(n, 1e9) + 0.15)
            n.access_count += 1
            n.last_accessed = ts
            for l in n.links if together else []:
                if l.id in ids:
                    l.weight = min(3.0, l.weight + 0.1)
            scrub(n)
            self._write(n, None)                                  # keeps the stored vector

    @_locked
    def weaken(self, note_id: str, why: str = "") -> bool:
        """A reflection found that this note misled: it comes up less, and its history says why."""
        n = self.store.get_note(note_id)
        if not n:
            return False
        n.strength = max(0.2, n.strength * 0.7)
        n.history.append({"at": N.now_iso(), "what": "judged misleading in a reflection" + (f": {why}" if why else "")})
        self.save(n, reembed=False)
        return True

    # ---------------- memorize ----------------
    async def memorize(self, llm, user: str, assistant: str, chat_id: str, model: str,
                       link_k: int, evolution: bool, known: list[Note], wish: str = "") -> tuple[list[dict], Usage]:
        """Write the exchange into long-term memory. Returns events for the UI, and token usage.
        wish: how the user wants to be helped, learned from this message already (adapt.py). It is kept in that one
        place: as a note beside it, it would outlive an undo, and hold elsewhere before it should."""
        usage = Usage()
        if SMALL_TALK.match(user):
            return [], usage                  # "thanks", "ok": nothing to remember, so no model call
        if wish:
            known = [*known, Note(id="rule", content=f"{wish} (Kept as a rule already: write no note that says how the user wants to be answered or helped.)",
                                  title="How the user wants to be helped", kind="rule")]
        drafts, u = await llm.extract_notes(redact(user), redact(assistant), known, model)
        usage.add(u)
        drafts = [d for d in drafts if d.content.strip() and not d.about_gap]
        if wish and drafts:
            w, *vs = self.embedder.embed([wish, *(f"{d.title}. {d.content}" for d in drafts)])
            cos = lambda v: float(np.dot(v, w) / max(np.linalg.norm(v) * np.linalg.norm(w), 1e-9))
            drafts = [d for d, v in zip(drafts, vs) if d.kind == "decision" and not d.lasting or cos(v) < WISH_SAME]
        events, u = await self._add_drafts(llm, drafts, chat_id, model, link_k, evolution)
        usage.add(u)
        return events, usage

    async def _add_drafts(self, llm, drafts: list[NoteDraft], chat_id: str, model: str, link_k: int, evolution: bool,
                          origin: dict | None = None) -> tuple[list[dict], Usage]:
        """One call decides for all the notes of a message; a single note keeps the simpler question."""
        events: list[dict] = []
        usage = Usage()
        if len(drafts) < 2 or getattr(llm, "mode", "") == "demo":
            for d in drafts:
                ev, u = await self._add_draft(llm, d, chat_id, model, link_k, evolution, origin)
                usage.add(u)
                events += ev
            return events, usage
        vecs = self.embedder.embed([self._embed_text(d) for d in drafts])
        cands = [self.candidates(v, link_k) for v in vecs]
        decisions, siblings, u = await batch_links(llm, model, drafts, cands)
        usage.add(u)
        made: dict[int, str] = {}
        created: dict[int, dict] = {}
        for i, (d, v, c) in enumerate(zip(drafts, vecs, cands)):
            for ev in self.apply_draft(d, v, c, decisions.get(i), chat_id, evolution, origin=origin):
                events.append(ev)
                if ev["type"] == "created":
                    made[i], created[i] = ev["id"], ev
        why = {(i, j): w for i, j, w in siblings}
        for i, j in self.link_siblings(siblings, made):
            for a, b in ((i, j), (j, i)):
                created[a]["links"].append({"id": made[b], "title": created[b]["title"], "why": why[(i, j)][:200]})
        return events, usage

    @_locked
    def link_siblings(self, siblings: list[tuple[int, int, str]], made: dict[int, str]) -> list[tuple[int, int]]:
        """Link notes written together. siblings: (draft, draft, why); made: draft -> the note it became."""
        out = []
        for i, j, why in siblings:
            if i == j or i not in made or j not in made:
                continue
            a, b = self.store.get_note(made[i]), self.store.get_note(made[j])
            if a and b and a.add_link(b.id, why[:200]):
                b.add_link(a.id, why[:200])
                self.save(a, reembed=False)
                self.save(b, reembed=False)
                out.append((i, j))
        return out

    def candidates(self, vec: np.ndarray, link_k: int) -> list[tuple[Note, float]]:
        """The existing notes a new note might link to, merge into or replace: its nearest neighbours."""
        cands: list[tuple[Note, float]] = []
        if link_k > 0:
            for nid, s in self.vector_search(vec, link_k * 2):
                n = self.store.get_note(nid)
                if n and not n.superseded_by and not N.is_playbook(n):
                    cands.append((n, s))
                if len(cands) >= link_k:
                    break
        return cands

    async def _add_draft(self, llm, d: NoteDraft, chat_id: str, model: str, link_k: int, evolution: bool,
                         origin: dict | None = None):
        usage = Usage()
        vec = self.embedder.embed_one(self._embed_text(d))
        cands = self.candidates(vec, link_k)
        decision: LinkDecision | None = None
        if cands:
            if getattr(llm, "mode", "") == "demo":
                decision, u = await llm.decide_links(d, cands, model, threshold=self.link_threshold())
            else:
                decision, u = await llm.decide_links(d, cands, model)
            usage.add(u)
        return self.apply_draft(d, vec, cands, decision, chat_id, evolution, origin=origin), usage

    @_locked
    def apply_draft(self, d: NoteDraft, vec: np.ndarray, cands: list[tuple[Note, float]],
                    decision: LinkDecision | None, chat_id: str, evolution: bool,
                    created: str | None = None, origin: dict | None = None) -> list[dict]:
        """Carry out a link decision for a new note: add it (with links), merge, supersede or skip."""
        events: list[dict] = []
        if scrub(d):
            vec = self.embedder.embed_one(self._embed_text(d))
        if decision:
            decision.merged_content = redact(decision.merged_content)
        # read the candidates again: a decision applied just before may have changed or removed one,
        # and saving an old copy would undo it
        cands = [(fresh, s) for c, s in cands if (fresh := self.store.get_note(c.id))]
        cand_ids = {c.id: c for c, _ in cands}

        if decision and decision.action == "skip":
            events.append({"type": "skipped", "title": d.title, "content": d.content})
            return events

        # the wording of a rule changes only through the user or a change they are shown (adapt.py, reflect.py)
        if decision and decision.target_id in cand_ids and cand_ids[decision.target_id].kind == "rule":
            t = cand_ids[decision.target_id]
            if decision.action == "merge":
                t.strength, t.last_accessed = min(3.0, t.strength + 0.2), N.now_iso()
                self.save(t, reembed=False)
                return [{"type": "merged", "id": t.id, "title": t.title, "content": d.content}]
            if decision.action == "supersede":
                decision.action = "add"

        if decision and decision.action == "merge" and decision.target_id in cand_ids:
            t = cand_ids[decision.target_id]
            if decision.merged_content.strip() and decision.merged_content.strip() != t.content.strip():
                t.history.append({"at": N.now_iso(), "what": f"merged: {d.content[:200]}", "before": t.content})
                t.content = decision.merged_content.strip()
            t.keywords = list(dict.fromkeys(t.keywords + d.keywords))[:10]
            t.tags = list(dict.fromkeys(t.tags + d.tags))[:6]
            if d.cues:
                t.cues = N.clean_cues((t.cues or []) + d.cues)
            t.lasting = t.lasting or d.lasting
            t.strength = min(3.0, t.strength + 0.2)
            t.last_accessed = N.now_iso()
            self.save(t)
            events.append({"type": "merged", "id": t.id, "title": t.title, "content": d.content})
            return events

        origin = dict(origin or {})
        n = Note(id=self.fresh_id(), content=d.content.strip(), title=d.title.strip()[:120].rstrip(" ,;:-") or d.content[:60],
                 kind=d.kind, keywords=[k for k in d.keywords if k][:10], tags=[t for t in d.tags if t][:6],
                 context=d.context.strip(), importance=float(min(max(d.importance, 0.0), 1.0)),
                 source_chat=chat_id, origin=origin, lasting=d.lasting,
                 cues=None if d.cues is None else N.clean_cues([redact(c) for c in d.cues]))
        if created:                       # an imported note keeps the date it was said
            n.created = n.last_accessed = created
        links = []
        if decision:
            for l in decision.links:
                if l.id in cand_ids and n.add_link(l.id, l.why[:200]):
                    links.append({"id": l.id, "title": cand_ids[l.id].title, "why": l.why[:200]})
        superseded = None
        if decision and decision.action == "supersede" and decision.target_id in cand_ids:
            superseded = cand_ids[decision.target_id]
            n.add_link(superseded.id, "replaces an older fact")
        self.save(n, vec)
        events.append({"type": "created", "id": n.id, "title": n.title, "content": n.content, "kind": n.kind,
                       "keywords": n.keywords, "tags": n.tags, "links": links})

        # links go both ways in the files, so either note shows the other
        for l in links:
            other = cand_ids[l["id"]]
            if other.add_link(n.id, l["why"]):
                if not (evolution and decision and any(e.id == other.id for e in decision.evolve)):
                    self.save(other)
        if superseded:
            superseded.superseded_by = n.id
            superseded.valid_until = n.created        # the newer fact was said then (imports: their date)
            superseded.history.append({"at": N.now_iso(), "what": f"superseded by {n.id}"})
            superseded.add_link(n.id, "replaced by a newer fact")
            self.save(superseded)
            events.append({"type": "superseded", "id": superseded.id, "title": superseded.title, "by": n.id})

        if evolution and decision:
            for e in decision.evolve:
                o = cand_ids.get(e.id)
                if not o or o.id not in n.link_ids():
                    continue
                before = {"context": o.context, "tags": list(o.tags)}
                changed = False
                if e.context.strip() and e.context.strip() != o.context:
                    o.context = e.context.strip()[:500]
                    changed = True
                if e.tags and [t for t in e.tags if t] != o.tags:
                    o.tags = list(dict.fromkeys(t for t in e.tags if t))[:6]
                    changed = True
                if changed:
                    o.history.append({"at": N.now_iso(), "what": f"evolved after {n.id}"})
                self.save(o)
                if changed:
                    events.append({"type": "evolved", "id": o.id, "title": o.title, "before": before,
                                   "after": {"context": o.context, "tags": o.tags}, "because": n.id})
        return events

    async def add_manual(self, llm, text: str, model: str, link_k: int, evolution: bool, kind: str | None = None,
                         origin: dict | None = None):
        """A note typed in by hand (or saved by an agent: origin says which): same construction,
        linking and evolution as any other."""
        text = redact(text)
        drafts, usage = await llm.extract_notes(text, "", [], model)
        if not drafts:
            from .llm import demo_keywords, demo_tags
            drafts = [NoteDraft(title=" ".join(text.split()[:8]), content=text.strip(), kind=kind or "semantic",
                                keywords=demo_keywords(text), tags=demo_tags(text), context="Added by hand.",
                                importance=0.6)]
        if kind in N.KINDS:
            for d in drafts:
                d.kind = kind
        events, u = await self._add_drafts(llm, drafts, "manual", model, link_k, evolution, origin)
        usage.add(u)
        return events, usage

    # ---------------- sleep: consolidation and forgetting ----------------
    def consolidate(self, half_life_days: float) -> dict:
        """What sleep does: merge near-duplicates, link close notes, let faded notes go quiet.

        Only notes that are new or changed since the last sleep are compared, each with its nearest
        neighbours: two notes that were compared before would give the same answer again. Comparing
        does not stop anything else; only the changes themselves take the lock, one at a time."""
        merged, linked = [], []
        dup_t, link_t = self.embedder.dup_threshold, self.link_threshold() + 0.15
        ix = self.store.index(self.embedder.name, self.embedder.dim)
        live = set(self.store.q_ids("SELECT id FROM notes WHERE superseded_by='' OR superseded_by IS NULL"))
        self.store.touched.clear()
        new = [i for i in self.store.q_ids("SELECT id FROM notes WHERE id NOT IN (SELECT id FROM compared) ORDER BY rowid")
               if i in live and i in ix]
        pairs: dict[tuple[str, str], float] = {}
        for a, found in ix.near(new, link_t, NEAR_MAX):
            for b, sim in found:
                if b in live:
                    pairs.setdefault((a, b) if a < b else (b, a), sim)
        order = sorted(pairs.items(), key=lambda x: (-x[1], x[0]))
        gone: dict[str, str] = {}                      # merged away -> the note it is in now
        for (a, b), sim in order:
            if sim < dup_t:
                break
            if a not in gone and b not in gone and (r := self._merge(a, b)):
                merged.append(r)
                gone[r["dropped"]] = r["kept"]

        # links, all of a note's at once: it is written one time, however many it gets
        have: dict[str, int] = {}
        add: dict[str, list[str]] = {}
        for (a, b), sim in order:
            if sim >= dup_t or a in gone or b in gone:
                continue
            for i in (a, b):
                if i not in have:
                    have[i] = self.store.q("SELECT count(*) n FROM links WHERE src=?", (i,))[0]["n"]
            if max(have[a], have[b]) >= SIMILAR_MAX or self.store.q("SELECT 1 FROM links WHERE src=? AND dst=?", (a, b)):
                continue
            have[a] += 1
            have[b] += 1
            add.setdefault(a, []).append(b)
            add.setdefault(b, []).append(a)
            linked.append({"a": a, "b": b})
        for i, others in add.items():
            with self.lock:
                n = self.store.get_note(i)
                if n and any([n.add_link(o, "found close during sleep") for o in others if self.store.titles([o])]):
                    self.save(n, reembed=False)        # only links changed: the stored vector still fits
        titles = self.store.titles(add)
        for l in linked:
            l["a_title"], l["b_title"] = titles.get(l["a"], ""), titles.get(l["b"], "")

        with self.lock, self.store.batch():            # a note changed since the start is compared next time
            for i in new:
                if i not in gone and i not in self.store.touched:
                    self.store.x("INSERT OR IGNORE INTO compared VALUES(?)", (i,))
        faded = self.store.q(f"SELECT id, title FROM notes WHERE {strength_sql()} < 0.1", (half_life_days,))
        # the counts are complete; the lists are for reading, so they stop somewhere
        return {"merged": merged[:LIST_MAX], "linked": linked[:LIST_MAX], "faded": [dict(r) for r in faded[:LIST_MAX]],
                "counts": {"merged": len(merged), "linked": len(linked), "faded": len(faded), "compared": len(new)}}

    @_locked
    def _merge(self, aid: str, bid: str) -> dict | None:
        # read now: earlier merges in this sleep have changed notes
        a, b = self.store.get_note(aid), self.store.get_note(bid)
        if not a or not b or a.superseded_by or b.superseded_by or N.is_playbook(a) or N.is_playbook(b):
            return None
        # a rule stays a rule: sessions start with it. Two that hold in different places are not the same
        rule = [n.kind == "rule" for n in (a, b)]
        if all(rule) and a.scope != b.scope:
            return None
        keep, drop = (a, b) if (rule[0], a.strength) >= (rule[1], b.strength) else (b, a)
        if drop.cues:
            keep.cues = N.clean_cues((keep.cues or []) + drop.cues)
        keep.practice = list(dict.fromkeys(keep.practice + drop.practice))[:N.PRACTICE_MAX]
        keep.strength = min(3.0, keep.strength + drop.strength * 0.5)
        keep.keywords = list(dict.fromkeys(keep.keywords + drop.keywords))[:10]
        keep.tags = list(dict.fromkeys(keep.tags + drop.tags))[:6]
        there = self.store.titles([l.id for l in drop.links])
        for l in drop.links:
            if l.id != keep.id and l.id in there:
                keep.add_link(l.id, l.why)
        keep.links = [l for l in keep.links if l.id != drop.id]
        keep.history.append({"at": N.now_iso(), "what": f"absorbed duplicate {drop.id} during sleep", "before": drop.content})
        self.save(keep)
        self.delete(drop.id, into=keep.id)
        return {"kept": keep.id, "dropped": drop.id, "title": keep.title}

    # ---------------- views ----------------
    def note_view(self, n: Note, half_life_days: float) -> dict:
        d = n.to_dict()
        d["effective_strength"] = round(effective_strength(n, half_life_days), 3)
        d["path"] = str(N.note_path(self.notes_dir, n.id))
        d["replaced_on"] = self.replaced_on(n)
        return d

    def replaced_on(self, n: Note) -> str:
        """When a superseded note stopped being true: its valid_until, or (older notes) the date
        of the note that replaced it."""
        if not n.superseded_by:
            return ""
        if n.valid_until:
            return n.valid_until
        newer = self.store.get_note(n.superseded_by)
        return newer.created if newer else ""

    source_of = staticmethod(N.source_of)

    def list_notes(self, half_life_days: float, q: str = "", kind: str = "", sort: str = "recent", superseded: bool = True,
                   limit: int = 60, offset: int = 0) -> tuple[list[Note], int]:
        """One page of notes, and how many match in all."""
        where, args = ["1"], []
        if q.strip():
            ids = [i for i, _ in self.store.fts(q, 500)]
            where.append(f"(id IN ({','.join('?' * len(ids))}) OR has_text(?, content, title, tags_text(tags)))")
            args += [*ids, q.lower()]
        if kind in N.KINDS:
            where.append("kind=?")
            args.append(kind)
        if not superseded:
            where.append("superseded_by=''")
        w = " AND ".join(where)
        by = {"recent": "created DESC", "strength": f"{strength_sql()} DESC", "accessed": "last_accessed DESC", "title": "title COLLATE NOCASE",
              "match": "has_text(?, title) DESC, has_text(?, tags_text(tags)) DESC, created DESC",      # q in the title first
              "links": "(SELECT count(*) FROM links WHERE src=notes.id) DESC"}.get(sort, "created DESC")
        rows = self.store.q(f"SELECT data FROM notes WHERE {w} ORDER BY {by}, id LIMIT ? OFFSET ?",
                            (*args, *{"strength": [half_life_days], "match": [q.lower()] * 2}.get(sort, []), limit, offset))
        total = self.store.q(f"SELECT count(*) n FROM notes WHERE {w}", args)[0]["n"]
        return [Note.from_dict(json.loads(r["data"])) for r in rows], total

    def graph(self, half_life_days: float, limit: int = 1500, source: str = "", around: str = "") -> dict:
        """Notes and links to draw. More than `limit` notes cannot be read on a screen or laid out in time,
        so of a larger memory it is the best linked and strongest ones; `around` a note: it and what is near it."""
        total = self.store.note_count()
        if around:
            ids, edge = [around], [around]
            for _ in range(2):
                nxt = dict.fromkeys(o for i in edge for r in self.store.links_of(i) for o in (r["src"], r["dst"]))
                have = set(ids)
                edge = [i for i in nxt if i not in have][: max(0, limit - len(ids))]
                ids += edge
        else:
            w, args = ("WHERE source=?", [source]) if source else ("", [])
            # the inner strength: 0..3; a note with 10 links counts about 3 times one with none
            ids = self.store.q_ids(
                f"SELECT id FROM notes LEFT JOIN (SELECT src, count(*) n FROM links GROUP BY src) d ON d.src=notes.id {w} "
                f"ORDER BY {strength_sql()} * (1 + ln(1 + coalesce(d.n, 0))) * (CASE WHEN superseded_by='' THEN 1 ELSE 0.35 END) DESC, id LIMIT ?",
                (*args, half_life_days, limit))
        nodes, edges, seen, known = [], [], set(), set(ids)
        for i in range(0, len(ids), 500):
            part = ids[i:i + 500]
            marks = ",".join("?" * len(part))
            for r in self.store.q(f"SELECT id, title, kind, tags, superseded_by, created, access_count, source, {strength_sql()} s "
                                  f"FROM notes WHERE id IN ({marks})", (half_life_days, *part)):
                nodes.append({"id": r["id"], "title": r["title"], "kind": r["kind"], "tags": json.loads(r["tags"] or "[]"),
                              "strength": round(r["s"], 3), "superseded": bool(r["superseded_by"]), "created": r["created"],
                              "access_count": r["access_count"], "source": r["source"]})
            for r in self.store.q(f"SELECT src, dst, why, weight, made_by FROM links WHERE src IN ({marks})", part):
                key = tuple(sorted((r["src"], r["dst"])))
                if r["dst"] not in known or key in seen:
                    continue
                seen.add(key)
                edges.append({"source": r["src"], "target": r["dst"], "why": r["why"], "weight": round(float(r["weight"] or 1), 2),
                              "by": r["made_by"] or "model"})
        sources = [[r["source"], r["n"]] for r in self.store.q("SELECT source, count(*) n FROM notes GROUP BY source ORDER BY n DESC")]
        return {"nodes": nodes, "edges": edges, "total": total, "sources": sources}
