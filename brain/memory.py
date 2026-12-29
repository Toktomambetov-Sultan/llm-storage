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
import math
import re
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import notes as N
from .embed import Embedder
from .linking import batch_links
from .llm import LinkDecision, NoteDraft, Usage
from .notes import Note
from .redact import redact, scrub
from .store import Store


MIN_RECALL_SCORE = 0.12
SIMILAR_LINK = 0.5        # activation a link made only because two notes are close passes on, next to a reasoned one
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
    via: str = "cue"            # cue | link
    path: list[str] = field(default_factory=list)
    strength: float = 1.0
    relevance: float | None = None    # the re-ranker's 0..1 judgement of how well it answers the query

    def to_dict(self) -> dict:
        return {
            "id": self.note.id, "title": self.note.title, "content": self.note.content,
            "kind": self.note.kind, "tags": self.note.tags, "keywords": self.note.keywords,
            "created": self.note.created, "score": round(self.score, 4), "vector": round(self.vector, 4),
            "keyword": round(self.keyword, 4), "via": self.via, "path": self.path,
            "strength": round(self.strength, 3),
            "relevance": None if self.relevance is None else round(self.relevance, 3),
        }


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
    @_locked
    def reindex(self) -> dict:
        """Rebuild the SQLite index from the markdown files (the source of truth)."""
        self.store.clear_notes()
        notes = list(N.iter_notes(self.notes_dir))
        errors = list(N.iter_notes.last_errors)
        known = {n.id for n in notes}
        vecs = self.embedder.embed([self._embed_text(n) for n in notes]) if notes else []
        for n, v in zip(notes, vecs):
            n.links = [l for l in n.links if l.id in known]      # drop links to deleted notes
            self.store.upsert_note(n, v, self.embedder.name_for(v))
        return {"notes": len(notes), "errors": errors, "embedder": self.embedder.name}

    @_locked
    def sync(self) -> dict:
        """Index changes made to the folder outside the app, and embed with the current model."""
        on_disk = {p.stem for p in self.notes_dir.glob("n-*.md")}
        indexed = {r["id"] for r in self.store.q("SELECT id FROM notes")}
        stale = indexed - on_disk
        for nid in stale:
            self.store.delete_note(nid)
        added = 0
        for nid in sorted(on_disk - indexed):
            try:
                n = N.read_note(self.notes_dir, nid)
            except Exception:  # noqa: BLE001
                continue
            v = self.embedder.embed_one(self._embed_text(n))
            self.store.upsert_note(n, v, self.embedder.name_for(v))
            added += 1
        self.reembed_missing()
        return {"added": added, "removed": len(stale)}

    def reembed_missing(self) -> int:
        missing = self.store.ids_missing_vectors(self.embedder.name, self.embedder.dim)
        if not missing:
            return 0
        notes = [self.store.get_note(i) for i in missing]
        notes = [n for n in notes if n]
        vecs = self.embedder.embed([self._embed_text(n) for n in notes])
        for n, v in zip(notes, vecs):
            self.store.upsert_note(n, v, self.embedder.name_for(v))
        return len(notes)

    @staticmethod
    def _embed_text(n: Note | NoteDraft) -> str:
        # A-MEM embeds the content together with its generated keywords, tags and context
        return f"{n.title}. {n.content} {n.context} {' '.join(n.keywords)} {' '.join(n.tags)}"

    @_locked
    def save(self, n: Note, vec: np.ndarray | None = None, reembed: bool = True) -> None:
        """reembed=False: only fields the vector doesn't read changed (review state); keep the vector."""
        n.updated = N.now_iso()
        if scrub(n):                      # every way of saving a note comes through here
            vec, reembed = None, True     # the vector was made from the text with the secret
        N.write_note(self.notes_dir, n)
        if vec is not None and vec.shape[0] != self.embedder.dim:
            vec = None                    # made by the stand-in embedder before the model was ready
        if vec is None and not reembed:
            self.store.upsert_note(n, None, "")
            return
        if vec is None:
            vec = self.embedder.embed_one(self._embed_text(n))
        self.store.upsert_note(n, vec, self.embedder.name_for(vec))

    @_locked
    def delete(self, note_id: str) -> bool:
        n = self.store.get_note(note_id)
        if not n:
            return False
        # remove the links other notes hold to it, in their files too
        for r in self.store.q("SELECT src FROM links WHERE dst=?", (note_id,)):
            other = self.store.get_note(r["src"])
            if other:
                other.links = [l for l in other.links if l.id != note_id]
                self.save(other)
        N.delete_note_file(self.notes_dir, note_id)
        self.store.delete_note(note_id)
        return True

    @_locked
    def reset(self) -> None:
        for p in self.notes_dir.glob("n-*.md"):
            p.unlink()
        self.store.clear_notes()

    # ---------------- search primitives ----------------
    def vector_search(self, query_vec: np.ndarray, k: int = 20, exclude: set | None = None) -> list[tuple[str, float]]:
        ids, mat = self.store.vectors(self.embedder.name, self.embedder.dim)
        if not ids or mat.shape[1] != query_vec.shape[0]:
            return []
        sims = mat @ query_vec
        order = np.argsort(-sims)
        out = []
        for i in order:
            if exclude and ids[i] in exclude:
                continue
            out.append((ids[i], float(sims[i])))
            if len(out) >= k:
                break
        return out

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
        if k <= 0 or not query.strip() or self.store.note_count() == 0:
            return []
        now = time.time()
        qv = self.embedder.embed_query(query)
        vec_hits = self.vector_search(qv, 25)
        kw_hits = self.store.fts(query, 25)
        vmap = dict(vec_hits)
        kmap = dict(kw_hits)
        kmax = max(kmap.values()) if kmap else 1.0

        # reciprocal-rank fusion of the two cue lists, scaled by how good each hit is
        rrf: dict[str, float] = {}
        floor = self.link_threshold() * 0.6
        for rank, (nid, s) in enumerate(vec_hits):
            if s >= floor:
                rrf[nid] = rrf.get(nid, 0) + (1 / (10 + rank)) * (0.5 + s)
        for rank, (nid, s) in enumerate(kw_hits):
            rrf[nid] = rrf.get(nid, 0) + (1 / (10 + rank)) * (0.5 + s / (kmax or 1))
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
            results.append(Recalled(n, score, vmap.get(nid, 0.0), kmap.get(nid, 0.0) / (kmax or 1),
                                    via[nid][0], via[nid][1], st))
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
        rel = self.reranker.scores(query, [f"{r.note.title}. {r.note.content}"[:RERANK_CHARS] for r in pool], budget)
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
            N.write_note(self.notes_dir, n)
            self.store.upsert_note(n, None, self.embedder.name)   # keeps the stored vector

    # ---------------- memorize ----------------
    async def memorize(self, llm, user: str, assistant: str, chat_id: str, model: str,
                       link_k: int, evolution: bool, known: list[Note]) -> tuple[list[dict], Usage]:
        """Write the exchange into long-term memory. Returns events for the UI, and token usage."""
        usage = Usage()
        if SMALL_TALK.match(user):
            return [], usage                  # "thanks", "ok": nothing to remember, so no model call
        drafts, u = await llm.extract_notes(redact(user), redact(assistant), known, model)
        usage.add(u)
        events, u = await self._add_drafts(llm, [d for d in drafts if d.content.strip()], chat_id, model, link_k, evolution)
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
                if n and not n.superseded_by:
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

        if decision and decision.action == "merge" and decision.target_id in cand_ids:
            t = cand_ids[decision.target_id]
            if decision.merged_content.strip() and decision.merged_content.strip() != t.content.strip():
                t.history.append({"at": N.now_iso(), "what": f"merged: {d.content[:200]}", "before": t.content})
                t.content = decision.merged_content.strip()
            t.keywords = list(dict.fromkeys(t.keywords + d.keywords))[:10]
            t.tags = list(dict.fromkeys(t.tags + d.tags))[:6]
            t.strength = min(3.0, t.strength + 0.2)
            t.last_accessed = N.now_iso()
            self.save(t)
            events.append({"type": "merged", "id": t.id, "title": t.title, "content": d.content})
            return events

        origin = dict(origin or {})
        review = origin.pop("review", "")
        n = Note(id=N.new_id(), content=d.content.strip(), title=d.title.strip()[:120].rstrip(" ,;:-") or d.content[:60],
                 kind=d.kind, keywords=[k for k in d.keywords if k][:10], tags=[t for t in d.tags if t][:6],
                 context=d.context.strip(), importance=float(min(max(d.importance, 0.0), 1.0)),
                 source_chat=chat_id, origin=origin, review=review)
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
    @_locked
    def consolidate(self, half_life_days: float) -> dict:
        """What sleep does: merge near-duplicates, link close notes, let faded notes go quiet."""
        notes = [n for n in self.store.all_notes() if not n.superseded_by]
        merged, linked, faded = [], [], []
        ids, mat = self.store.vectors(self.embedder.name, self.embedder.dim)
        idx = {nid: i for i, nid in enumerate(ids)}
        dup_t = self.embedder.dup_threshold
        link_t = self.link_threshold() + 0.15
        gone: set[str] = set()
        order = [n.id for n in notes if n.id in idx]
        for i, aid in enumerate(order):
            if aid in gone:
                continue
            for bid in order[i + 1:]:
                if bid in gone or aid in gone:
                    continue
                sim = float(mat[idx[aid]] @ mat[idx[bid]])
                if sim < link_t:
                    continue
                # read both again: earlier merges and links in this sleep have changed notes
                a, b = self.store.get_note(aid), self.store.get_note(bid)
                if not a or not b:
                    continue
                if sim >= dup_t:
                    keep, drop = (a, b) if a.strength >= b.strength else (b, a)
                    keep.strength = min(3.0, keep.strength + drop.strength * 0.5)
                    keep.keywords = list(dict.fromkeys(keep.keywords + drop.keywords))[:10]
                    keep.tags = list(dict.fromkeys(keep.tags + drop.tags))[:6]
                    for l in drop.links:
                        if l.id != keep.id and l.id not in gone:
                            keep.add_link(l.id, l.why)
                    keep.links = [l for l in keep.links if l.id != drop.id]
                    keep.history.append({"at": N.now_iso(), "what": f"absorbed duplicate {drop.id} during sleep",
                                         "before": drop.content})
                    self.save(keep)
                    self.delete(drop.id)
                    gone.add(drop.id)
                    merged.append({"kept": keep.id, "dropped": drop.id, "title": keep.title})
                elif b.id not in a.link_ids():
                    a.add_link(b.id, "found close during sleep")
                    b.add_link(a.id, "found close during sleep")
                    self.save(a, mat[idx[a.id]])        # only links changed: the stored vector still fits
                    self.save(b, mat[idx[b.id]])
                    linked.append({"a": a.id, "b": b.id, "a_title": a.title, "b_title": b.title})
        for n in self.store.all_notes():
            if effective_strength(n, half_life_days) < 0.1:
                faded.append({"id": n.id, "title": n.title})
        return {"merged": merged, "linked": linked, "faded": faded}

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

    @staticmethod
    def source_of(n: Note) -> str:
        """Where a note came from, for filtering: a Claude Code project, claude.ai, or chats here."""
        o = n.origin or {}
        if o.get("app") == "sleep":
            return "Drawn during sleep"
        if o.get("app") == "troubleshooting":
            return f"Troubleshooting · {o.get('project') or 'this PC'}"
        if o.get("app") == "claude-code":
            return o.get("project") or "Claude Code"
        if o.get("app") == "claude.ai":
            p = o.get("project") or ""
            if p.startswith(("claude.ai", "Claude Design")):
                return p                       # claude.ai, claude.ai memory, Claude Design · <project>
            return f"claude.ai · {p}" if p else "claude.ai"
        return "Chats here"

    def graph(self, half_life_days: float) -> dict:
        notes = self.store.all_notes()
        nodes = [{"id": n.id, "title": n.title, "kind": n.kind, "tags": n.tags,
                  "strength": round(effective_strength(n, half_life_days), 3),
                  "superseded": bool(n.superseded_by), "created": n.created, "access_count": n.access_count,
                  "source": self.source_of(n)}
                 for n in notes]
        seen, edges = set(), []
        known = {n.id for n in notes}
        for r in self.store.all_links():
            a, b = r["src"], r["dst"]
            if a not in known or b not in known:
                continue
            key = tuple(sorted((a, b)))
            if key in seen:
                continue
            seen.add(key)
            edges.append({"source": a, "target": b, "why": r["why"], "weight": round(float(r["weight"] or 1), 2),
                          "by": r["made_by"] or "model"})
        return {"nodes": nodes, "edges": edges}
