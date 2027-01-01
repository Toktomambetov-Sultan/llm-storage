"""Deep sleep: what the brain does with memories offline, beyond tidying.

Light sleep (MemorySystem.consolidate) merges near-duplicates and links close notes, with no model.
Deep sleep also asks the memory model to:

  fold         read clusters of related episodic notes (events) and write down the lasting facts they
               show together ("the user deploys every project with Helm"), as semantic notes linked to
               the episodes. Episodes stay; they are marked as folded so they are not read again.
  contradict   read pairs of close facts and say whether they cannot both be true now ("lives in Lisbon"
               / "moved to Porto"). The older one is superseded by the newer, with valid_until set, so
               recall and the agent treat it as history.

Each run has a budget (clusters and pairs), so a sleep costs a few small model calls. In demo mode
(no model) deep sleep is skipped. Runs on its own once a day when the app is idle (see AutoSleep).
"""
from __future__ import annotations

import asyncio
import json
import time

import numpy as np
from pydantic import BaseModel, Field

from . import config
from . import notes as N
from .notes import Note

FOLDED = "folded during sleep"        # the history line that marks an episode as read
CLUSTER_MIN, CLUSTER_MAX = 3, 8
POOL = 4000                           # a sleep looks at this many of the newest unread events and changed facts
PAIR_BATCH = 12


class FoldFact(BaseModel):
    title: str = Field(description="A short title, at most 10 words")
    content: str = Field(description="The lasting fact, one or two sentences, standalone, in the third person")
    sources: list[str] = Field(description="Ids of the episodes it is drawn from (at least two)")
    tags: list[str] = Field(default_factory=list, description="1-4 lowercase topic tags")


class FoldOut(BaseModel):
    facts: list[FoldFact] = Field(default_factory=list)


class Verdict(BaseModel):
    pair: int
    contradicts: bool
    why: str = ""


class ConflictOut(BaseModel):
    verdicts: list[Verdict] = Field(default_factory=list)


FOLD_PROMPT = """You are consolidating a long-term memory during sleep, as a brain does.

Below are episodic memories: things that happened at a time. Several of them may together show
something lasting: a habit, a preference, a stable fact about the user, their work or their projects.

Write the lasting facts these episodes support TOGETHER (drawn from at least two of them), 0 to 3.
- Only what the episodes clearly show. No guesses, no advice, no summary of a single episode.
- Each fact must stand alone, in the third person ("The user ...", "The shop API ...").
- Skip anything already said in the "already known" notes.
- If nothing lasting follows, return no facts.

Episodes:
{episodes}

Already known:
{known}
"""

CONFLICT_PROMPT = """You are checking a long-term memory for facts that contradict each other.

For each numbered pair, decide whether the two notes state conflicting facts about the same thing,
so that both cannot be true at the same time now (for example: lives in Lisbon / moved to Porto;
deploys with Helm / stopped using Helm and deploys with rsync; prefers tabs / prefers spaces).

Answer yes only when the newer note's main claim replaces the older note's main claim, so the older
note as a whole is no longer true. Answer no when:
- only a detail of a longer note conflicts (the rest of it still holds),
- one note refines, narrows or adds an exception to the other (a rule plus an exemption to it),
- they cover different aspects, projects, people or stages (a design plan and a later finding about
  one part of it), or they are both true about different times,
- you are unsure.

{pairs}
"""


def _fmt(n: Note) -> str:
    return f"[{n.id}] ({n.created[:10]}) {n.title}: {n.content[:600]}"


def _usable(llm) -> bool:
    return getattr(llm, "mode", "demo") != "demo" and hasattr(llm, "_structured")


class DeepSleep:
    def __init__(self, memory):
        self.memory = memory

    # ---- fold episodes into facts ----
    def clusters(self, budget: int) -> list[list[Note]]:
        m = self.memory
        ix = m.store.index(m.embedder.name, m.embedder.dim)
        eps = [n for i in m.store.q_ids("SELECT id FROM notes WHERE kind='episodic' AND superseded_by='' AND data NOT LIKE ? "
                                        "ORDER BY created DESC, id LIMIT ?", (f'%"{FOLDED}"%', POOL))
               if i in ix and (n := m.store.get_note(i))]
        if len(eps) < CLUSTER_MIN:
            return []
        sub = ix.get([n.id for n in eps])
        sims = sub @ sub.T
        t = m.link_threshold() + 0.08
        used: set[int] = set()
        out = []
        # densest first: the episodes with the most close neighbours seed the clusters
        order = np.argsort(-(sims >= t).sum(axis=1))
        for i in order:
            if i in used:
                continue
            near = [j for j in np.argsort(-sims[i]) if j not in used and sims[i, j] >= t][:CLUSTER_MAX]
            if len(near) >= CLUSTER_MIN:
                used.update(near)
                out.append([eps[j] for j in near])
            if len(out) >= budget:
                break
        return out

    async def fold(self, llm, model: str, budget: int) -> tuple[list[dict], int]:
        m = self.memory
        made, calls = [], 0
        ix = m.store.index(m.embedder.name, m.embedder.dim)
        for cl in self.clusters(budget):
            cl = [e for e in cl if e.id in ix]            # one may have been deleted while the model was reading
            if len(cl) < CLUSTER_MIN:
                continue
            known = {}
            centre = ix.get([e.id for e in cl]).mean(axis=0)
            centre = centre / (np.linalg.norm(centre) or 1.0)
            for other, _ in m.candidates(centre, 12):
                if other.kind != "episodic":
                    known[other.id] = other
            prompt = FOLD_PROMPT.format(episodes="\n".join(_fmt(e) for e in cl),
                                        known="\n".join(_fmt(k) for k in list(known.values())[:8]) or "(none)")
            out, _ = await llm._structured(prompt, FoldOut, model)
            calls += 1
            ids = {e.id: e for e in cl}
            for f in (out.facts if out else [])[:3]:
                src = [ids[s] for s in dict.fromkeys(f.sources) if s in ids]
                if len(src) < 2 or not f.content.strip():
                    continue
                made += await asyncio.to_thread(self._add_fact, f, src)
            for e in cl:                                  # read once, folded or not
                fresh = m.store.get_note(e.id)
                if fresh:
                    fresh.history.append({"at": N.now_iso(), "what": FOLDED})
                    m.save(fresh, reembed=False)
        return made, calls

    def _add_fact(self, f: FoldFact, src: list[Note]) -> list[dict]:
        m = self.memory
        n = Note(id=m.fresh_id(), content=f.content.strip()[:2000], title=f.title.strip()[:120] or f.content[:60],
                 kind="semantic", tags=[t.strip().lower()[:40] for t in f.tags if t.strip()][:4],
                 context=f"Drawn during sleep from {len(src)} episodes.", importance=0.6, source_chat="sleep",
                 origin={"app": "sleep", "via": "sleep", "from": [s.id for s in src], "date": N.now_iso()})
        vec = m.embedder.embed_one(m._embed_text(n))
        for other, sim in m.candidates(vec, 1):
            if sim >= m.embedder.dup_threshold:
                return []                                 # already known in other words
        for s in src:
            n.add_link(s.id, "drawn from this episode")
        m.save(n, vec)
        for s in src:
            fresh = m.store.get_note(s.id)
            if fresh and fresh.add_link(n.id, "a lasting fact drawn from it during sleep"):
                m.save(fresh, reembed=False)
        return [{"id": n.id, "title": n.title, "from": [s.id for s in src]}]

    # ---- contradictions ----
    def pairs(self, budget: int) -> list[tuple[Note, Note, float]]:
        m = self.memory
        ix = m.store.index(m.embedder.name, m.embedder.dim)
        facts = [i for i in m.store.q_ids("SELECT id FROM notes WHERE kind IN ('semantic','procedural') AND superseded_by='' "
                                          "ORDER BY updated DESC, id") if i in ix]
        if len(facts) < 2:
            return []
        checked, live = self._checked(), set(facts)
        lo, hi = m.link_threshold() + 0.05, m.embedder.dup_threshold
        cand: dict[tuple[str, str], float] = {}
        # the facts changed last, each against all others: older ones met each other in earlier sleeps
        for a, near in ix.near(facts[:POOL], lo):
            for b, sim in near:
                if sim < hi and b in live:
                    cand.setdefault((a, b) if a < b else (b, a), sim)
        out = []
        for (a, b), sim in sorted(cand.items(), key=lambda x: (-x[1], x[0])):
            if f"{a}|{b}" in checked or f"{b}|{a}" in checked:
                continue
            na, nb = m.store.get_note(a), m.store.get_note(b)
            if na and nb and not N.is_playbook(na) and not N.is_playbook(nb):
                out.append((na, nb, sim))
            if len(out) >= budget:
                break
        return out

    def _checked_path(self):
        return config.DATA_DIR / "sleep-checked.json"

    def _checked(self) -> set[str]:
        try:
            return set(json.loads(self._checked_path().read_text(encoding="utf-8")))
        except (FileNotFoundError, ValueError):
            return set()

    def _mark_checked(self, keys: list[str]) -> None:
        done = sorted(self._checked() | set(keys))[-20000:]
        self._checked_path().write_text(json.dumps(done), encoding="utf-8")

    async def contradictions(self, llm, model: str, budget: int) -> tuple[list[dict], int]:
        pairs = self.pairs(budget)
        found, calls = [], 0
        for start in range(0, len(pairs), PAIR_BATCH):
            batch = pairs[start:start + PAIR_BATCH]
            text = "\n\n".join(f"Pair {i}:\n  A {_fmt(a)}\n  B {_fmt(b)}" for i, (a, b, _) in enumerate(batch))
            out, _ = await llm._structured(CONFLICT_PROMPT.format(pairs=text), ConflictOut, model)
            calls += 1
            if out is None:
                continue
            for v in out.verdicts:
                if v.contradicts and 0 <= v.pair < len(batch):
                    a, b, _ = batch[v.pair]
                    r = await asyncio.to_thread(self._supersede, a, b, v.why)
                    if r:
                        found.append(r)
            self._mark_checked([f"{a.id}|{b.id}" for a, b, _ in batch])
        return found, calls

    def _supersede(self, a: Note, b: Note, why: str) -> dict | None:
        m = self.memory
        a, b = m.store.get_note(a.id), m.store.get_note(b.id)
        if not a or not b or a.superseded_by or b.superseded_by:
            return None
        old, new = (a, b) if (a.origin.get("date") or a.created) <= (b.origin.get("date") or b.created) else (b, a)
        if old.kind == "rule":                # only the user, or a change they are shown, retires a rule
            return None
        old.superseded_by = new.id
        old.valid_until = new.origin.get("date") or new.created
        old.history.append({"at": N.now_iso(), "what": f"contradicted by {new.id} (found during sleep): {why[:200]}"})
        old.add_link(new.id, "replaced by a newer fact")
        m.save(old, reembed=False)
        if new.add_link(old.id, "replaces an older fact"):
            m.save(new, reembed=False)
        return {"old": old.id, "new": new.id, "old_title": old.title, "new_title": new.title, "why": why[:200]}

    async def run(self, llm, model: str, clusters: int = 6, pairs: int = 24) -> dict:
        if not _usable(llm):
            return {"skipped": "Deep sleep needs a model (it is off in demo mode).", "folded": [], "contradictions": [], "calls": 0}
        folded, c1 = await self.fold(llm, model, clusters)
        found, c2 = await self.contradictions(llm, model, pairs)
        return {"folded": folded, "contradictions": found, "calls": c1 + c2}


class AutoSleep:
    """Sleeps on its own once a day while nothing else is happening: no import, no chat answering,
    and no request from the user for IDLE_MIN minutes. Light sleep always; deep sleep with a small
    budget when a model is available and the setting allows it."""
    IDLE_MIN = 30
    EVERY_H = 24
    CHECK_S = 300

    def __init__(self, memory, busy, llm_of, backup=None, reflect=None, practice=None, playbooks=None):
        self.memory = memory
        self.busy = busy              # () -> bool: an import runs or a chat is answering
        self.llm_of = llm_of
        self.backup = backup          # backup.Backup: the notes are committed after every sleep
        self.reflect = reflect        # reflect.Reflection: a deep sleep starts with a look back at how memory did
        self.practice = practice      # practice.Practice: after an automatic deep sleep, rehearse and check notes
        self.playbooks = playbooks    # playbook.Playbooks: how things are built, written again in a deep sleep
        self.last_activity = time.time()
        self.task: asyncio.Task | None = None
        self.path = config.DATA_DIR / "sleep.json"

    def touch(self) -> None:
        self.last_activity = time.time()

    def state(self) -> dict:
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except (FileNotFoundError, ValueError):
            return {}

    def record(self, result: dict, auto: bool) -> None:
        st = {"last": time.time(), "auto": auto,
              "summary": {**{k: (len(v) if isinstance(v, list) else v) for k, v in result.items() if k != "counts"},
                          **result.get("counts", {})}}
        self.path.write_text(json.dumps(st), encoding="utf-8")

    def due(self, now: float | None = None) -> bool:
        now = now or time.time()
        s = config.load_settings()
        if not s.auto_sleep or self.busy():
            return False
        if now - self.last_activity < self.IDLE_MIN * 60:
            return False
        return now - float(self.state().get("last") or 0) >= self.EVERY_H * 3600

    async def sleep_now(self, deep: bool, auto: bool = False) -> dict:
        s = config.load_settings()
        # first, while the notes that were given still have their ids: the tidying may merge them
        seen = await self._look_back(s, auto) if deep and self.reflect and s.auto_reflect else None
        out = await asyncio.to_thread(self.memory.consolidate, s.half_life_days)
        if seen:
            out["reflection"] = seen
        if deep:
            out.update(await DeepSleep(self.memory).run(self.llm_of(), s.memory_model,
                                                        clusters=3 if auto else 6, pairs=12 if auto else 24))
            if self.playbooks:
                out["playbooks"] = await self._playbooks(s, auto)
        if deep and auto and self.practice and s.daily_calls:
            out["practice"] = await self._practise(s)
        if self.backup:
            n = self.memory.store.note_count()
            out["backup"] = await asyncio.to_thread(self.backup.save, f"{'Deep' if deep else 'Light'} sleep, {n} notes")
        self.record(out, auto)
        return out

    async def _look_back(self, s, auto: bool) -> dict:
        try:
            r = await self.reflect.run(self.llm_of(), s.memory_model, 24 if auto else 48, auto)
        except Exception as e:  # noqa: BLE001 - a failed reflection must not cost the sleep
            return {"error": str(e)[:200]}
        return {k: len(v) if isinstance(v, list) else v for k, v in r.items()
                if k in ("read", "helped", "misled", "lessons", "gaps", "answered", "calls", "error", "skipped")}

    async def _playbooks(self, s, auto: bool) -> dict:
        try:
            r = await self.playbooks.run(self.llm_of(), s.memory_model, auto)
        except Exception as e:  # noqa: BLE001 - this must not cost the sleep
            return {"error": str(e)[:200]}
        return {k: len(v) if isinstance(v, list) else v for k, v in r.items() if k in ("written", "changed", "calls", "skipped")}

    async def _practise(self, s) -> dict:
        try:
            r = await self.practice.run(self.llm_of(), s.memory_model, True)
        except Exception as e:  # noqa: BLE001 - failed practice must not cost the sleep
            return {"error": str(e)[:200]}
        return {k: len(v) if isinstance(v, list) else v for k, v in r.items()
                if k in ("read", "learned", "checked", "doubted", "calls", "error", "skipped")}

    async def loop(self) -> None:
        while True:
            await asyncio.sleep(self.CHECK_S)
            try:
                if self.due():
                    await self.sleep_now(deep=config.load_settings().auto_deep_sleep, auto=True)
            except Exception:  # noqa: BLE001 - a failed sleep must not stop the loop
                self.record({"error": "failed"}, True)

    def start(self) -> None:
        if not self.task or self.task.done():
            self.task = asyncio.create_task(self.loop())

    def stop(self) -> None:
        if self.task:
            self.task.cancel()
