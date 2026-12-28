"""Brain for other agents: Claude Code sessions (through the hook) and scripts (through the CLI).

Two things, both over the local HTTP API (/api/agent/*):

  recall  A prompt plus the folder it was typed in -> the notes worth knowing, as a short Markdown
          block ready to add to the session's context. Notes from the same project (a slot clone
          counts as its repository) rank higher. Read-only: an automatic lookup does not count as
          using a note, so it does not strengthen it.

  learn   The hook names a session's transcript when a turn ends. It waits here until the session
          has been quiet for `agent_idle_min` minutes (or ended), then only its new turns go through
          the same importer as the Import page, so a session is learned once per burst of work,
          not once per message.
"""
from __future__ import annotations

import asyncio
import time
from pathlib import Path

from . import config
from .importer import parse_claude_code, project_name, projects_root

SAME_PROJECT_BOOST = 1.35
MIN_SCORE = 0.25            # below this a note is noise for an agent that did not ask for it
# The hook adds notes nobody asked for, so it also wants them close in meaning, not just sharing a
# word: keyword hits on "like", "fail" or "haiku" score high with nothing to do with the prompt.
# Cosine similarity (MiniLM) on real prompts: on-topic notes 0.42-0.55, off-topic ones 0.25-0.39.
HOOK_MIN_VECTOR = 0.40
HOOK_MIN_VECTOR_SAME_PROJECT = 0.36
NOTE_CHARS = 450
TICK_SECONDS = 30


class Bridge:
    def __init__(self, memory, importer):
        self.memory = memory
        self.importer = importer
        self.pending: dict[str, dict] = {}         # transcript path -> {queued, final, session}
        self.stats = {"recalls": 0, "recalled_notes": 0, "learned_sessions": 0, "last_learned": None,
                      "last_recall": None}
        self.task: asyncio.Task | None = None

    # ---- recall ----
    def recall(self, query: str, cwd: str = "", k: int = 5, min_score: float = MIN_SCORE,
               strict: bool = False) -> dict:
        """strict (the hook): only notes close in meaning to the query, not keyword or link-only hits."""
        s = config.load_settings()
        project = project_name(cwd) if cwd else ""
        k = max(0, min(int(k), 12))
        hits = self.memory.recall(query[:4000], k * 3, s.hops, s.half_life_days, reinforce=False) if k else []
        # the thresholds were measured on MiniLM; the offline hash embedder has another scale
        semantic = strict and not self.memory.embedder.name.startswith("hash")
        rows = []
        for r in hits:
            src = self.memory.source_of(r.note)
            score = r.score * (SAME_PROJECT_BOOST if project and src == project else 1.0)
            if r.note.superseded_by:
                continue                            # an agent wants the current fact, not its history
            if semantic and r.vector < (HOOK_MIN_VECTOR_SAME_PROJECT if project and src == project else HOOK_MIN_VECTOR):
                continue
            rows.append((score, src, r))
        rows.sort(key=lambda x: -x[0])
        rows = [x for x in rows if x[0] >= min_score][:k]
        notes = [{"id": r.note.id, "title": r.note.title, "content": r.note.content, "kind": r.note.kind,
                  "source": src, "created": r.note.created, "score": round(score, 3)} for score, src, r in rows]
        self.stats["recalls"] += 1
        self.stats["recalled_notes"] += len(notes)
        self.stats["last_recall"] = time.time()
        return {"project": project, "notes": notes, "context": render(notes, project)}

    # ---- learn ----
    def transcript(self, path: str) -> Path:
        """Only a top-level session file under the Claude Code projects folder is accepted."""
        p = Path(path).expanduser()
        try:
            p = p.resolve(strict=True)
            root = projects_root().resolve(strict=True)
        except OSError:
            raise ValueError("No such transcript.")
        if p.suffix != ".jsonl" or p.parent.parent != root:
            raise ValueError("That is not a Claude Code session transcript.")
        return p

    def queue(self, path: str, final: bool = False, session: str = "") -> dict:
        p = self.transcript(path)
        item = self.pending.setdefault(str(p), {"queued": time.time(), "final": False, "session": session})
        item["final"] = item["final"] or final
        item["touched"] = time.time()
        return {"queued": len(self.pending), "learn": config.load_settings().agent_learn}

    def due(self, now: float | None = None) -> list[str]:
        now = now or time.time()
        idle = config.load_settings().agent_idle_min * 60
        out = []
        for path, item in self.pending.items():
            try:
                quiet = now - Path(path).stat().st_mtime
            except OSError:
                out.append(path)                    # gone: drop it below
                continue
            if item["final"] or quiet >= idle:
                out.append(path)
        return out

    def tick(self, now: float | None = None) -> dict | None:
        """Start one import for every quiet session with new turns. Returns the job, if any."""
        if not self.pending or not config.load_settings().agent_learn or self.importer.running():
            return None
        keys = []
        for path in self.due(now):
            self.pending.pop(path, None)
            conv = parse_claude_code(Path(path))
            if conv and self.importer._done(conv.key) < len(conv.turns):
                keys.append(conv.key)
        if not keys:
            return None
        job = self.importer.start(keys)
        job["source"] = "agents"
        self.stats["learned_sessions"] += len(keys)
        self.stats["last_learned"] = time.time()
        return job

    async def loop(self) -> None:
        while True:
            await asyncio.sleep(TICK_SECONDS)
            try:
                self.tick()
            except Exception:  # noqa: BLE001 - a bad transcript must not stop the loop
                pass

    def start(self) -> None:
        if not self.task or self.task.done():
            self.task = asyncio.create_task(self.loop())

    def stop(self) -> None:
        if self.task:
            self.task.cancel()

    def status(self) -> dict:
        s = config.load_settings()
        return {"recall": s.agent_recall, "learn": s.agent_learn, "idle_min": s.agent_idle_min,
                "pending": len(self.pending), **self.stats}


def render(notes: list[dict], project: str) -> str:
    if not notes:
        return ""
    head = ("Brain (long-term memory from earlier sessions) recalled these notes. They may be out of date: "
            "check anything you act on against the code.")
    lines = [head]
    for n in notes:
        text = " ".join(n["content"].split())
        if len(text) > NOTE_CHARS:
            text = text[: NOTE_CHARS - 1].rstrip() + "…"
        where = "this project" if project and n["source"] == project else n["source"]
        lines.append(f"- **{n['title']}** ({where}, {n['created'][:10]}): {text}")
    return "\n".join(lines)
