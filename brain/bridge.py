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
import json
import re
import time
from datetime import datetime
from pathlib import Path

from . import config
from .importer import parse_claude_code, project_name, projects_root
from .trouble import TroubleSync

SAME_PROJECT_BOOST = 1.35
MIN_SCORE = 0.25            # below this a note is noise for an agent that did not ask for it
# The hook adds notes nobody asked for, so it also wants them close in meaning, not just sharing a
# word: keyword hits on "like", "fail" or "haiku" score high with nothing to do with the prompt.
# Cosine similarity (MiniLM) on real prompts: on-topic notes 0.42-0.55, off-topic ones 0.25-0.39.
HOOK_MIN_VECTOR = 0.40
HOOK_MIN_VECTOR_SAME_PROJECT = 0.36
# With the re-ranker loaded the hook keeps notes it judges relevant instead. Measured on 40 questions
# from the user's own notes and 25 off-topic prompts (python -m brain.retrieval_eval run): at 0.15 the
# hook found the right note for every question and added nothing to any off-topic prompt.
HOOK_MIN_RELEVANCE = 0.15
NOTE_CHARS = 450
TICK_SECONDS = 30
TROUBLE_EVERY = 600                     # seconds between reads of the troubleshooting cases
MIN_WORDS_CHARS = 12      # less of your own words than this after cleaning: nothing to recall against

# what the editor and Claude Code add around a prompt, and pasted material: not what you asked
_INJECTED = re.compile(r"<(ide_[a-z_]+|system-reminder|command-[a-z-]+|local-command-[a-z-]+|pasted_content|"
                       r"user-prompt-submit-hook|task-notification|bash-[a-z-]+)\b[^>]*>.*?</\1\b[^>]*>", re.S | re.I)
_FENCE = re.compile(r"```.*?(?:```|\Z)", re.S)
_WORD = re.compile(r"[^\W\d_]{2,}")


def clean_prompt(text: str) -> str:
    """The person's own words in a prompt: no injected tags, pasted blocks, code fences, or lines
    that are mostly paths, commands or symbols."""
    text = _FENCE.sub(" ", _INJECTED.sub(" ", text or ""))
    keep = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        letters = sum(len(w) for w in _WORD.findall(line))
        if letters >= 0.55 * len(line.replace(" ", "")):
            keep.append(line)
    return " ".join(keep)


WORD = re.compile(r"[a-z0-9][a-z0-9_.-]{3,}")
STOP = set("this that with from have were what when where which there their they them then than into your "
           "about would could should these those only also just more most some such very will been being the "
           "note notes user users file files code using used make made does done".split())


def note_words(title: str, content: str, keywords: list[str]) -> set[str]:
    """The words that would show a reply drew on a note: its keywords and its title's content words."""
    out = {w for k in keywords for w in WORD.findall(k.lower())}
    out |= set(WORD.findall(title.lower()))
    return {w for w in out if w not in STOP}


class HookUsage:
    """Were the notes the hook put into a session used? When the session is learned, the reply to each
    prompt that got notes is read: a note counts as used when the reply repeats at least half of its
    distinctive words (and at least two). A rough, free signal of the hook's precision; the totals are
    shown on the Metrics page."""
    def __init__(self):
        self.path = config.DATA_DIR / "agent-usage.json"
        try:
            self.data = json.loads(self.path.read_text(encoding="utf-8"))
        except (FileNotFoundError, ValueError):
            self.data = {}
        self.data.setdefault("pending", {})          # transcript path -> [{at, notes: [{id, words}]}]
        self.data.setdefault("totals", {"prompts": 0, "injected": 0, "used": 0, "sessions": 0})
        self.data.setdefault("recent", [])

    def _save(self) -> None:
        try:
            self.path.write_text(json.dumps(self.data), encoding="utf-8")
        except OSError:
            pass

    def record(self, transcript: str, notes: list[dict]) -> None:
        if not transcript or not notes:
            return
        items = self.data["pending"].setdefault(transcript, [])
        items.append({"at": time.time(), "notes": [{"id": n["id"], "title": n["title"],
                                                    "words": sorted(note_words(n["title"], n["content"], n.get("keywords") or []))}
                                                   for n in notes]})
        del items[:-200]
        if len(self.data["pending"]) > 200:
            for k in list(self.data["pending"])[:-200]:
                del self.data["pending"][k]
        self._save()

    def judge(self, transcript: str, conv) -> dict | None:
        items = self.data["pending"].pop(transcript, None)
        if not items or not conv:
            return None
        t = self.data["totals"]
        out = {"prompts": 0, "injected": 0, "used": 0}
        for it in items:
            reply = ""
            for turn in conv.turns:                   # the turn the prompt started: the first at or after it
                try:
                    ts = datetime.fromisoformat(turn.ts.replace("Z", "+00:00")).timestamp()
                except (ValueError, AttributeError):
                    continue
                if ts >= it["at"] - 30:
                    reply = turn.assistant.lower()
                    break
            if not reply:
                continue
            got = set(WORD.findall(reply))
            out["prompts"] += 1
            for n in it["notes"]:
                w = set(n["words"])
                out["injected"] += 1
                if len(w & got) >= max(2, (len(w) + 1) // 2):
                    out["used"] += 1
        for k in out:
            t[k] += out[k]
        t["sessions"] += 1
        self.data["recent"] = (self.data["recent"] + [{"at": time.time(), "project": conv.project, **out}])[-50:]
        self._save()
        return out

    def summary(self) -> dict:
        t = self.data["totals"]
        return {**t, "precision": (t["used"] / t["injected"]) if t["injected"] else None,
                "waiting": len(self.data["pending"])}


class Bridge:
    def __init__(self, memory, importer):
        self.memory = memory
        self.importer = importer
        self.pending: dict[str, dict] = {}         # transcript path -> {queued, final, session}
        self.stats = {"recalls": 0, "recalled_notes": 0, "learned_sessions": 0, "last_learned": None,
                      "last_recall": None}
        self.task: asyncio.Task | None = None
        self.trouble = TroubleSync(memory)
        self.usage = HookUsage()
        self.trouble_last: dict | None = None
        self._trouble_at = 0.0

    # ---- recall ----
    def recall(self, query: str, cwd: str = "", k: int = 5, min_score: float = MIN_SCORE,
               strict: bool = False, transcript: str = "") -> dict:
        """strict (the hook): the prompt is cleaned first, and only notes close in meaning to it count."""
        s = config.load_settings()
        if strict:
            query = clean_prompt(query)
            if len(query) < MIN_WORDS_CHARS:
                return {"project": project_name(cwd) if cwd else "", "notes": [], "context": "", "skipped": "no words to recall against"}
        project = project_name(cwd) if cwd else ""
        k = max(0, min(int(k), 12))
        hits = self.memory.recall(query[:4000], k * 3, s.hops, s.half_life_days, reinforce=False) if k else []
        # the thresholds were measured on MiniLM; the offline hash embedder has another scale
        semantic = strict and not self.memory.embedder.name.startswith("hash")
        judged = strict and any(r.relevance is not None for r in hits)       # the re-ranker scored them
        rows = []
        for r in hits:
            src = self.memory.source_of(r.note)
            score = r.score * (SAME_PROJECT_BOOST if project and src == project else 1.0)
            if r.note.superseded_by:
                continue                            # an agent wants the current fact, not its history
            if judged:
                if (r.relevance or 0) < HOOK_MIN_RELEVANCE:
                    continue
            elif semantic and r.vector < (HOOK_MIN_VECTOR_SAME_PROJECT if project and src == project else HOOK_MIN_VECTOR):
                continue
            rows.append((score, src, r))
        rows.sort(key=lambda x: -x[0])
        rows = [x for x in rows if x[0] >= min_score][:k]
        notes = [{"id": r.note.id, "title": r.note.title, "content": r.note.content, "kind": r.note.kind,
                  "source": src, "created": r.note.created, "score": round(score, 3)} for score, src, r in rows]
        if strict and transcript and notes:
            kw = {r.note.id: r.note.keywords for _, _, r in rows}
            self.usage.record(transcript, [{**n, "keywords": kw.get(n["id"], [])} for n in notes])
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
            self.usage.judge(path, conv)
            if conv and self.importer._done(conv.key) < len(conv.turns):
                keys.append(conv.key)
        if not keys:
            return None
        job = self.importer.start(keys, review=True)
        job["source"] = "agents"
        self.stats["learned_sessions"] += len(keys)
        self.stats["last_learned"] = time.time()
        return job

    def sync_trouble(self) -> dict:
        """Read the approved troubleshooting cases into notes (see trouble.py)."""
        self._trouble_at = time.time()
        self.trouble_last = {**self.trouble.sync(), "at": self._trouble_at}
        return self.trouble_last

    async def loop(self) -> None:
        first = True
        while True:
            await asyncio.sleep(5 if first else TICK_SECONDS)
            first = False
            try:
                self.tick()
            except Exception:  # noqa: BLE001 - a bad transcript must not stop the loop
                pass
            if time.time() - self._trouble_at > TROUBLE_EVERY:
                try:
                    await asyncio.to_thread(self.sync_trouble)
                except Exception:  # noqa: BLE001 - a broken case file must not stop the loop
                    self._trouble_at = time.time()

    def start(self) -> None:
        if not self.task or self.task.done():
            self.task = asyncio.create_task(self.loop())

    def stop(self) -> None:
        if self.task:
            self.task.cancel()

    def status(self) -> dict:
        s = config.load_settings()
        return {"recall": s.agent_recall, "learn": s.agent_learn, "idle_min": s.agent_idle_min,
                "pending": len(self.pending), "trouble": self.trouble_last, "usage": self.usage.summary(), **self.stats}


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
