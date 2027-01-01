"""Brain for other agents: Claude Code sessions (through the hook) and scripts (through the CLI).

Two things, both over the local HTTP API (/api/agent/*):

  recall  A prompt plus the folder it was typed in -> the notes worth knowing, as a short Markdown
          block ready to add to the session's context. Notes from the same project (a slot clone
          counts as its repository) rank higher. Read-only: an automatic lookup does not count as
          using a note, so it does not strengthen it.

  act     A tool call that shows what kind of work starts (actions.py) -> the notes that matter in it.

  learn   The hook names a session's transcript when a turn ends. It waits here until the session
          has been quiet for `agent_idle_min` minutes (or ended), then only its new turns go through
          the same importer as the Import page, so a session is learned once per burst of work,
          not once per message.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import re
import threading
import time
from datetime import datetime
from pathlib import Path

from . import actions, config, intuition, thought
from .importer import parse_claude_code, project_name, projects_root
from .notes import PLAYBOOK_SOURCE
from .sleep import _usable
from .trouble import TroubleSync

SAME_PROJECT_BOOST = 1.35
MIN_SCORE = 0.25            # below this a note is noise for an agent that did not ask for it
# The hook adds notes nobody asked for, so they must also be close in meaning, not just share a word:
# keyword hits on "like", "fail" or "haiku" score high with nothing to do with the prompt. The re-ranker
# judges that; when it isn't loaded or takes too long, the embedding similarity does. Each model's limits
# are measured with `python -m brain.retrieval_eval run` and kept with the model (hook_t in embed, rerank).
LOOK_LEAST = 0.15          # relevance a note needs that only the search by sentence found
IDLE_FACTOR = 0.6           # a note that sessions got again and again without ever using it (reflect.py)
RERANK_BUDGET = 1.5         # seconds; the hook gives up after 2.5 and would then add nothing
HOOK_DEADLINE = 2.3         # an answer later than this never reached the session
HOOK_CHARS = 1600           # notes added to one prompt, together (about 400 tokens)
NOTE_CHARS = 450
BOOK_CHARS = 3000          # a note on how the user builds this kind of thing (playbook.py), whole
HABIT_CHARS = 280           # a preference or an earlier decision that comes up by situation
ACT_STRICTER = 0.05         # a tool call says less than a prompt: the situation must fit better
TICK_SECONDS = 30
TROUBLE_EVERY = 600                     # seconds between reads of the troubleshooting cases
# a go-ahead ("yes, go on", "ok, push it") starts no job of its own; "add a dark mode" does
GO_AHEAD = re.compile(r"^(yes|yep|yeah|no|nope|ok|okay|sure|thanks|thank you|great|good|perfect|cool|continue|go|proceed|do it|push it|try again|again|stop|wait|done|да|нет|ок|давай|хорошо|спасибо|продолжай|ja|nein|gut|danke|weiter)\b.{0,30}$", re.I | re.S)
THINK_AT_ONCE = 3
THOUGHT_KEEPS = 15 * 60     # seconds a second thought waits for the session's next tool call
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
    shown on the Metrics page. The signal is rough, so one match changes nothing: a note is strengthened
    from the second session in which a reply used it (PROOF)."""
    PROOF = 2

    def __init__(self):
        self.path = config.DATA_DIR / "agent-usage.json"
        try:
            self.data = json.loads(self.path.read_text(encoding="utf-8"))
        except (FileNotFoundError, ValueError):
            self.data = {}
        self.data.setdefault("pending", {})          # transcript path -> [{at, notes: [{id, words}]}]
        self.data.setdefault("totals", {"prompts": 0, "injected": 0, "used": 0, "sessions": 0})
        self.data.setdefault("recent", [])
        self.data.setdefault("notes", {})            # note id -> [sessions it was given in, sessions that used it]

    def _save(self) -> None:
        try:
            self.path.write_text(json.dumps(self.data), encoding="utf-8")
        except OSError:
            pass

    def record(self, transcript: str, notes: list[dict], mid: bool = False) -> None:
        """mid: given while a turn was going on, not with its prompt."""
        if not transcript or not notes:
            return
        items = self.data["pending"].setdefault(transcript, [])
        # a note that came up by situation says how to work, so a reply that follows it need not repeat its words:
        # reflection judges it, but it does not count here
        items.append({"at": time.time(), "mid": mid, "notes": [
            {"id": n["id"], "title": n["title"], **({"quiet": True} if n.get("cue") else {}),
             "words": sorted(note_words(n["title"], n["content"], n.get("keywords") or []))} for n in notes]})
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
        given, used = set(), set()
        turns: dict[int, list[str]] = {}              # turn number -> the notes its prompt got
        for it in items:
            hit = None
            for i, turn in enumerate(conv.turns):       # the turn the prompt started: the first at or after it (mid: the last before)
                try:
                    ts = datetime.fromisoformat(turn.ts.replace("Z", "+00:00")).timestamp()
                except (ValueError, AttributeError):
                    continue
                if it.get("mid"):
                    if ts <= it["at"]:
                        hit = i
                elif ts >= it["at"] - 30:
                    hit = i
                    break
            if hit is None:
                continue
            turns[hit] = list(dict.fromkeys(turns.get(hit, []) + [n["id"] for n in it["notes"]]))
            reply = conv.turns[hit].assistant.lower()
            counted = [n for n in it["notes"] if not n.get("quiet")]
            if not reply or not counted:
                continue
            got = set(WORD.findall(reply))
            out["prompts"] += 1
            for n in counted:
                w = set(n["words"])
                out["injected"] += 1
                given.add(n["id"])
                if len(w & got) >= max(2, (len(w) + 1) // 2):
                    out["used"] += 1
                    used.add(n["id"])
        for i in given:
            c = self.data["notes"].setdefault(i, [0, 0])
            c[0] += 1
            c[1] += i in used
        for k in out:
            t[k] += out[k]
        t["sessions"] += 1
        self.data["recent"] = (self.data["recent"] + [{"at": time.time(), "project": conv.project, **out}])[-50:]
        self._save()
        return {**out, "turns": turns, "proven": sorted(i for i in used if self.data["notes"][i][1] >= self.PROOF)}

    def summary(self) -> dict:
        t = self.data["totals"]
        return {**t, "precision": (t["used"] / t["injected"]) if t["injected"] else None,
                "waiting": len(self.data["pending"])}


class Given:
    """The notes each session already has in its context, so a prompt on the same topic doesn't add them
    again. A compact drops them from the context: the list starts over when the transcript shows one.
    A note whose text changed since counts as new."""
    KEEP = 200
    MARK = b'"subtype":"compact_boundary"'      # unescaped, so a session that only talks about it doesn't match

    def __init__(self):
        self.path = config.DATA_DIR / "agent-given.json"
        try:
            self.data = json.loads(self.path.read_text(encoding="utf-8"))
        except (FileNotFoundError, ValueError):
            self.data = {}                       # transcript path -> {read: bytes looked at, notes: {id: text hash}}
        self.lock = threading.Lock()

    def notes(self, transcript: str) -> dict[str, str]:
        with self.lock:
            s = self.data.get(transcript)
            if not s:
                return {}
            try:
                with open(transcript, "rb") as f:
                    f.seek(s["read"])
                    new = f.read()
            except OSError:
                return dict(s["notes"])
            end = new.rfind(b"\n") + 1            # a line still being written is read next time
            s["read"] += end
            if self.MARK in new[:end]:
                s["notes"], s["acts"] = {}, []
            return dict(s["notes"])

    def did(self, transcript: str, act: str) -> bool:
        """Was this kind of work looked up in the session already?"""
        self.notes(transcript)                   # a compact since then starts it over
        with self.lock:
            return act in (self.data.get(transcript) or {}).get("acts", [])

    def add(self, transcript: str, notes: list[dict], act: str = "") -> None:
        with self.lock:
            s = self.data.pop(transcript, None)
            if s is None:
                try:
                    s = {"read": Path(transcript).stat().st_size, "notes": {}}
                except OSError:
                    s = {"read": 0, "notes": {}}
            s["notes"].update({n["id"]: text_hash(n["content"]) for n in notes})
            if act:
                s["acts"] = [*s.get("acts", []), act]
            self.data[transcript] = s            # last used, last dropped
            for k in list(self.data)[:-self.KEEP]:
                del self.data[k]
            try:
                self.path.write_text(json.dumps(self.data), encoding="utf-8")
            except OSError:
                pass


def text_hash(s: str) -> str:
    return hashlib.sha1(s.encode()).hexdigest()[:10]


class Bridge:
    def __init__(self, memory, importer):
        self.memory = memory
        self.importer = importer
        self.pending: dict[str, dict] = {}         # transcript path -> {queued, final, session}
        self.stats = {"recalls": 0, "recalled_notes": 0, "learned_sessions": 0, "last_learned": None,
                      "last_recall": None}
        self.task: asyncio.Task | None = None
        self.reflect = None                        # reflect.Reflection, set by the app
        self.practice = None                       # practice.Practice, set by the app: counts the day's calls
        self.llm_of = None
        self.adapt = None                          # adapt.Adapt, set by the app: learns from a prompt how the user wants to be helped
        self.loop_: asyncio.AbstractEventLoop | None = None
        self.thinking = 0
        self.thoughts: dict[str, dict] = {}        # transcript -> what a second thought about its last prompt found
        self.trouble = TroubleSync(memory)
        self.usage = HookUsage()
        self.given = Given()
        self.trouble_last: dict | None = None
        self._trouble_at = 0.0

    # ---- recall ----
    def recall(self, query: str, cwd: str = "", k: int = 5, min_score: float = MIN_SCORE,
               strict: bool = False, transcript: str = "") -> dict:
        """strict (the hook): the prompt is cleaned first, and only notes close in meaning to it count,
        without those the session already has."""
        t0 = time.perf_counter()
        s = config.load_settings()
        if strict:
            query = clean_prompt(query)
            if len(query) < MIN_WORDS_CHARS:
                return {"project": project_name(cwd) if cwd else "", "notes": [], "context": "", "skipped": "no words to recall against"}
        project = project_name(cwd) if cwd else ""
        k = max(0, min(int(k), 12))
        given = self.given.notes(transcript) if strict and transcript else {}
        have = {i for i, h in given.items() if (n := self.memory.store.get_note(i)) and text_hash(n.content) == h}
        rr = self.memory.reranker
        ready = rr is not None and rr.ready
        hits = self.memory.recall(query[:4000], max(k, rr.pool) if ready else k * 3, s.hops, s.half_life_days, reinforce=False,
                                  exclude=have, budget=RERANK_BUDGET if strict else None) if k else []
        close = self.memory.embedder.hook_threshold if strict else None
        judged = strict and any(r.relevance is not None for r in hits)       # the re-ranker scored them
        rows = []
        for r in hits:
            src = self.memory.source_of(r.note)
            score = r.score * (SAME_PROJECT_BOOST if project and src == project else 1.0)
            if r.note.superseded_by or (strict and self.memory.source_of(r.note) == PLAYBOOK_SOURCE):
                continue                            # (how things are built comes up by situation, in full) an agent wants the current fact, not its history
            if judged:
                if (r.relevance or 0) < rr.hook_threshold:
                    continue
            elif close is not None and r.vector < close:
                continue
            if strict and r.note.kind == "rule" and r.note.scope not in ("", project):
                continue                            # it holds in another project only
            if strict and self.reflect and self.reflect.idle(r.note.id):
                score *= IDLE_FACTOR
            rows.append((score, src, r))
        if not strict and k:                       # an agent asks on purpose: also what is said inside longer notes
            have |= {r.note.id for _, _, r in rows}
            rows += [(r.score * (SAME_PROJECT_BOOST if project and self.memory.source_of(r.note) == project else 1.0), self.memory.source_of(r.note), r)
                     for r in self.memory.look_up([query[:300]], have, k=k, notes=0) if (r.relevance or 0) >= LOOK_LEAST]
        rows.sort(key=lambda x: -x[0])
        rows = [x for x in rows if x[0] >= min_score][:k]
        notes = [{"id": r.note.id, "title": r.note.title, "content": r.note.content, "kind": r.note.kind, "doubt": r.note.doubt,
                  "source": src, "created": r.note.created, "score": round(score, 3)} for score, src, r in rows]
        rules, fits = [], []
        if strict:
            begin = self.reflect.at_start(project) if self.reflect else []
            # a session that has nothing yet (new, or just compacted) starts with the rules
            if transcript and not given:
                here = self.adapt.here(f"cc:{Path(transcript).stem}") if self.adapt else []
                rules = [{"id": n.id, "title": n.title, "content": n.content} for n in [*begin, *here]]
            elif transcript:                        # learned or changed since this session began
                rules = [{"id": n.id, "title": n.title, "content": n.content} for n in begin if n.id not in have]
            notes = fit([n for n in notes if n["id"] not in {x.id for x in begin}])
            fits = self.fitting(intuition.parts(query), project, have | {n["id"] for n in notes}, begin)
        if strict and transcript and (notes or rules or fits) and time.perf_counter() - t0 < HOOK_DEADLINE:
            self.given.add(transcript, notes + rules + fits)
            kw = {r.note.id: r.note.keywords for _, _, r in rows}
            self.usage.record(transcript, [{**n, "keywords": kw.get(n["id"], [])} for n in notes] + fits)
        if strict and transcript:
            self.think(query, project, transcript)
            self.listen(query, project, transcript)
        self.stats["recalls"] += 1
        self.stats["recalled_notes"] += len(notes) + len(fits)
        self.stats["last_recall"] = time.time()
        return {"project": project, "notes": notes, "rules": rules, "fitting": fits,
                "context": "\n\n".join(x for x in (render_rules(rules), render_fitting(fits, project), render(notes, project)) if x)}

    def fitting(self, texts: list[str], project: str, exclude: set[str], begin: list, **kw) -> list[dict]:
        """Preferences and earlier decisions that matter in this situation (memory.fitting), without what a rule
        of the session says already and what was of no help the last times."""
        said = {l.id for r in begin for l in r.links}
        idle = {i for i in self.reflect.data["notes"] if self.reflect.idle(i)} if self.reflect else set()
        return [{"id": r.note.id, "title": r.note.title, "content": r.note.content, "kind": r.note.kind, "outcome": r.note.outcome,
                 "doubt": r.note.doubt, "source": self.memory.source_of(r.note), "created": r.note.created, "score": round(r.fit, 3), "cue": r.cue}
                for r in self.memory.fitting(texts, project, exclude | said | idle, **kw)]

    # ---- adapting ----
    def listen(self, prompt: str, project: str, transcript: str) -> None:
        """Does this prompt say how the user wants to be helped? In the background; most prompts are not even looked at."""
        from .adapt import WISH                    # they build on this module
        from .reflect import CORRECTION
        llm = self.llm_of() if self.llm_of else None
        if (not self.adapt or not self.loop_ or not config.load_settings().auto_reflect or not _usable(llm)
                or not (CORRECTION.search(prompt[:600]) or WISH.search(prompt[:600])) or not self.practice or not self.practice.calls.take("adapt")):
            return
        asyncio.run_coroutine_threadsafe(self._listen(llm, prompt, project, transcript), self.loop_)

    async def _listen(self, llm, prompt: str, project: str, transcript: str) -> None:
        try:
            conv = await asyncio.to_thread(parse_claude_code, Path(transcript))
            last = next((t.assistant for t in reversed(conv.turns) if t.assistant), "") if conv else ""
            change, _ = await self.adapt.look(llm, config.load_settings().memory_model, prompt, last[-2500:], f"cc:{Path(transcript).stem}", project)
            if change:
                self.stats["adapted"] = self.stats.get("adapted", 0) + 1
        except Exception as e:  # noqa: BLE001 - the session goes on without it
            self.stats["adapt_error"] = str(e)[:200]

    # ---- a second thought ----
    def think(self, request: str, project: str, transcript: str) -> None:
        """Start working out in the background what matters for this prompt; act() hands it over (thought.py)."""
        self.thoughts.pop(transcript, None)            # about the prompt before
        llm = self.llm_of() if self.llm_of else None
        if (not self.practice or not self.loop_ or GO_AHEAD.match(request) or self.thinking >= THINK_AT_ONCE
                or not _usable(llm) or not self.practice.calls.take("thought")):
            return
        t = self.thoughts[transcript] = {"at": time.time(), "notes": None}
        for k in [k for k, x in self.thoughts.items() if time.time() - x["at"] > THOUGHT_KEEPS]:
            del self.thoughts[k]
        self.thinking += 1
        asyncio.run_coroutine_threadsafe(self._think(t, llm, request, project, transcript), self.loop_)

    async def _think(self, t: dict, llm, request: str, project: str, transcript: str) -> None:
        try:
            notes = await asyncio.to_thread(thought.candidates, self.memory, request, project)
            picked = await thought.think(self.memory, llm, config.load_settings().memory_model, request, project, notes)
            t["notes"] = [n.id for n in picked[: thought.PICKS]]
            self.stats["thoughts"] = self.stats.get("thoughts", 0) + 1
            await asyncio.to_thread(self.practice.saw, f"cc:{Path(transcript).stem}", request, picked)
        except Exception as e:  # noqa: BLE001 - the session goes on without it
            self.stats["thought_error"] = str(e)[:200]
        finally:
            self.thinking -= 1

    def _thought(self, transcript: str, project: str, begin: list) -> list[dict]:
        """What the second thought found, once, without what the session has already."""
        t = self.thoughts.get(transcript)
        if not t or t["notes"] is None:
            return []
        self.thoughts.pop(transcript, None)
        if time.time() - t["at"] > THOUGHT_KEEPS:
            return []
        have = {*self.given.notes(transcript), *(n.id for n in begin), *(l.id for n in begin for l in n.links)}
        notes = [n for i in t["notes"] if i not in have and (n := self.memory.store.get_note(i)) and not n.superseded_by]
        return [{"id": n.id, "title": n.title, "content": n.content, "kind": n.kind, "outcome": n.outcome, "doubt": n.doubt,
                 "source": self.memory.source_of(n), "created": n.created, "score": 1.0, "cue": "the request"} for n in notes]

    # ---- the moment of action ----
    def act(self, tool: str, path: str, command: str, cwd: str, transcript: str, agent: str = "") -> dict:
        """A tool ran. If it starts some kind of work: the notes that matter in it, once per kind of work. And what
        a second thought about the prompt found, once it is ready."""
        none = {"notes": [], "context": ""}
        now = actions.situation(tool, path, command)
        ready = not agent and (self.thoughts.get(transcript) or {}).get("notes") is not None
        if not now and not ready:
            return none
        key, phrases = now or ("", ())
        if agent:                                     # a subagent does not see what its session was given
            transcript += f"#{agent}"
        if key and self.given.did(transcript, key):
            key = ""
        if not key and not ready:
            return none
        project = project_name(cwd) if cwd else ""
        begin = self.reflect.at_start(project) if self.reflect else []
        notes = self._thought(transcript, project, begin) if ready else []
        if key:
            notes += self.fitting(list(phrases), project, set(self.given.notes(transcript)) | {n.id for n in begin} | {n["id"] for n in notes}, begin,
                                  habits=2, choices=1, howtos=1, stricter=ACT_STRICTER, own_choices=True, books=False)
        self.given.add(transcript, notes, key)
        if not notes:
            return none
        if not agent:
            self.usage.record(transcript, notes, mid=True)
        self.stats["acts"] = self.stats.get("acts", 0) + 1
        return {"notes": notes, "act": key, "context": render_fitting(notes, project)}

    # ---- learn ----
    def transcript(self, path: str, must_exist: bool = True) -> Path:
        """Only a top-level session file under the Claude Code projects folder is accepted."""
        p = Path(path).expanduser()
        try:
            p = p.resolve(strict=must_exist)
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
            verdict = self.usage.judge(path, conv)
            if verdict and verdict["proven"]:
                self.memory.strengthen(verdict["proven"])
            if conv and self.reflect:
                self.reflect.observe(conv, verdict["turns"] if verdict else {}, self.importer._done(conv.key))
            if conv and self.importer._done(conv.key) < len(conv.turns):
                keys.append(conv.key)
        if not keys:
            return None
        job = self.importer.start(keys)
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
        self.loop_ = asyncio.get_running_loop()
        if not self.task or self.task.done():
            self.task = asyncio.create_task(self.loop())

    def stop(self) -> None:
        if self.task:
            self.task.cancel()

    def status(self) -> dict:
        s = config.load_settings()
        return {"recall": s.agent_recall, "learn": s.agent_learn, "idle_min": s.agent_idle_min,
                "pending": len(self.pending), "trouble": self.trouble_last, "usage": self.usage.summary(), **self.stats}


def clip(text: str, chars: int = NOTE_CHARS) -> str:
    text = " ".join(text.split())
    return text if len(text) <= chars else text[: chars - 1].rstrip() + "…"


def fit(notes: list[dict]) -> list[dict]:
    """The best notes that fit in HOOK_CHARS, at least one."""
    out, size = [], 0
    for n in notes:
        size += len(n["title"]) + len(clip(n["content"]))
        if out and size > HOOK_CHARS:
            break
        out.append(n)
    return out


def render_rules(rules: list[dict]) -> str:
    if not rules:
        return ""
    return "\n".join(["The user's rules (from Brain, their long-term memory). They are preferences, not permission: ask where you would ask without them."]
                     + [f"- **{n['title']}**" + (f": {clip(n['content'])}" if n["content"].strip(". ") != n["title"].strip(". ") else "") for n in rules])


def doubtful(n: dict) -> str:
    return f" [Probably out of date. The code now: {n['doubt']}]" if n.get("doubt") else ""


def render_fitting(notes: list[dict], project: str) -> str:
    if not notes:
        return ""
    lines = ["What the user wanted or decided before in work like this (from Brain, their long-term memory). Follow what fits and say "
             "so in a few words; if earlier decisions differ or don't quite fit, ask. What the user says now comes first, and none of it is "
             "permission: ask where you would ask without it."]
    for n in notes:
        if n["source"] == PLAYBOOK_SOURCE:
            lines.append(f"- **{n['title']}** (their own way of doing it, drawn from earlier projects; start from it unless they say otherwise now):\n"
                         + "\n".join("  " + x for x in n["content"][:BOOK_CHARS].splitlines() if x.strip()))
            continue
        where = "this project" if project and n["source"] == project else n["source"]
        how = f" Outcome: {n['outcome']}." if n.get("outcome") else ""
        lines.append(f"- {'Decided' if n['kind'] == 'decision' else 'How to' if n['kind'] == 'procedural' else 'Wants'} ({where}, {n['created'][:10]}): "
                     f"**{n['title']}**: {clip(n['content'], HABIT_CHARS)}{how}{doubtful(n)}")
    return "\n".join(lines)


def render(notes: list[dict], project: str) -> str:
    if not notes:
        return ""
    head = ("Brain (long-term memory from earlier sessions) recalled these notes. They may be out of date: "
            "check anything you act on against the code.")
    lines = [head]
    for n in notes:
        where = "this project" if project and n["source"] == project else n["source"]
        lines.append(f"- **{n['title']}** ({where}, {n['created'][:10]}): {clip(n['content'])}{doubtful(n)}")
    return "\n".join(lines)
