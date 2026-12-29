"""Import past conversations with Claude into long-term memory.

Sources
  * Claude Code: the transcripts it keeps in ~/.claude/projects/<project>/<session>.jsonl
  * claude.ai:   the export from Settings > Privacy > Export data (a zip with conversations.json)

Only what was said is kept: the messages the user typed and Claude's text replies. Tool calls and
their output, injected instructions, subagent reports, background-task notices, compaction summaries
and the copies a forked session makes are dropped, and anything that looks like a secret is redacted
before a model sees it.

Each conversation is cut into parts of about 24k characters, oldest conversation first. Per part:
  1. extract - the memory model writes notes from the part (several conversations at once)
  2. link    - one call decides links, merges and replacements for all of the part's notes against
               their nearest existing notes; parts are linked one at a time, so later notes see
               earlier ones and a newer fact can replace an older one
Progress is saved after every part in data/imports/state.json: a stopped or rate-limited import
picks up where it stopped, and importing again only reads what was said since.
"""
from __future__ import annotations

import asyncio
import io
import json
import os
import re
import time
import zipfile
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from . import config
from .llm import Evolution, Extraction, LinkChoice, LinkDecision, LLMError, NoteDraft, Usage, _fmt_note
from .notes import Note

CHUNK_CHARS = 24000
USER_MAX = 4000
ASSISTANT_MAX = 2500
WORKERS = 3
SECONDS_PER_PART = 20           # measured: one part (read + link) through Claude Code, three conversations at once
UPLOAD_MAX = 512 * 1024 * 1024
APPS = {"claude-code": "Claude Code", "claude.ai": "claude.ai"}


def projects_root() -> Path:
    return Path(os.environ.get("BRAIN_CLAUDE_PROJECTS") or Path.home() / ".claude" / "projects")


# ---------------- secrets ----------------
SECRETS = [
    (re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----", re.S), "[private key removed]"),
    (re.compile(r"\bsk-ant-[A-Za-z0-9_\-]{16,}"), "[api key removed]"),
    (re.compile(r"\b(?:sk|rk|pk)-(?:live|test|proj)?[-_]?[A-Za-z0-9]{20,}"), "[api key removed]"),
    (re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}|\bgithub_pat_[A-Za-z0-9_]{20,}"), "[token removed]"),
    (re.compile(r"\bglpat-[A-Za-z0-9_\-]{16,}"), "[token removed]"),
    (re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}"), "[token removed]"),
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "[aws key removed]"),
    (re.compile(r"\bAIza[0-9A-Za-z_\-]{30,}"), "[api key removed]"),
    (re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}"), "[token removed]"),
    (re.compile(r"(?i)\b(bearer)\s+[A-Za-z0-9._~+/=-]{20,}"), r"\1 [token removed]"),
    (re.compile(r"(://[^\s:/@]+):[^\s@/]+@"), r"\1:[password removed]@"),
    (re.compile(r"(?i)\b([A-Z0-9_]*(?:password|passwd|pwd|secret|token|api[_-]?key|access[_-]?key|client[_-]?secret)[A-Z0-9_]*)"
                r"(\s*[:=]\s*[\"']?)([^\s\"',;]{6,})"), r"\1\2[removed]"),
]


def redact(text: str) -> str:
    for rx, repl in SECRETS:
        text = rx.sub(repl, text)
    return text


# ---------------- conversations ----------------
@dataclass
class Turn:
    ts: str
    user: str
    assistant: str = ""
    label: str = "User"           # "Memory file" for claude.ai's own memory notes


@dataclass
class Conversation:
    key: str                      # cc:<session id> | web:<conversation uuid>
    app: str                      # claude-code | claude.ai
    project: str
    title: str
    turns: list[Turn] = field(default_factory=list)
    source: str = ""              # the file it was read from

    @property
    def started(self) -> str:
        return self.turns[0].ts if self.turns else ""

    @property
    def updated(self) -> str:
        return self.turns[-1].ts if self.turns else ""


INJECTED = re.compile(r"<(system-reminder|ide_[a-z_]+|local-command-[a-z]+|command-[a-z]+)>.*?</\1>", re.S)
SKIP_USER = re.compile(r"^\s*(\[Request interrupted|Caveat: The messages below|<command-|<local-command|<task-notification)")


def _text(content) -> str:
    if isinstance(content, str):
        return content
    parts = []
    for b in content or []:
        if isinstance(b, dict) and b.get("type") == "text" and isinstance(b.get("text"), str):
            parts.append(b["text"])
    return "\n\n".join(parts)


def _has_tool_result(content) -> bool:
    return isinstance(content, list) and any(isinstance(b, dict) and b.get("type") == "tool_result" for b in content)


def project_name(cwd: str) -> str:
    """The git repository the session ran in (clones of one repo share a name), else its folder."""
    if not cwd:
        return "unknown"
    p = Path(cwd)
    for d in (p, *p.parents):
        try:
            if (d / ".git").exists():
                return re.sub(r"^\d+-", "", d.name) or d.name     # numbered clones: 3-shop-api
        except OSError:
            break
    return p.name or "unknown"


def is_scratch(cwd: str) -> bool:
    c = (cwd or "").replace("\\", "/").lower()
    return "/appdata/local/temp/" in c or c.startswith("/tmp/") or "/scratchpad" in c


def parse_claude_code(path: Path) -> Conversation | None:
    """One Claude Code session file -> what the user typed and Claude's text replies, in order."""
    custom = ai = ""
    cwd = ""
    seen: set[str] = set()
    turns: list[Turn] = []
    cur: Turn | None = None
    sid = path.stem
    try:
        fh = path.open(encoding="utf-8", errors="replace")
    except OSError:
        return None
    with fh:
        for line in fh:
            if '"type"' not in line:
                continue
            try:
                e = json.loads(line)
            except ValueError:
                continue
            t = e.get("type")
            if t == "custom-title":
                custom = str(e.get("customTitle") or custom)
                continue
            if t == "ai-title":
                ai = str(e.get("aiTitle") or ai)
                continue
            if t not in ("user", "assistant") or e.get("isSidechain") or e.get("forkedFrom"):
                continue
            uid = e.get("uuid") or ""
            if uid in seen:
                continue
            seen.add(uid)
            cwd = cwd or e.get("cwd") or ""        # where the session started names the project
            sid = e.get("sessionId") or sid
            content = (e.get("message") or {}).get("content")
            if t == "user":
                kind = (e.get("origin") or {}).get("kind") or e.get("turnOrigin")
                if e.get("isMeta") or e.get("isCompactSummary") or _has_tool_result(content):
                    continue
                if kind not in (None, "human"):
                    continue          # scripted (sdk), other sessions (peer), task notifications
                txt = INJECTED.sub("", _text(content)).strip()
                if not txt or SKIP_USER.match(txt):
                    continue
                cur = Turn(str(e.get("timestamp") or ""), txt)
                turns.append(cur)
            elif cur is not None:
                txt = _text(content).strip()
                if txt:
                    cur.assistant = f"{cur.assistant}\n\n{txt}" if cur.assistant else txt
    if not turns or is_scratch(cwd):
        return None
    title = custom or ai or " ".join(turns[0].user.split()[:10])
    return Conversation(f"cc:{sid}", "claude-code", project_name(cwd), title[:120], turns, str(path))


def parse_claude_ai(data) -> list[Conversation]:
    """conversations.json from a claude.ai export -> conversations."""
    out = []
    for c in data if isinstance(data, list) else []:
        if not isinstance(c, dict) or not c.get("uuid"):
            continue
        turns: list[Turn] = []
        cur: Turn | None = None
        for m in c.get("chat_messages") or []:
            if not isinstance(m, dict):
                continue
            txt = _text(m.get("content")) or str(m.get("text") or "")
            names = [str(a.get("file_name")) for a in (m.get("attachments") or []) + (m.get("files") or [])
                     if isinstance(a, dict) and a.get("file_name")]
            ts = str(m.get("created_at") or c.get("created_at") or "")
            if m.get("sender") == "human":
                if names:
                    txt = f"{txt}\n[attached: {', '.join(names[:8])}]".strip()
                if not txt.strip():
                    continue
                cur = Turn(ts, txt.strip())
                turns.append(cur)
            elif m.get("sender") == "assistant" and cur is not None and txt.strip():
                cur.assistant = f"{cur.assistant}\n\n{txt.strip()}" if cur.assistant else txt.strip()
        if not turns:
            continue
        title = str(c.get("name") or "").strip() or " ".join(turns[0].user.split()[:10])
        proj = c.get("project") if isinstance(c.get("project"), dict) else {}
        out.append(Conversation(f"web:{c['uuid']}", "claude.ai", str(proj.get("name") or "claude.ai"), title[:120], turns))
    return out


def parse_memories(data, ts_default: str = "") -> list[Conversation]:
    """memories/<account>.json from a claude.ai export: the notes claude.ai's memory keeps about the user."""
    out = []
    for f in (data or {}).get("memory_files") or [] if isinstance(data, dict) else []:
        if not isinstance(f, dict) or not str(f.get("content") or "").strip():
            continue
        path = str(f.get("path") or "memory.md")
        ts = str(f.get("updated_at") or ts_default)
        out.append(Conversation(f"mem:{path}", "claude.ai", "claude.ai memory", path,
                                [Turn(ts, str(f["content"]).strip(), label="Memory file")]))
    return out


def parse_design_chat(data) -> list[Conversation]:
    """design_chats/<uuid>.json from a claude.ai export (Claude Design): the text of each message."""
    if not isinstance(data, dict) or not data.get("uuid"):
        return []
    turns: list[Turn] = []
    cur: Turn | None = None
    for m in data.get("messages") or []:
        if not isinstance(m, dict):
            continue
        c = m.get("content") if isinstance(m.get("content"), dict) else {}
        txt = c.get("content") if isinstance(c.get("content"), str) else ""
        if not txt.strip():
            txt = "\n\n".join(b.get("text", "") for b in c.get("contentBlocks") or []
                               if isinstance(b, dict) and b.get("type") == "text" and isinstance(b.get("text"), str))
        txt = txt.strip()
        ts = str(m.get("created_at") or c.get("timestamp") or data.get("created_at") or "")
        role = m.get("role") or c.get("role")
        if role == "user" and txt:
            cur = Turn(ts, txt)
            turns.append(cur)
        elif role == "assistant" and cur is not None and txt:
            cur.assistant = f"{cur.assistant}\n\n{txt}" if cur.assistant else txt
    if not turns:
        return []
    proj = data.get("project") if isinstance(data.get("project"), dict) else {}
    name = str(proj.get("name") or "").strip()
    title = str(data.get("title") or "").strip()
    title = name if (not title or title.lower() == "chat") and name else title or " ".join(turns[0].user.split()[:10])
    return [Conversation(f"design:{data['uuid']}", "claude.ai", f"Claude Design · {name}" if name else "Claude Design",
                         title[:120], turns)]


def read_export(path: Path) -> list[Conversation]:
    """A claude.ai export: one of its zips (chats, memories, design chats), or conversations.json from it.
    Other parts of the export (billing, login history, artifacts, time spent) are not read."""
    convs: list[Conversation] = []
    if zipfile.is_zipfile(path):
        found = False
        with zipfile.ZipFile(path) as z:
            for n in z.namelist():
                base, top = n.rsplit("/", 1)[-1], n.split("/", 1)[0]
                if not base.endswith(".json"):
                    continue
                kind = ("chats" if base == "conversations.json" else "memories" if top == "memories"
                        else "design" if top == "design_chats" else None)
                if kind is None:
                    continue
                found = True
                with z.open(n) as f:
                    try:
                        data = json.load(io.TextIOWrapper(f, encoding="utf-8"))
                    except ValueError:
                        raise ValueError(f"{n} in this zip isn't valid JSON.") from None
                if kind == "chats":
                    if not isinstance(data, list):
                        raise ValueError("This isn't a claude.ai export: conversations.json should hold a list of conversations.")
                    convs += parse_claude_ai(data)
                elif kind == "memories":
                    convs += parse_memories(data)
                else:
                    convs += parse_design_chat(data)
        if not found:
            raise ValueError("This zip has no conversations.json, memories or design chats. Use the export from "
                             "claude.ai: Settings → Privacy → Export data.")
    else:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, ValueError):
            raise ValueError("This isn't a claude.ai export: expected a .zip or conversations.json.") from None
        if not isinstance(data, list):
            raise ValueError("This isn't a claude.ai export: conversations.json should hold a list of conversations.")
        convs = parse_claude_ai(data)
    for c in convs:
        c.source = str(path)
    return convs


# ---------------- parts ----------------
def clip(text: str, limit: int, head_share: float = 0.75) -> str:
    text = text.strip()
    if len(text) <= limit:
        return text
    head = int(limit * head_share)
    tail = limit - head
    return f"{text[:head].rstrip()}\n[… {len(text) - limit} characters left out …]\n{text[-tail:].lstrip()}"


def local_time(ts: str) -> str:
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00")).astimezone().strftime("%Y-%m-%d %H:%M")
    except (ValueError, AttributeError):
        return ts[:16]


def render_turn(t: Turn) -> str:
    when = local_time(t.ts)
    out = f"[{when}] {t.label}: {clip(redact(t.user), USER_MAX)}"
    if t.assistant:
        # Claude Code replies run long; the end of a turn usually says what was found and done
        out += f"\n[{when}] Claude: {clip(redact(t.assistant), ASSISTANT_MAX, head_share=0.3)}"
    return out


@dataclass
class Part:
    end: int                      # turns imported once this part is done
    text: str
    ts: str                       # when it was said (its first turn)
    start: int = 0


def parts_of(conv: Conversation, start: int = 0) -> list[Part]:
    out: list[Part] = []
    buf: list[str] = []
    size = 0
    first = start
    for i in range(start, len(conv.turns)):
        r = render_turn(conv.turns[i])
        if buf and size + len(r) > CHUNK_CHARS:
            out.append(Part(i, "\n\n".join(buf), conv.turns[first].ts, first))
            buf, size = [], 0
        if not buf:
            first = i
        buf.append(r)
        size += len(r) + 2
    if buf:
        out.append(Part(len(conv.turns), "\n\n".join(buf), conv.turns[first].ts, first))
    return out


def iso(ts: str) -> str:
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00")).replace(microsecond=0).isoformat()
    except (ValueError, AttributeError):
        return ""


# ---------------- prompts ----------------
HISTORY_PROMPT = """You are building the long-term memory of a personal assistant from the user's \
past conversations with Claude. Below is part {part} of {parts} of one conversation from {where}, \
titled "{title}". Each line starts with when it was said. Today is {today}.

Write memory notes for what will be worth remembering in future conversations with this user:
- who they are: name, role, work, places, people, anything personal they shared
- their projects: names, purpose, tech stack, architecture, decisions and the reasons for them
- their goals, plans and important events, with absolute dates
- how they like to work and how they want the assistant to behave: preferences, corrections, \
feedback they gave
- problems they ran into and how each was solved, when the same problem is likely to come back
- conclusions and recommendations that came out of the conversation

Rules:
- Each note holds one idea and must stand alone: name the project or thing, call the person \
"the user", replace pronouns and relative dates ("yesterday", "this week") with names and dates.
- Write in English, keeping names, product names and technical terms as they are.
- Skip routine step-by-step work, tool output, code listings, file contents, temporary states \
("the tests pass now"), runtime details that change (process ids, which server is running, \
branch or PR status), plans whose outcome isn't shown, and general knowledge any assistant has.
- Never put secrets in a note: passwords, API keys, tokens, private links, or "[removed]" markers.
- Prefer a few rich notes to many thin ones: at most 12 for this part, and none when nothing is \
worth keeping.
- Skip what <known_notes> already says.
- kind: "episodic" for an event at a time, "semantic" for a lasting fact, "procedural" for how to \
do something or how the user wants things done. keywords: 3-7 specific words; tags: 1-4 broad \
categories (the project name is a good one); context: one sentence on what the note is about and \
why it matters; title: at most 8 words; importance: 0 to 1.

<known_notes>
{known}
</known_notes>

<conversation>
{text}
</conversation>"""

BATCH_LINK_PROMPT = """New notes, all from one conversation, are being added to a Zettelkasten-style \
memory. Each new note lists its candidates: the existing notes most similar to it, shown in full \
under <existing_notes>. New notes can also link to each other: refer to one as new-<number>.

<new_notes>
{new}
</new_notes>

<existing_notes>
{existing}
</existing_notes>

Return one decision per new note, with its number in "draft":
- action: "add" if it is new information; "merge" if a candidate already says the same thing \
(give target_id and merged_content that combines both); "supersede" if it replaces an outdated \
fact in a candidate, such as a changed plan or a newer version of a decision (give target_id); \
"skip" if it adds nothing. Use "" for target_id and merged_content when they don't apply.
- links: candidates, and other new notes (new-<number>), that are meaningfully related to it \
(same person, project, place, cause or topic), each with a short reason. Unrelated notes get no link.
- evolve: for linked candidates whose meaning changes in light of the new note, an updated context \
sentence and tag list. Leave out candidates that don't need changing.
Only use ids from that note's own candidates, or new-<number> of another new note. Merge, \
supersede and evolve apply to candidates only."""


class DraftDecision(BaseModel):
    draft: int
    action: Literal["add", "merge", "supersede", "skip"]
    target_id: str
    merged_content: str
    links: list[LinkChoice]
    evolve: list[Evolution]


class BatchLinks(BaseModel):
    decisions: list[DraftDecision]


# ---------------- the importer ----------------
class Importer:
    def __init__(self, memory, store, llm_of):
        self.memory = memory
        self.store = store
        self.llm_of = llm_of                      # () -> the LLM the app uses now
        self.dir = config.DATA_DIR / "imports"
        self.uploads = self.dir / "uploads"
        self.state_path = self.dir / "state.json"
        self.state = self._load_state()
        self.job: dict | None = None
        self.task: asyncio.Task | None = None
        self._cache: dict[str, tuple[float, int, list[Conversation]]] = {}

    # ---- state ----
    def _load_state(self) -> dict:
        try:
            d = json.loads(self.state_path.read_text(encoding="utf-8"))
            if isinstance(d.get("conversations"), dict):
                return d
        except (OSError, ValueError):
            pass
        return {"conversations": {}}

    def _save_state(self) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, indent=1), encoding="utf-8")
        os.replace(tmp, self.state_path)

    # ---- reading the sources ----
    def _cached(self, path: Path, read) -> list[Conversation]:
        try:
            st = path.stat()
        except OSError:
            return []
        hit = self._cache.get(str(path))
        if hit and hit[0] == st.st_mtime and hit[1] == st.st_size:
            return hit[2]
        try:
            convs = read(path)
        except Exception:  # noqa: BLE001 - one unreadable file must not hide the others
            convs = []
        self._cache[str(path)] = (st.st_mtime, st.st_size, convs)
        return convs

    def scan(self) -> list[Conversation]:
        convs: list[Conversation] = []
        root = projects_root()
        if root.is_dir():
            for p in sorted(root.glob("*/*.jsonl")):
                convs += self._cached(p, lambda q: [c] if (c := parse_claude_code(q)) else [])
        if self.uploads.is_dir():
            for p in sorted(self.uploads.iterdir()):
                if p.is_file():
                    convs += self._cached(p, read_export)
        # the same chat can sit in two exports: keep the longest copy
        best: dict[str, Conversation] = {}
        for c in convs:
            if c.key not in best or len(c.turns) > len(best[c.key].turns):
                best[c.key] = c
        return sorted(best.values(), key=lambda c: c.started)

    def _done(self, key: str) -> int:
        return int((self.state["conversations"].get(key) or {}).get("turns") or 0)

    def sources(self) -> dict:
        convs = self.scan()
        groups: dict[tuple[str, str], dict] = {}
        for c in convs:
            g = groups.setdefault((c.app, c.project), {"app": c.app, "project": c.project, "conversations": []})
            done = min(self._done(c.key), len(c.turns))
            st = self.state["conversations"].get(c.key) or {}
            g["conversations"].append({
                "key": c.key, "title": c.title, "started": c.started, "updated": c.updated,
                "turns": len(c.turns), "done": done, "new": len(c.turns) - done,
                "notes": len(st.get("notes") or []), "parts": len(parts_of(c, done)) if done < len(c.turns) else 0,
            })
        out = sorted(groups.values(), key=lambda g: (g["app"] != "claude-code", g["project"].lower()))
        uploads = []
        if self.uploads.is_dir():
            for p in sorted(self.uploads.iterdir()):
                if p.is_file():
                    n = len(self._cached(p, read_export))
                    uploads.append({"name": p.name, "size": p.stat().st_size, "conversations": n})
        return {"groups": out, "uploads": uploads, "claude_code_root": str(projects_root()),
                "claude_code_found": projects_root().is_dir(), "imported_notes": self.imported_count()}

    def imported_count(self) -> int:
        return sum(len(v.get("notes") or []) for v in self.state["conversations"].values())

    def plan(self, keys: list[str] | None) -> list[tuple[Conversation, list[Part]]]:
        want = set(keys) if keys is not None else None
        out = []
        for c in self.scan():
            if want is not None and c.key not in want:
                continue
            done = self._done(c.key)
            if done < len(c.turns):
                out.append((c, parts_of(c, done)))
        return out

    @staticmethod
    def estimate(plan) -> dict:
        parts = sum(len(p) for _, p in plan)
        calls = parts * 2
        return {"conversations": len(plan), "parts": parts, "calls": calls,
                "characters": sum(len(x.text) for _, ps in plan for x in ps),
                "minutes": max(1, round(parts * SECONDS_PER_PART / 60)) if parts else 0}

    # ---- uploads ----
    def add_upload(self, name: str, tmp: Path) -> dict:
        safe = re.sub(r"[^A-Za-z0-9._ -]+", "_", Path(name).name).strip(" .") or "export.zip"
        try:
            convs = read_export(tmp)
        except (ValueError, zipfile.BadZipFile, OSError) as e:
            tmp.unlink(missing_ok=True)
            raise ValueError(str(e)) from None
        self.uploads.mkdir(parents=True, exist_ok=True)
        dest = self.uploads / safe
        i = 1
        while dest.exists():
            dest = self.uploads / f"{Path(safe).stem}-{i}{Path(safe).suffix}"
            i += 1
        os.replace(tmp, dest)
        return {"name": dest.name, "conversations": len(convs)}

    def remove_upload(self, name: str) -> bool:
        p = self.uploads / Path(name).name
        if p.is_file() and p.parent == self.uploads:
            p.unlink()
            self._cache.pop(str(p), None)
            return True
        return False

    # ---- forgetting what was imported ----
    def forget(self, keys: list[str] | None) -> dict:
        if self.running():
            raise RuntimeError("busy")
        convs = self.state["conversations"]
        targets = list(convs) if keys is None else [k for k in keys if k in convs]
        removed = 0
        for k in targets:
            for nid in convs[k].get("notes") or []:
                if self.memory.delete(nid):
                    removed += 1
            del convs[k]
        # notes another conversation merged into stay; only notes this import created go
        self._save_state()
        return {"conversations": len(targets), "notes": removed}

    # ---- the job ----
    def running(self) -> bool:
        return bool(self.task and not self.task.done())

    def status(self) -> dict | None:
        return self.job

    def stop(self) -> bool:
        if self.running():
            self.task.cancel()
            return True
        return False

    def start(self, keys: list[str] | None, review: bool = False) -> dict:
        """review: the notes were learned on their own (from Claude Code sessions in the background),
        so they are marked for the user to look at; they are used for recall right away."""
        if self.running():
            raise RuntimeError("busy")
        plan = self.plan(keys)
        llm = self.llm_of()
        s = config.load_settings()
        est = self.estimate(plan)
        self.job = {
            "status": "running" if plan else "done", "started": time.time(), "finished": None if plan else time.time(),
            "mode": llm.mode, "model": "demo" if llm.mode == "demo" else s.memory_model, "estimate": est,
            "conversations": {"done": 0, "total": len(plan)}, "parts": {"done": 0, "total": est["parts"], "failed": 0},
            "notes": {"created": 0, "merged": 0, "superseded": 0, "skipped": 0, "links": 0},
            "tokens": {"input": 0, "output": 0}, "current": [], "log": [], "error": None,
            "review": review,
        }
        if plan:
            self.task = asyncio.create_task(self._run(plan, llm, s))
        return self.job

    def _log(self, item: dict) -> None:
        item["at"] = time.time()
        self.job["log"].append(item)
        del self.job["log"][:-80]

    async def _run(self, plan, llm, s) -> None:
        job = self.job
        queue: asyncio.Queue = asyncio.Queue()
        for item in plan:
            queue.put_nowait(item)
        link_lock = asyncio.Lock()
        model = s.memory_model

        async def worker():
            while True:
                try:
                    conv, parts = queue.get_nowait()
                except asyncio.QueueEmpty:
                    return
                await self._conversation(conv, parts, llm, model, s, link_lock)
                job["conversations"]["done"] += 1

        try:
            workers = [asyncio.create_task(worker()) for _ in range(min(WORKERS, len(plan)))]
            try:
                await asyncio.gather(*workers)
            except BaseException:
                for w in workers:
                    w.cancel()
                await asyncio.gather(*workers, return_exceptions=True)
                raise
            job["status"] = "done"
        except asyncio.CancelledError:
            job["status"] = "stopped"
        except LLMError as e:
            job["status"] = "paused" if e.kind in ("rate_limit", "overloaded") else "error"
            job["error"] = e.message
        except Exception as e:  # noqa: BLE001
            job["status"] = "error"
            job["error"] = f"{type(e).__name__}: {e}"
        finally:
            job["finished"] = time.time()
            job["current"] = []
            self._save_state()

    async def _conversation(self, conv: Conversation, parts: list[Part], llm, model: str, s, link_lock) -> None:
        job = self.job
        st = self.state["conversations"].setdefault(conv.key, {"turns": 0, "notes": []})
        st.update({"app": conv.app, "project": conv.project, "title": conv.title})
        known = [n for n in (self.store.get_note(i) for i in st["notes"][-25:]) if n]
        cur = {"key": conv.key, "title": conv.title, "app": conv.app, "project": conv.project, "part": 0, "parts": len(parts)}
        job["current"].append(cur)
        try:
            for i, part in enumerate(parts, 1):
                cur["part"] = i
                cur["step"] = "reading"
                err = "the model returned no usable notes"
                try:
                    drafts = await self._extract(llm, model, conv, part, i, len(parts), known)
                except LLMError as e:
                    if e.kind in ("rate_limit", "overloaded", "auth", "not_found", "bad_request"):
                        raise
                    drafts, err = None, e.message
                if drafts is None:
                    job["parts"]["failed"] += 1
                    self._log({"type": "failed", "conversation": conv.title, "part": i, "error": err})
                    drafts = []
                cur["step"] = "waiting to link" if link_lock.locked() else "linking"
                async with link_lock:
                    cur["step"] = "linking"
                    created = await self._link(llm, model, conv, part, drafts, s)
                st["turns"] = part.end
                st["notes"] += [n.id for n in created]
                st["at"] = time.time()
                self._save_state()
                known = (known + created)[-25:]
                job["parts"]["done"] += 1
        finally:
            job["current"] = [c for c in job["current"] if c is not cur]

    async def _extract(self, llm, model, conv, part, i, n, known) -> list[NoteDraft] | None:
        if llm.mode == "demo":
            drafts: list[NoteDraft] = []
            for t in conv.turns[part.start:part.end]:
                if len(drafts) < 12:
                    got, _ = await llm.extract_notes(redact(t.user)[:USER_MAX], "", known, model)
                    drafts += got
            return drafts[:12]
        if conv.key.startswith("mem:"):
            where = ("claude.ai's own memory: a note Claude kept about the user (not a conversation; "
                     "every fact in it is about the user)")
        elif conv.app == "claude-code":
            where = f"Claude Code, in the project {conv.project}"
        else:
            where = "claude.ai" + (f", in the project {conv.project}" if conv.project != "claude.ai" else "")
        prompt = HISTORY_PROMPT.format(
            part=i, parts=n, where=where, title=conv.title, today=datetime.now().strftime("%A %d %B %Y"),
            known="\n\n".join(f"- {k.title}: {k.content}" for k in known) or "(none)", text=part.text)
        out, u = await llm._structured(prompt, Extraction, model)
        self._usage(u)
        if out is None:
            return None
        return [d for d in out.notes if d.content.strip()][:12]

    def _usage(self, u: Usage) -> None:
        self.job["tokens"]["input"] += u.input_tokens + u.cache_read_tokens + u.cache_write_tokens
        self.job["tokens"]["output"] += u.output_tokens

    async def _link(self, llm, model, conv, part, drafts: list[NoteDraft], s) -> list[Note]:
        if not drafts:
            return []
        job = self.job
        for d in drafts:                    # the model was told not to, but make sure
            d.content, d.title, d.context = redact(d.content), redact(d.title), redact(d.context)
        vecs = await asyncio.to_thread(self.memory.embedder.embed, [self.memory._embed_text(d) for d in drafts])
        cands = [self.memory.candidates(v, s.link_k) for v in vecs]
        decisions: dict[int, LinkDecision] = {}
        siblings: list[tuple[int, int, str]] = []          # links between notes of this part
        if llm.mode == "demo":
            for i, (d, c) in enumerate(zip(drafts, cands)):
                if c:
                    decisions[i], _ = await llm.decide_links(d, c, model, threshold=self.memory.link_threshold())
            t = self.memory.link_threshold() + 0.1
            siblings = [(i, j, "same conversation") for i in range(len(drafts)) for j in range(i + 1, len(drafts))
                        if float(vecs[i] @ vecs[j]) >= t]
        elif any(cands) or len(drafts) > 1:
            decisions, siblings = await self._batch_links(llm, model, drafts, cands)
        origin = {"app": conv.app, "project": conv.project, "conversation": conv.title, "key": conv.key,
                  "date": iso(part.ts)}
        if self.job.get("review"):
            origin["review"] = "pending"
        made: dict[int, str] = {}
        logged: dict[int, dict] = {}
        for i, (d, v, c) in enumerate(zip(drafts, vecs, cands)):
            events = await asyncio.to_thread(self.memory.apply_draft, d, v, c, decisions.get(i), f"import:{conv.key}",
                                             s.evolution, iso(part.ts) or None, origin)
            for ev in events:
                t = ev["type"]
                if t == "created":
                    job["notes"]["created"] += 1
                    job["notes"]["links"] += len(ev.get("links") or [])
                    made[i] = ev["id"]
                elif t in ("merged", "superseded", "skipped"):
                    job["notes"][t] += 1
                if t in ("created", "merged", "superseded"):
                    item = {"type": t, "id": ev.get("id"), "title": ev.get("title"), "conversation": conv.title,
                            "app": conv.app, "links": len(ev.get("links") or [])}
                    if t == "created":
                        logged[i] = item
                    self._log(item)
        await asyncio.to_thread(self._link_siblings, siblings, made, logged)
        return [n for n in (self.store.get_note(made[i]) for i in sorted(made)) if n]

    def _link_siblings(self, siblings, made: dict[int, str], logged: dict[int, dict]) -> None:
        for i, j, why in siblings:
            if i == j or i not in made or j not in made:
                continue
            a, b = self.store.get_note(made[i]), self.store.get_note(made[j])
            if not a or not b:
                continue
            if a.add_link(b.id, why[:200]):
                b.add_link(a.id, why[:200])
                self.memory.save(a)
                self.memory.save(b)
                self.job["notes"]["links"] += 1
                for k in (i, j):
                    if k in logged:
                        logged[k]["links"] += 1

    async def _batch_links(self, llm, model, drafts, cands) -> tuple[dict[int, LinkDecision], list[tuple[int, int, str]]]:
        pool: dict[str, Note] = {}
        new = []
        for i, (d, cs) in enumerate(zip(drafts, cands)):
            for n, _ in cs:
                pool[n.id] = n
            new.append(f"[new-{i}] title: {d.title}\nkind: {d.kind}\ncontent: {d.content}\ncontext: {d.context}\n"
                       f"keywords: {', '.join(d.keywords)}\ncandidates: {', '.join(n.id for n, _ in cs) or '(none)'}")
        prompt = BATCH_LINK_PROMPT.format(new="\n\n".join(new),
                                          existing="\n\n".join(_fmt_note(n) for n in pool.values()) or "(none)")
        out, u = await llm._structured(prompt, BatchLinks, model)
        self._usage(u)
        if out is None:
            return {}, []
        res: dict[int, LinkDecision] = {}
        sib: list[tuple[int, int, str]] = []
        for dd in out.decisions:
            if not 0 <= dd.draft < len(drafts):
                continue
            ok = {n.id for n, _ in cands[dd.draft]}
            for l in dd.links:
                m = re.fullmatch(r"\[?new-(\d+)\]?", l.id.strip())
                if m and int(m.group(1)) < len(drafts):
                    sib.append((dd.draft, int(m.group(1)), l.why))
            action = dd.action if ok or dd.action in ("add", "skip") else "add"
            res[dd.draft] = LinkDecision(
                action=action, target_id=dd.target_id if dd.target_id in ok else "",
                merged_content=dd.merged_content, links=[l for l in dd.links if l.id in ok],
                evolve=[e for e in dd.evolve if e.id in ok])
        return res, sib
