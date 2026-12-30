"""A memory note and its markdown file.

Each note is data/memory/notes/<id>.md: YAML frontmatter (the source of truth for every
field) and the note's text, followed by a "Links" section of [[wikilinks]] so the folder
also reads well in Obsidian or any editor.

A folder with more than FLAT_MAX notes is split: a note then lives in a subfolder named after the last
two characters of its id (notes/3f/n-20261230-8a1c203f.md). Backups and file managers slow down with
hundreds of thousands of files in one folder. Links between notes go by name, so they still work.
"""
from __future__ import annotations

import os
import re
import secrets
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import yaml

# decision: a choice that was made, and why. rule: how the user wants things done, given to every session
# it applies to. A model never makes a rule out of one message: see reflect.py.
KINDS = ("episodic", "semantic", "procedural", "decision", "rule")
CUES_MAX = 6
PRACTICE_MAX = 24            # requests kept per note from practice
ID_RE = re.compile(r"^n-[0-9]{8}-[0-9a-f]{6,16}$")      # 6 characters until 2026-12-30, 8 since
FLAT_MAX = 20_000
SPLIT_MARK = ".split"                                     # in the notes folder: it has been split
Loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)    # the C versions are about ten times faster
Dumper = getattr(yaml, "CSafeDumper", yaml.SafeDumper)


def now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def new_id() -> str:
    """An id for a new note. MemorySystem.fresh_id() also checks that no note has it yet."""
    return f"n-{datetime.now(timezone.utc):%Y%m%d}-{secrets.token_hex(4)}"


@dataclass
class Link:
    id: str
    why: str = ""
    weight: float = 1.0
    by: str = "model"           # model: chosen for a reason | exact: a fact replaced or drawn from | similar: only close in meaning


def link_origin(why: str) -> str:
    """How a link from before `by` was recorded came about, told by its reason."""
    if why == "found close during sleep":
        return "similar"
    if why.startswith(("replaces an older fact", "replaced by a newer fact", "drawn from this episode", "a lasting fact drawn")):
        return "exact"
    return "model"


def clean_cues(cues: list) -> list[str]:
    """Short, without repeats, at most CUES_MAX."""
    out = dict.fromkeys(" ".join(str(c).split())[:120].strip(" .") for c in cues)
    return [c for c in out if c][:CUES_MAX]


@dataclass
class Note:
    id: str
    content: str
    title: str = ""
    kind: str = "semantic"
    keywords: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    context: str = ""
    links: list[Link] = field(default_factory=list)
    created: str = field(default_factory=now_iso)
    updated: str = field(default_factory=now_iso)
    last_accessed: str = field(default_factory=now_iso)
    access_count: int = 0
    strength: float = 1.0
    importance: float = 0.5
    source_chat: str = ""
    superseded_by: str = ""
    valid_until: str = ""                               # when a newer note replaced this fact
    history: list[dict] = field(default_factory=list)   # evolution log: {at, what}
    origin: dict = field(default_factory=dict)          # imported notes: {app, project, conversation, key, date}
    cues: list[str] | None = None                       # situations in which the note matters; None: not thought about yet
    lasting: bool = False                               # says how the user generally wants things done: may become a rule
    scope: str = ""                                     # rules: the project it holds in, "" everywhere
    outcome: str = ""                                   # decisions: how it turned out, when that is known
    practice: list[str] = field(default_factory=list)   # requests it should come up for, learned by practice (practice.py)
    doubt: str = ""                                     # it may be out of date: what the project's code says now (check.py)

    def to_dict(self) -> dict:
        d = asdict(self)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Note":
        links = []
        for l in d.get("links") or []:
            if isinstance(l, dict) and l.get("id"):
                links.append(Link(id=str(l["id"]), why=str(l.get("why", "")), weight=float(l.get("weight", 1.0)),
                                  by=l.get("by") if l.get("by") in ("model", "exact", "similar") else link_origin(str(l.get("why", "")))))
            elif isinstance(l, str):
                links.append(Link(id=l))
        kind = d.get("kind") if d.get("kind") in KINDS else "semantic"
        return cls(
            id=str(d["id"]),
            content=str(d.get("content", "")),
            title=str(d.get("title", "")),
            kind=kind,
            keywords=[str(x) for x in d.get("keywords") or []],
            tags=[str(x) for x in d.get("tags") or []],
            context=str(d.get("context", "")),
            links=links,
            created=str(d.get("created") or now_iso()),
            updated=str(d.get("updated") or now_iso()),
            last_accessed=str(d.get("last_accessed") or d.get("created") or now_iso()),
            access_count=int(d.get("access_count") or 0),
            strength=float(d.get("strength") if d.get("strength") is not None else 1.0),
            importance=float(d.get("importance") if d.get("importance") is not None else 0.5),
            source_chat=str(d.get("source_chat") or ""),
            superseded_by=str(d.get("superseded_by") or ""),
            valid_until=str(d.get("valid_until") or ""),
            history=list(d.get("history") or []),
            origin=dict(d.get("origin") or {}) if isinstance(d.get("origin"), dict) else {},
            cues=clean_cues(d["cues"]) if isinstance(d.get("cues"), list) else None,
            lasting=bool(d.get("lasting")),
            scope=str(d.get("scope") or ""),
            outcome=str(d.get("outcome") or ""),
            practice=[str(x) for x in d.get("practice") or []],
            doubt=str(d.get("doubt") or ""),
        )

    def link_ids(self) -> list[str]:
        return [l.id for l in self.links]

    def add_link(self, other: str, why: str = "") -> bool:
        if other == self.id:
            return False
        by = link_origin(why)
        for l in self.links:
            if l.id == other:
                if l.by != "similar" or by == "similar":
                    return False
                l.why, l.by = why, by             # a real reason takes the place of mere closeness
                return True
        self.links.append(Link(id=other, why=why, by=by))
        return True


REFLECTION_SOURCE = "Learned by reflection"
PLAYBOOK_SOURCE = "How we build things"


def source_of(n: Note) -> str:
    """Where a note came from, for filtering: a Claude Code project, claude.ai, or chats here."""
    o = n.origin or {}
    if o.get("app") == "reflection":
        return REFLECTION_SOURCE
    if o.get("app") == "playbook":
        return PLAYBOOK_SOURCE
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


def is_playbook(n: Note) -> bool:
    """A note on how the user and the assistant build one kind of thing, written during sleep (playbook.py)."""
    return (n.origin or {}).get("app") == "playbook"


def to_markdown(n: Note) -> str:
    meta = n.to_dict()
    body = meta.pop("content")
    meta["links"] = [{"id": l.id, "why": l.why, "weight": round(l.weight, 3), "by": l.by} for l in n.links]
    front = yaml.dump(meta, Dumper=Dumper, sort_keys=False, allow_unicode=True, width=1000).strip()
    out = [f"---\n{front}\n---", "", f"# {n.title or n.id}", "", body.strip(), ""]
    if n.links:
        out.append("## Links")
        out += [f"- [[{l.id}]]" + (f" {l.why}" if l.why else "") for l in n.links]
        out.append("")
    return "\n".join(out)


def from_markdown(text: str) -> Note:
    m = re.match(r"^---\r?\n(.*?)\r?\n---\r?\n?(.*)$", text, re.S)
    if not m:
        raise ValueError("no frontmatter")
    meta = yaml.load(m.group(1), Loader=Loader) or {}
    body = m.group(2)
    # the body is "# title", the content, then "## Links": keep just the content
    body = re.sub(r"^\s*# .*?\n", "", body, count=1)
    body = re.split(r"\n## Links\s*\n", body, maxsplit=1)[0]
    meta["content"] = body.strip()
    if "id" not in meta:
        raise ValueError("no id")
    return Note.from_dict(meta)


_split: dict[Path, bool] = {}


def is_split(notes_dir: Path) -> bool:
    if notes_dir not in _split:
        _split[notes_dir] = (notes_dir / SPLIT_MARK).exists()
    return _split[notes_dir]


def _places(notes_dir: Path, note_id: str) -> tuple[Path, Path]:
    if not ID_RE.match(note_id):
        raise ValueError(f"bad note id: {note_id!r}")
    return notes_dir / f"{note_id}.md", notes_dir / note_id[-2:] / f"{note_id}.md"


def note_path(notes_dir: Path, note_id: str) -> Path:
    """The note's file, or where to write it if there is none."""
    flat, deep = _places(notes_dir, note_id)
    if not is_split(notes_dir):
        return flat
    return flat if flat.exists() else deep          # put into the main folder by hand, or not moved yet


def scan(notes_dir: Path):
    """(id, path, file information) of every note file, without opening any."""
    folders = [notes_dir]
    while folders:
        with os.scandir(folders.pop()) as it:
            for e in it:
                if e.name.endswith(".md") and ID_RE.match(e.name[:-3]):
                    yield e.name[:-3], Path(e.path), e.stat()
                elif len(e.name) == 2 and re.fullmatch("[0-9a-f]{2}", e.name) and e.is_dir():
                    folders.append(Path(e.path))


def split_folder(notes_dir: Path) -> int:
    """Move the notes into subfolders. Stopped halfway it does no harm: notes are found in both places."""
    (notes_dir / SPLIT_MARK).write_text("Notes are in subfolders named after the end of their id.\n", encoding="utf-8")
    _split[notes_dir] = True
    moved = 0
    for note_id, path, _ in list(scan(notes_dir)):
        if path.parent == notes_dir:
            deep = _places(notes_dir, note_id)[1]
            deep.parent.mkdir(exist_ok=True)
            _replace(path, deep)
            moved += 1
    return moved


def _replace(src: Path, dst: Path, tries: int = 8) -> None:
    """os.replace, retried: on Windows a file that was just written is often held open for a moment
    (antivirus, the search indexer, an editor watching the folder) and replacing it fails."""
    for i in range(tries):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if i == tries - 1:
                raise
            time.sleep(0.02 * (2 ** i))          # 20 ms, 40 ms, ... about 2.5 s in all


def write_note(notes_dir: Path, n: Note) -> Path:
    p = note_path(notes_dir, n.id)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f"{p.name}.{os.getpid()}-{threading.get_ident()}.tmp")   # never shared by two writers
    try:
        tmp.write_text(to_markdown(n), encoding="utf-8")
        _replace(tmp, p)
    finally:
        tmp.unlink(missing_ok=True)
    return p


def read_note(notes_dir: Path, note_id: str) -> Note:
    return from_markdown(note_path(notes_dir, note_id).read_text(encoding="utf-8"))


def delete_note_file(notes_dir: Path, note_id: str) -> None:
    p = note_path(notes_dir, note_id)
    if p.exists():
        p.unlink()


def iter_notes(notes_dir: Path):
    """Every readable note in the folder; broken files are reported, not fatal."""
    bad = []
    for _, p, _ in sorted(scan(notes_dir), key=lambda x: x[0]):
        try:
            yield from_markdown(p.read_text(encoding="utf-8"))
        except Exception as e:  # noqa: BLE001 - a hand-edited file must not stop the index
            bad.append((p.name, str(e)))
    iter_notes.last_errors = bad


iter_notes.last_errors = []
