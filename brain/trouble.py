"""Approved troubleshooting cases from the Agents platform, as notes.

The platform keeps cases of problems fixed with the user's help (see its trouble.js):
  ~/.pipeline/repos/<owner>__<repo>.troubleshooting/T-NNN.md   one repository's cases
  ~/.pipeline/troubleshooting/M-NNN.md                         this PC and its tools
Each is a header (--- key: value ---) plus ## Checks, ## Cause and ## Fix.

Only approved cases are read, and nothing is ever written back. Each becomes one procedural note
(title, cause, fix), so the fix comes up in recall, from the hook or the chat, like any memory.
No model is used: the case is already written. A changed case updates its note; a case that is
no longer approved (retired, back to draft) or gone removes it. $BRAIN_TROUBLE_ROOT moves the
root (tests point it elsewhere).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

from . import config
from . import notes as N
from .notes import Note

STATE = "trouble.json"
SECTION = re.compile(r"^## +(.+?)\s*$", re.M)


def root() -> Path:
    return Path(os.environ.get("BRAIN_TROUBLE_ROOT") or Path.home() / ".pipeline")


def parse_case(path: Path) -> dict | None:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return None
    if not text.startswith("---"):
        return None
    try:
        _, head, body = text.split("---", 2)
    except ValueError:
        return None
    meta = {}          # flat "key: value" lines (the platform writes titles with bare colons, so not YAML)
    for line in head.splitlines():
        m = re.match(r"^([A-Za-z_]+):\s*(.*)$", line)
        if m:
            meta[m.group(1)] = m.group(2).strip().strip('"\'')
    parts = SECTION.split(body)
    sections = {parts[i].strip().lower(): parts[i + 1].strip() for i in range(1, len(parts) - 1, 2)}
    return {"meta": meta, "sections": sections}


def cases() -> list[dict]:
    """Every approved case: {key, id, project, title, cause, fix, created}."""
    out = []
    r = root()
    spots = [(p, "this PC") for p in sorted((r / "troubleshooting").glob("M-*.md"))]
    for d in sorted((r / "repos").glob("*.troubleshooting")):
        repo = d.name[: -len(".troubleshooting")].split("__")[-1]
        spots += [(p, repo) for p in sorted(d.glob("T-*.md"))]
    for p, project in spots:
        c = parse_case(p)
        if not c or str(c["meta"].get("status", "")).lower() != "approved":
            continue
        m, s = c["meta"], c["sections"]
        cid = str(m.get("id") or p.stem)
        out.append({"key": f"trouble:{project}:{cid}", "id": cid, "project": project,
                    "title": str(m.get("title") or cid)[:200], "where": str(m.get("where") or ""),
                    "cause": s.get("cause", ""), "fix": s.get("fix", ""), "created": str(m.get("created") or "")})
    return out


def note_text(c: dict) -> str:
    where = f" Where: {c['where']}." if c["where"] else ""
    return f"Known problem: {c['title']}.{where}\n\nCause: {c['cause']}\n\nFix: {c['fix']}"[:7000]


def _hash(c: dict) -> str:
    return hashlib.sha1(note_text(c).encode()).hexdigest()[:16]


class TroubleSync:
    def __init__(self, memory):
        self.memory = memory
        self.path = config.DATA_DIR / "imports" / STATE

    def _load(self) -> dict:
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except (FileNotFoundError, ValueError):
            return {}

    def _save(self, st: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(st, indent=1), encoding="utf-8")

    def sync(self) -> dict:
        st = self._load()
        found = {c["key"]: c for c in cases()}
        added = updated = removed = 0
        for key, c in found.items():
            have = st.get(key)
            if have and have.get("hash") == _hash(c) and self.memory.store.get_note(have["note"]):
                continue
            n = self.memory.store.get_note(have["note"]) if have else None
            fresh = n is None
            if fresh:
                created = (c["created"] + "T00:00:00+00:00") if re.fullmatch(r"\d{4}-\d{2}-\d{2}", c["created"]) else N.now_iso()
                n = Note(id=self.memory.fresh_id(), content="", kind="procedural", created=created, last_accessed=created,
                         importance=0.8, source_chat="troubleshooting")
            n.title = c["title"][:120]
            n.content = note_text(c)
            n.tags = ["troubleshooting", c["project"]]
            n.keywords = [w for w in re.findall(r"[A-Za-z][A-Za-z0-9_.-]{3,}", c["title"])][:10]
            n.context = f"Approved troubleshooting case {c['id']} ({c['project']}), from the Agents platform."
            n.origin = {"app": "troubleshooting", "via": "troubleshooting", "case": c["id"], "project": c["project"],
                        "key": key, "date": n.created}
            if fresh:
                vec = self.memory.embedder.embed_one(self.memory._embed_text(n))
                for other, sim in self.memory.candidates(vec, 3):
                    if sim >= self.memory.link_threshold() and other.id != n.id:
                        n.add_link(other.id, "related problem area")
                self.memory.save(n, vec)
                added += 1
            else:
                n.history.append({"at": N.now_iso(), "what": "troubleshooting case updated"})
                self.memory.save(n)
                updated += 1
            st[key] = {"note": n.id, "hash": _hash(c)}
        for key in [k for k in st if k not in found]:
            if self.memory.delete(st[key]["note"]):
                removed += 1
            del st[key]
        self._save(st)
        return {"cases": len(found), "added": added, "updated": updated, "removed": removed}
