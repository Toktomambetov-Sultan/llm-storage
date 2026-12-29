"""A history of the notes in a git repository of its own, outside the data folder.

Every sleep ends with a commit, so a note can be read as it was on any day, and the notes survive the
loss of the data folder (which may sit inside a clone that gets deleted). The repository is
~/.brain-backup/<name>.git ($BRAIN_BACKUP picks another folder, "off" turns it off). It has no remote:
nothing leaves this computer.

Forgetting must mean forgetting: a note the user deletes is taken out of the history too, and erasing
all memory deletes the repository. Notes that sleep merges away stay in it.

  brain backup            where it is and the last commits
  brain backup now        commit now
  brain backup restore n-20260101-abcdef [commit]     bring a note's file back (then: reindex)
"""
from __future__ import annotations

import hashlib
import logging
import os
import re
import shutil
import subprocess
import threading
from pathlib import Path

from . import config
from .notes import ID_RE

log = logging.getLogger("brain.backup")
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def repo_path() -> Path | None:
    root = os.environ.get("BRAIN_BACKUP", "")
    if root.lower() == "off":
        return None
    data = config.DATA_DIR
    name = re.sub(r"[^A-Za-z0-9_-]+", "-", f"{data.parent.name}-{data.name}").strip("-")
    tag = hashlib.sha1(os.path.normcase(str(data)).encode()).hexdigest()[:6]        # two data folders never share one
    return (Path(root).expanduser() if root else Path.home() / ".brain-backup") / f"{name}-{tag}.git"


class Backup:
    def __init__(self, notes_dir: Path):
        self.notes = notes_dir
        self.lock = threading.Lock()

    @property
    def repo(self) -> Path | None:
        return repo_path()

    def exists(self) -> bool:
        return bool(self.repo and (self.repo / "HEAD").exists())

    def git(self, *args: str, repo: Path | None = None, data: bytes | None = None) -> bytes:
        # the user's own git settings (signing, hooks, line endings, ignore files) must not get in the way
        opts = [x for o in ("user.name=Brain", "user.email=brain@localhost", "commit.gpgsign=false", "core.autocrlf=false",
                                   "core.safecrlf=false", f"core.hooksPath={self.repo / 'no-hooks'}", "core.excludesFile=") for x in ("-c", o)]
        env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        r = subprocess.run(["git", *opts, "--git-dir", str(repo or self.repo), "--work-tree", str(self.notes), *args],
                           input=data, capture_output=True, timeout=120, creationflags=NO_WINDOW, env=env, cwd=self.notes)
        if r.returncode:
            raise RuntimeError(r.stderr.decode("utf-8", "replace").strip()[-300:] or f"git {args[0]} failed")
        return r.stdout

    def save(self, message: str = "Notes") -> dict:
        """Commit what changed. Never raises: a failed backup must not fail a sleep."""
        if not self.repo:
            return {"off": True}
        try:
            with self.lock:
                if not self.exists():
                    self.repo.parent.mkdir(parents=True, exist_ok=True)
                    self.git("init", "-q", "-b", "main")
                (self.repo / "info").mkdir(exist_ok=True)
                (self.repo / "info" / "exclude").write_text("*.tmp\n", encoding="utf-8")     # a note being written right now
                self.git("add", "-A", "--", ".")
                changed = [x for x in self.git("status", "--porcelain").decode("utf-8", "replace").splitlines() if x.strip()]
                if changed:
                    self.git("commit", "-q", "-m", message)
                return {"changed": len(changed)}
        except (OSError, RuntimeError, subprocess.TimeoutExpired) as e:
            log.warning("backup failed: %s", e)
            return {"error": str(e)[:300]}

    def forget(self, ids: list[str]) -> None:
        """Take notes out of every commit: the history is written again without them."""
        with self.lock:
            if not self.exists():
                return
            known = set(self.git("log", "--all", "--format=", "--name-only").decode().split())
            files = [f"{i}.md" for i in ids if ID_RE.match(i) and f"{i}.md" in known]
            if not files:
                return
            stream = self.git("fast-export", "main", "--", ".", *[f":(exclude){f}" for f in files])
            new = self.repo.with_name(self.repo.name + ".new")
            _rmtree(new)
            self.git("init", "-q", "-b", "main", repo=new)
            self.git("fast-import", "--quiet", "--force", repo=new, data=stream)
            if self.git("for-each-ref", repo=new).strip():       # nothing is left when these were the only notes
                self.git("read-tree", "main", repo=new)
            old = self.repo.with_name(self.repo.name + ".old")
            _rmtree(old)
            self.repo.rename(old)
            new.rename(self.repo)
            _rmtree(old)

    def erase(self) -> None:
        with self.lock:
            if self.exists():
                _rmtree(self.repo)

    def restore(self, note_id: str, commit: str = "") -> str:
        """Put a note's file back as it was in a commit (default: the last one that has it)."""
        if not ID_RE.match(note_id) or (commit and not re.fullmatch(r"[0-9a-f]{4,40}", commit)):
            raise ValueError("That is not a note id or a commit.")
        if not self.exists():
            raise ValueError("There is no backup yet.")
        f = f"{note_id}.md"
        if not commit:
            for c in self.git("log", "--all", "--format=%h", "--", f).decode().split():
                if self.git("ls-tree", "--name-only", c, "--", f).strip():
                    commit = c
                    break
        if not commit or not self.git("ls-tree", "--name-only", commit, "--", f).strip():
            raise ValueError("The backup does not have that note.")
        (self.notes / f).write_bytes(self.git("show", f"{commit}:{f}"))
        return commit

    def status(self) -> dict:
        if not self.exists():
            return {"path": str(self.repo or ""), "off": self.repo is None, "commits": []}
        rows = self.git("log", "--all", "-10", "--format=%h%x09%cI%x09%s").decode("utf-8", "replace").splitlines()
        return {"path": str(self.repo), "off": False, "commits": [dict(zip(("id", "at", "what"), r.split("\t", 2))) for r in rows]}


def _rmtree(p: Path) -> None:
    def writable(fn, path, _):                         # git marks its object files read-only
        Path(path).chmod(0o600)
        fn(path)
    if p.exists():
        shutil.rmtree(p, onexc=writable)
