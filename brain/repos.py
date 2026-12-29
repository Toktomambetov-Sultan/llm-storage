"""GitHub repositories as knowledge: code, pull requests, issues, commits and releases.

A repository is thousands of files and discussions. As memory notes they would bury what the user
actually told Brain, so they live beside the notes in an index of their own (data/repos/index.db):
the text is kept as it is, cut into pieces, and searched by meaning and by words. No model is called.

  code      every text file on the default branch (read from a mirror clone in data/repos)
  pr        title, description, comments, reviews, review threads, changed files, commit titles
  issue     title, description, labels, comments
  branch    one overview per other branch: its pull request, commits and changed files
  branch-code  code that is on another branch or in a pull request, but not on the default branch
  commit    every commit on any branch or pull request: message and changed files
  release   release notes
  wiki      wiki pages, when the repository has any

Branches are mostly copies of each other, so indexing each in full would store the same code hundreds
of times. Only files a branch changed are looked at, each version once, newest first, and a piece is
kept only when it has a line that neither the default branch nor a newer version has (`_plan`).

The mirror holds every branch and the head of every pull request, also of deleted branches, so `read`
shows any file anywhere ("path@branch", "path@pr/200") and any diff ("diff 200", "diff branch").

Left out: files that hold secrets by name (.env, keys, credentials), lock files, binaries and files
over MAX_FILE. Values that look like keys, tokens or passwords are removed from everything else.

GitHub is read with the user's own `gh` login. Nothing is ever written to it. A sync reads only what
changed since the last one.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import shutil
import sqlite3
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

import numpy as np

from . import config
from .importer import SECRETS
from .store import rare_words
from .vectors import VectorIndex

log = logging.getLogger("brain.repos")

KINDS = ("code", "pr", "issue", "branch", "branch-code", "commit", "release", "wiki")
EMPTY_TREE = "4b825dc642cb6eb9a060e54bf8d69288fbee4904"
PLAN = 1                           # raise it when what is kept of a branch changes, to read them again
CHUNK = 1100                       # characters per piece; the embedder reads about the first 256 tokens
MAX_FILE = 400_000
SYNC_EVERY_H = 6
NAME = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]*/[A-Za-z0-9_][A-Za-z0-9_.-]*$")
SECRET_FILE = re.compile(r"(^|/)(\.env(\..*)?|[^/]*\.env|\.netrc|\.pgpass|id_(rsa|dsa|ecdsa|ed25519)[^/]*|[^/]*\.(pem|key|p12|pfx|jks|keystore)"
                         r"|[^/]*(credentials|service[-_]?account)[^/]*\.json)$", re.I)
LOCK_FILE = re.compile(r"(^|/)(package-lock\.json|pnpm-lock\.yaml|yarn\.lock|uv\.lock|poetry\.lock|Cargo\.lock|go\.sum|[^/]*\.min\.(js|css)|[^/]*\.map)$")
# In code, `token = get_token()` is not a secret: only quoted literals are taken out.
LITERAL = re.compile(r"(?i)\b([A-Z0-9_]*(?:password|passwd|pwd|secret|token|api[_-]?key|access[_-]?key)[A-Z0-9_]*[\"']?\s*[:=]\s*)([\"'])([^\"'\s{}$<>]{12,})\2")
PRIVATE_LINE = re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*", re.S)


def clean(text: str) -> str:
    for rx, repl in SECRETS[:-1]:
        text = rx.sub(repl, text)
    text = PRIVATE_LINE.sub("[private key removed]", text)
    return LITERAL.sub(r"\1\2[removed]\2", text)


def parse_name(url: str) -> str:
    """owner/name from a GitHub link or 'owner/name'."""
    s = re.sub(r"^(https?://)?(www\.)?github\.com/|^git@github\.com:", "", url.strip())
    parts = s.split("?")[0].split("#")[0].strip("/").split("/")
    name = "/".join(parts[:2])
    name = name[:-4] if name.endswith(".git") else name
    if not NAME.match(name) or ".." in name:
        raise ValueError("That is not a GitHub repository. Use a link such as https://github.com/owner/name.")
    return name


# ---------------- running git and gh ----------------
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def _run(cmd: list[str], data: bytes | None = None, timeout: float = 600) -> bytes:
    try:
        r = subprocess.run(cmd, input=data, capture_output=True, timeout=timeout, creationflags=NO_WINDOW)
    except FileNotFoundError:
        raise RuntimeError(f"`{cmd[0]}` was not found on this computer.") from None
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"`{cmd[0]}` took too long.") from None
    if r.returncode:
        raise RuntimeError(clean(r.stderr.decode("utf-8", "replace")).strip()[-400:] or f"{cmd[0]} failed")
    return r.stdout


class GitHub:
    """Reads GitHub with the user's gh login."""

    def url(self, repo: str) -> str:
        return f"https://github.com/{repo}.git"

    def graphql(self, query: str, variables: dict) -> dict:
        body = json.dumps({"query": query, "variables": variables}).encode()
        for attempt in range(4):
            try:
                out = json.loads(_run([shutil.which("gh") or "gh", "api", "graphql", "--input", "-"], body, 120))
                return out["data"]
            except RuntimeError as e:
                # GitHub answers large queries with a passing 502/504 now and then
                if attempt == 3 or not re.search(r"50[234]|timeout|timed out|something went wrong|EOF|reset", str(e), re.I):
                    raise
                time.sleep(2 * (attempt + 1))
        raise RuntimeError("GitHub did not answer")


AUTHOR = "author{login}"
COMMENT = f"{AUTHOR} createdAt body"
CONNS = {
    "PullRequest": {
        "comments": ("comments", COMMENT, 50),
        "reviews": ("reviews", f"{AUTHOR} createdAt state body", 50),
        "threads": ("reviewThreads", f"path line isResolved comments(first:30){{nodes{{{COMMENT}}}}}", 40),
        "files": ("files", "path additions deletions", 100),
        "commits": ("commits", "commit{messageHeadline}", 100),
    },
    "Issue": {"comments": ("comments", COMMENT, 50)},
}
FIELDS = {
    "PullRequest": "id number title body url state isDraft createdAt updatedAt mergedAt closedAt baseRefName headRefName "
                   "baseRefOid headRefOid additions deletions " + AUTHOR + " labels(first:20){nodes{name}} "
                   "closingIssuesReferences(first:20){nodes{number title}}",
    "Issue": "id number title body url state stateReason createdAt updatedAt closedAt " + AUTHOR +
             " labels(first:20){nodes{name}} assignees(first:10){nodes{login}}",
}


def _conns(typ: str) -> str:
    return " ".join(f"{alias}:{f}(first:{n}){{nodes{{{sel}}} pageInfo{{hasNextPage endCursor}}}}"
                    for alias, (f, sel, n) in CONNS[typ].items())


def fetch_items(gh, repo: str, typ: str, since: str, progress=lambda n, total: None):
    """PRs or issues, newest change first, down to `since` (an ISO time; '' = all), complete."""
    owner, name = repo.split("/")
    field = "pullRequests" if typ == "PullRequest" else "issues"
    q = (f"query($o:String!,$n:String!,$after:String){{repository(owner:$o,name:$n){{items:{field}(first:15,after:$after,"
         f"orderBy:{{field:UPDATED_AT,direction:DESC}}){{totalCount pageInfo{{hasNextPage endCursor}} nodes{{{FIELDS[typ]} {_conns(typ)}}}}}}}}}")
    after, seen = None, 0
    while True:
        page = gh.graphql(q, {"o": owner, "n": name, "after": after})["repository"]["items"]
        for it in page["nodes"]:
            if since and it["updatedAt"] < since:
                return
            for alias, (f, sel, _) in CONNS[typ].items():        # the long ones: read their further pages
                info = it[alias]["pageInfo"]
                while info["hasNextPage"]:
                    more = gh.graphql(f"query($id:ID!,$after:String){{node(id:$id){{... on {typ}{{c:{f}(first:100,after:$after)"
                                      f"{{nodes{{{sel}}} pageInfo{{hasNextPage endCursor}}}}}}}}}}",
                                      {"id": it["id"], "after": info["endCursor"]})["node"]["c"]
                    it[alias]["nodes"] += more["nodes"]
                    info = more["pageInfo"]
            seen += 1
            yield it
        progress(seen, page["totalCount"])
        if not page["pageInfo"]["hasNextPage"]:
            return
        after = page["pageInfo"]["endCursor"]


def _who(x: dict) -> str:
    return (x.get("author") or {}).get("login") or "ghost"


def item_text(typ: str, it: dict) -> str:
    pr = typ == "PullRequest"
    out = [f"{'Pull request' if pr else 'Issue'} #{it['number']}: {it['title']}"]
    state = it["state"].lower() + (" (draft)" if it.get("isDraft") else "")
    line = f"State: {state}. By {_who(it)}, opened {it['createdAt'][:10]}"
    if it.get("mergedAt"):
        line += f", merged {it['mergedAt'][:10]}"
    elif it.get("closedAt"):
        line += f", closed {it['closedAt'][:10]}"
    out.append(line + ".")
    if pr:
        out.append(f"Branch: {it['headRefName']} -> {it['baseRefName']} (+{it['additions']} -{it['deletions']})")
    labels = [x["name"] for x in it["labels"]["nodes"]]
    if labels:
        out.append("Labels: " + ", ".join(labels))
    if not pr and it["assignees"]["nodes"]:
        out.append("Assigned to: " + ", ".join(x["login"] for x in it["assignees"]["nodes"]))
    if pr and it["closingIssuesReferences"]["nodes"]:
        out.append("Closes: " + "; ".join(f"#{x['number']} {x['title']}" for x in it["closingIssuesReferences"]["nodes"]))
    out.append("\n" + (it["body"] or "(no description)").strip())
    for c in it["comments"]["nodes"]:
        out.append(f"\nComment by {_who(c)}, {c['createdAt'][:10]}:\n{c['body'].strip()}")
    if pr:
        for r in it["reviews"]["nodes"]:
            if r["body"].strip() or r["state"] in ("APPROVED", "CHANGES_REQUESTED"):
                out.append(f"\nReview by {_who(r)}, {r['createdAt'][:10]} ({r['state'].lower().replace('_', ' ')}):\n{r['body'].strip()}")
        for t in it["threads"]["nodes"]:
            where = f"{t['path']}{':' + str(t['line']) if t.get('line') else ''}"
            talk = "\n".join(f"{_who(c)}: {c['body'].strip()}" for c in t["comments"]["nodes"])
            out.append(f"\nReview thread on {where} ({'resolved' if t['isResolved'] else 'open'}):\n{talk}")
        if it["commits"]["nodes"]:
            out.append("\nCommits:\n" + "\n".join("- " + c["commit"]["messageHeadline"] for c in it["commits"]["nodes"]))
        if it["files"]["nodes"]:
            out.append("\nFiles changed:\n" + "\n".join(f"{f['path']} (+{f['additions']} -{f['deletions']})" for f in it["files"]["nodes"]))
    return "\n".join(out)


# ---------------- cutting text into pieces ----------------
STARTS = re.compile(r"^(?:@|(?:async )?def |class |export |function |const \w+ = (?:async )?\(|interface |type |#{1,4} )")


def chunks(text: str) -> list[tuple[int, int, str]]:
    """[(first line, last line, text)]: pieces of up to CHUNK characters, cut before a definition or a
    heading, or at a blank line, when one is near."""
    out, buf, size, first = [], [], 0, 1

    def flush(upto: int):
        nonlocal buf, size, first
        t = "\n".join(buf)
        if t.strip():
            out.append((first, upto, t))
        buf, size, first = [], 0, upto + 1

    for i, line in enumerate(text.splitlines(), 1):
        for j in range(0, max(1, len(line)), CHUNK):        # one very long line is cut too
            part = line[j:j + CHUNK]
            if buf and (size + len(part) > CHUNK or (size > CHUNK * 0.45 and (STARTS.match(part) or not part.strip()))):
                flush(i - 1 if j == 0 else i)
                first = i
            buf.append(part)
            size += len(part) + 1
    flush(len(text.splitlines()))
    return out


def code_lines(text: str) -> set[str]:
    """The lines worth telling apart: without indentation, and without brackets, `else:` and the like."""
    return {n for n in (" ".join(x.split()) for x in text.splitlines()) if len(n) >= 8 and re.search(r"\w{3}", n)}


def why_skip(path: str, size: int = 0) -> str:
    return "secret" if SECRET_FILE.search(path) else "lock" if LOCK_FILE.search(path) else "large" if size > MAX_FILE else ""


# ---------------- the index ----------------
WORD_BUDGET = 300_000         # see store.rare_words: code has many pieces with the same common words

SCHEMA = """
CREATE TABLE IF NOT EXISTS repos(name TEXT PRIMARY KEY, state TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS docs(id INTEGER PRIMARY KEY, repo TEXT, kind TEXT, ref TEXT, title TEXT, url TEXT,
  date TEXT, state TEXT, hash TEXT, model TEXT, text TEXT, UNIQUE(repo, kind, ref));
CREATE TABLE IF NOT EXISTS chunks(id INTEGER PRIMARY KEY, doc INTEGER, a INTEGER, b INTEGER, text TEXT, vec BLOB);
CREATE INDEX IF NOT EXISTS chunks_doc ON chunks(doc);
CREATE TABLE IF NOT EXISTS links(doc INTEGER, repo TEXT, how TEXT, ref TEXT);
CREATE INDEX IF NOT EXISTS links_doc ON links(doc);
CREATE INDEX IF NOT EXISTS links_ref ON links(repo, how, ref);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(head, text, tokenize='porter unicode61');
"""
LINKS = 1                          # raise it when links_of changes: they are taken from the stored text again, nothing is re-read
CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
REF = re.compile(r"(?i)(?:\b(pr|pull request|pull|issue)s?\s*#?|#)(\d{1,6})\b")


CLOSES = re.compile(r"(?i)\b(?:close[sd]?|fix(?:e[sd])?|resolve[sd]?)\s*:?\s+#(\d{1,6})\b")
MENTION = re.compile(r"(?<![\w&/#])#(\d{1,6})\b")
CHANGED = re.compile(r"^(.+) \(\+(?:\d+|-) -(?:\d+|-)\)$")


def links_of(kind: str, ref: str, text: str) -> set[tuple[str, str]]:
    """{(how, ref)}: what a pull request, issue, commit or branch says it is about. "touches" a file by its
    path, "closes" an issue, "mentions" a number. Read from the text item_text and the syncs write."""
    if kind not in ("pr", "issue", "commit", "branch"):
        return set()
    out = set()
    said, _, files = text.rpartition("\nFiles changed since it left " if kind == "branch" else "\nFiles changed:\n")
    if not said:                                           # it changes no files: rpartition leaves everything in the last part
        said, files = text, ""
    if kind != "issue":
        out |= {("touches", m.group(1)) for x in files.splitlines() if (m := CHANGED.match(x))}
    if kind == "branch":                                   # its text only repeats what its commits and pull request say
        return out
    if kind == "pr":
        line = re.search(r"^Closes: (.+)$", said.split("\n\n", 1)[0], re.M)
        out |= {("closes", n) for n in re.findall(r"(?:^|; )#(\d+) ", line.group(1))} if line else set()
    elif kind == "commit":
        out |= {("closes", n) for n in CLOSES.findall(said)}
    closed = {n for how, n in out if how == "closes"}
    return out | {("mentions", n) for n in MENTION.findall(said) if n not in closed and not (kind != "commit" and n == ref)}


class RepoIndex:
    def __init__(self, embedder, reranker_of=lambda: None, gh=None):
        self.embedder = embedder
        self.reranker_of = reranker_of
        self.gh = gh or GitHub()
        self.dir = config.DATA_DIR / "repos"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.dir / "index.db", check_same_thread=False, isolation_level=None)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript(SCHEMA)
        self.lock = threading.RLock()
        self._relink()
        self._vecs: tuple | None = None       # (embedder's name, VectorIndex): piece id -> vector, grouped by document
        self.job: dict | None = None
        self.task: asyncio.Task | None = None
        self.timer: asyncio.Task | None = None

    def q(self, sql: str, *a) -> list[sqlite3.Row]:
        with self.lock:
            return self.db.execute(sql, a).fetchall()

    def close(self) -> None:
        with self.lock:
            self.db.close()

    def _relink(self) -> None:
        """Links of an index that was made before there were any, or by an older links_of."""
        if self.db.execute("PRAGMA user_version").fetchone()[0] == LINKS:
            return
        self.db.execute("BEGIN IMMEDIATE")
        try:
            self.db.execute("DELETE FROM links")
            for r in self.db.execute("SELECT id, repo, kind, ref, text FROM docs WHERE kind IN ('pr','issue','commit','branch')").fetchall():
                self._link(r["id"], r["repo"], r["kind"], r["ref"], r["text"])
            self.db.execute(f"PRAGMA user_version={LINKS}")
            self.db.execute("COMMIT")
        except BaseException:
            self.db.execute("ROLLBACK")
            raise

    def _link(self, doc: int, repo: str, kind: str, ref: str, text: str) -> None:
        self.db.executemany("INSERT INTO links VALUES(?,?,?,?)", [(doc, repo, how, to) for how, to in links_of(kind, ref, text)])

    # ---- what is indexed ----
    def list(self) -> list[dict]:
        out = []
        for r in self.q("SELECT * FROM repos ORDER BY name"):
            st = json.loads(r["state"])
            counts = {k["kind"]: k["n"] for k in self.q("SELECT kind, count(*) n FROM docs WHERE repo=? GROUP BY kind", r["name"])}
            pieces = self.q("SELECT count(*) n FROM chunks WHERE doc IN (SELECT id FROM docs WHERE repo=?)", r["name"])[0]["n"]
            out.append({"name": r["name"], "counts": counts, "pieces": pieces, "synced": st.get("synced"),
                        "branch": st.get("branch"), "skipped": st.get("skipped"), "skipped_branches": st.get("skipped_branches"), "error": st.get("error")})
        return out

    def _state(self, repo: str) -> dict:
        r = self.q("SELECT state FROM repos WHERE name=?", repo)
        return json.loads(r[0]["state"]) if r else {}

    def _set_state(self, repo: str, st: dict) -> None:
        self.q("INSERT OR REPLACE INTO repos VALUES(?,?)", repo, json.dumps(st))

    def mirror(self, repo: str) -> Path:
        return self.dir / (repo.replace("/", "__") + ".git")

    def git(self, repo: str, *args: str, timeout: float = 600) -> bytes:
        return _run(["git", "-c", "credential.helper=", "-c", "credential.helper=!gh auth git-credential",
                     "-c", "core.quotepath=off", "--git-dir", str(self.mirror(repo)), *args], timeout=timeout)

    # ---- sync ----
    def running(self) -> bool:
        return bool(self.task and not self.task.done())

    def start(self, repos: list[str]) -> dict:
        if self.running():
            raise RuntimeError("busy")
        self.job = {"status": "running", "repos": repos, "repo": repos[0] if repos else "", "step": "Starting…",
                    "done": 0, "total": 0, "changed": 0, "started": time.time(), "finished": None, "error": None}
        self.task = asyncio.create_task(self._job(repos))
        return self.job

    async def _job(self, repos: list[str]) -> None:
        j = self.job
        errors = []
        for repo in repos:
            j["repo"] = repo
            try:
                await asyncio.to_thread(self.sync, repo)
            except Exception as e:  # noqa: BLE001 - reported; the other repositories go on
                log.warning("sync of %s failed: %s", repo, e)
                errors.append(f"{repo}: {e}")
                st = self._state(repo)
                self._set_state(repo, {**st, "error": str(e)[:400], "tried": time.time()})
        j.update(status="error" if errors else "done", error="; ".join(errors) or None, finished=time.time(), step="")

    def _step(self, step: str, done: int = 0, total: int = 0) -> None:
        if self.job:
            self.job.update(step=step, done=done, total=total)

    def _wait_model(self) -> None:
        for _ in range(600):
            if self.embedder.status != "loading":
                return
            self._step("Loading the embedding model…")
            time.sleep(0.5)

    def sync(self, repo: str) -> dict:
        """Read what changed. Every step is saved as it goes, so a stopped sync picks up where it was."""
        st = self._state(repo)
        self._wait_model()
        g = self.mirror(repo)
        self._step("Downloading the code…")
        if not (g / "HEAD").exists():
            _run(["git", "init", "--bare", "-q", str(g)])
        url = self.gh.url(repo)
        self.git(repo, "fetch", "-q", "--prune", "--force", url, "+refs/heads/*:refs/heads/*",
                 "+refs/pull/*/head:refs/pull/*/head", "+refs/tags/*:refs/tags/*", timeout=1800)
        info = self.gh.graphql("query($o:String!,$n:String!){repository(owner:$o,name:$n){defaultBranchRef{name}}}",
                               dict(zip("on", repo.split("/"))))["repository"]
        branch = (info.get("defaultBranchRef") or {}).get("name") or "main"
        head = self.git(repo, "rev-parse", f"refs/heads/{branch}").decode().strip()
        st.update(branch=branch, head=head)
        self._set_state(repo, st)
        st["skipped"] = self._sync_code(repo, branch)
        for typ, kind in (("PullRequest", "pr"), ("Issue", "issue")):
            self._sync_items(repo, typ, kind, st)
        self._sync_releases(repo)
        self._sync_wiki(repo)
        self._sync_commits(repo, branch)
        self._sync_branches(repo, branch, st)
        st.pop("error", None)
        st["synced"] = time.time()
        self._set_state(repo, st)
        return st

    def _sync_code(self, repo: str, branch: str) -> dict:
        skipped = {"secret": 0, "lock": 0, "binary": 0, "large": 0}
        have = {r["ref"]: (r["hash"], r["model"]) for r in self.q("SELECT ref, hash, model FROM docs WHERE repo=? AND kind='code'", repo)}
        want, todo = set(), []
        for row in self.git(repo, "ls-tree", "-r", "-l", "-z", f"refs/heads/{branch}").decode("utf-8", "replace").split("\0"):
            if not row:
                continue
            meta, path = row.split("\t", 1)
            _, typ, sha, size = meta.split()
            if typ != "blob":
                continue
            why = why_skip(path, int(size))
            if why:
                skipped[why] += 1
                continue
            want.add(path)
            if have.get(path) != (sha, self.embedder.name):
                todo.append((path, sha))
        for i, (path, sha) in enumerate(todo):
            raw = self.git(repo, "cat-file", "blob", sha)
            if b"\0" in raw[:8000]:
                want.discard(path)
                skipped["binary"] += 1
                continue
            self._put(repo, "code", path, path, f"https://github.com/{repo}/blob/{branch}/{path}", "", "",
                      clean(raw.decode("utf-8", "replace")), sha)
            self._step("Reading code", i + 1, len(todo))
        for path in set(have) - want:
            self._drop(repo, "code", path)
        return skipped

    def _sync_commits(self, repo: str, branch: str) -> None:
        """Every commit on the default branch, then those only on other branches or in pull requests."""
        have = {r["ref"] for r in self.q("SELECT ref FROM docs WHERE repo=? AND kind='commit' AND model=?", repo, self.embedder.name)}
        main, fmt = f"refs/heads/{branch}", "--format=%x1e%H%x1f%an%x1f%aI%x1f%S%x1f%B%x1f"
        rows: dict[str, list[str]] = {}
        for args in ([main], ["--branches", "--not", main], ["--glob=refs/pull/*/head", "--not", "--branches"]):
            raw = self.git(repo, "log", "--source", "--numstat", fmt, *args).decode("utf-8", "replace")
            for r in raw.split("\x1e"):
                if r.strip():
                    x = r.split("\x1f")
                    rows.setdefault(x[0][:12], x)
        states = {}
        for i, (ref, (sha, who, date, source, msg, files)) in enumerate(rows.items()):
            states[ref] = "" if source == main else self._where(source)
            if ref in have:
                continue
            fs = [f.split("\t") for f in files.strip().splitlines() if f.count("\t") == 2]
            text = f"Commit {ref} by {who}, {date[:10]}\n{msg.strip()}\n\nFiles changed:\n" + "\n".join(f"{p} (+{a} -{d})" for a, d, p in fs)
            self._put(repo, "commit", ref, msg.strip().splitlines()[0][:200] if msg.strip() else ref,
                      f"https://github.com/{repo}/commit/{sha}", date, states[ref], clean(text))
            self._step("Reading commits", i + 1, len(rows))
        for r in self.q("SELECT id, ref, state FROM docs WHERE repo=? AND kind='commit'", repo):
            if r["ref"] not in rows:
                self._drop(repo, "commit", r["ref"])       # history was rewritten
            elif r["state"] != states[r["ref"]]:           # it reached the default branch
                self.q("UPDATE docs SET state=? WHERE id=?", states[r["ref"]], r["id"])

    # ---- the other branches ----
    @staticmethod
    def _where(ref: str) -> str:
        """refs/heads/x -> "branch x", refs/pull/9/head -> "PR #9"."""
        return f"PR #{ref.split('/')[2]}" if ref.startswith("refs/pull/") else "branch " + ref.removeprefix("refs/heads/")

    def _refs(self, repo: str) -> dict[str, tuple[str, str, str]]:
        """{name: (commit, date, full ref)} of every branch ("feat/x") and pull request ("pr/9")."""
        out = {}
        raw = self.git(repo, "for-each-ref", "--format=%(objectname) %(committerdate:iso-strict) %(refname)", "refs/heads", "refs/pull")
        for row in raw.decode("utf-8", "replace").splitlines():
            sha, date, ref = row.split(" ", 2)
            out["pr/" + ref.split("/")[2] if ref.startswith("refs/pull/") else ref.removeprefix("refs/heads/")] = (sha, date, ref)
        return out

    def _base(self, repo: str, branch: str, sha: str) -> str:
        try:
            return self.git(repo, "merge-base", f"refs/heads/{branch}", sha).decode().split()[0]
        except RuntimeError:                               # no history in common: everything on it is its own
            return EMPTY_TREE

    def _changed(self, repo: str, branch: str, sha: str) -> list[tuple[str, str]]:
        """[(path, blob)] of the files a branch added or changed since it left the default branch."""
        raw = self.git(repo, "diff-tree", "-r", "--no-renames", "--diff-filter=AMT", "--raw", "-z", self._base(repo, branch, sha), sha)
        f = raw.decode("utf-8", "replace").split("\0")
        return [(path, meta.split()[3]) for meta, path in zip(f[::2], f[1::2]) if not meta.split()[1].startswith("160")]     # not submodules

    def _blobs(self, repo: str, shas: list[str]) -> list[bytes]:
        raw = _run(["git", "--git-dir", str(self.mirror(repo)), "cat-file", "--batch"], "\n".join(shas).encode() + b"\n")
        out, i = [], 0
        for _ in shas:
            j = raw.index(b"\n", i)
            n = int(raw[i:j].split()[2])
            out.append(raw[j + 1:j + 1 + n])
            i = j + n + 2
        return out

    def _plan(self, repo: str, branch: str, refs: dict) -> tuple[list[dict], dict, dict]:
        """Which pieces of which file versions to keep, so that every line written on any branch can be
        found, once. A version that was on the default branch at some time is history, not other work.
        Also returns what was skipped and how many files each branch changes."""
        landed = {x.split(" ", 1)[0] for x in self.git(repo, "rev-list", "--objects", f"refs/heads/{branch}").decode("utf-8", "replace").splitlines()}
        names = sorted((n for n in refs if n != branch), key=lambda n: (refs[n][1], n), reverse=True)
        with ThreadPoolExecutor(6) as ex:
            changed = dict(zip(names, ex.map(lambda n: self._changed(repo, branch, refs[n][0]), names)))
        on: dict[tuple[str, str], list[str]] = {}
        skipped: dict[str, set] = {"secret": set(), "lock": set(), "binary": set(), "large": set()}
        for n in names:
            for path, blob in changed[n]:
                if why := why_skip(path):
                    skipped[why].add(path)
                elif blob not in landed:
                    on.setdefault((path, blob), []).append(n)
        seen: set[str] = set()
        for r in self.q("SELECT text FROM docs WHERE repo=? AND kind='code'", repo):
            seen |= code_lines(r["text"])
        out, todo = [], list(on)
        for at in range(0, len(todo), 300):
            part = todo[at:at + 300]
            for (path, blob), raw in zip(part, self._blobs(repo, [b for _, b in part])):
                if b"\0" in raw[:8000] or len(raw) > MAX_FILE:
                    skipped["binary" if b"\0" in raw[:8000] else "large"].add(path)
                    continue
                text = raw.decode("utf-8", "replace")
                if code_lines(text) <= seen:
                    continue
                keep = []
                for c in chunks(clean(text)):
                    new = code_lines(c[2]) - seen
                    if new:
                        keep.append(c)
                        seen |= new
                if keep:
                    out.append({"path": path, "blob": blob, "pieces": keep, "on": on[path, blob]})
            self._step("Comparing branches", at + len(part), len(todo))
        return out, {k: len(v) for k, v in skipped.items()}, {n: len(c) for n, c in changed.items()}

    def _sync_branches(self, repo: str, branch: str, st: dict) -> None:
        refs = self._refs(repo)
        prs = {r["ref"]: r for r in self.q("SELECT ref, title, state FROM docs WHERE repo=? AND kind='pr'", repo)}
        mark = hashlib.sha1(json.dumps([PLAN, self.embedder.name, refs, {n: [r["title"], r["state"]] for n, r in prs.items()}],
                                       sort_keys=True).encode()).hexdigest()
        if st.get("branches_at") == mark:
            return
        self._step("Comparing branches…")

        def is_pr(n: str) -> bool:
            return refs[n][2].startswith("refs/pull/")

        pr_of = {refs[n][0]: n[3:] for n in sorted((n for n in refs if is_pr(n)), key=lambda n: int(n[3:]))}      # commit -> its PR

        def pr_label(n: str) -> str:
            num = n[3:] if is_pr(n) else pr_of.get(refs[n][0])
            return f"PR #{num}" + (f" {prs[num]['state']}" if num in prs else "") if num else ""

        plan, st["skipped_branches"], size = self._plan(repo, branch, refs)
        want = set()
        for i, v in enumerate(plan):
            # named after the branch that is most about it: one that changes few files, not a big merge of many
            n = min(v["on"], key=lambda n: (is_pr(n), size[n], n))
            more = sum(not is_pr(x) for x in v["on"]) - 1
            state = ", ".join(x for x in ("" if is_pr(n) else f"branch {n}", pr_label(n), f"on {more} more" if more > 0 else "") if x)
            ref = f"{v['path']}@{v['blob']}"
            want.add(ref)
            self._put(repo, "branch-code", ref, f"{v['path']}@{n}",
                      f"https://github.com/{repo}/blob/{refs[n][0] if is_pr(n) else quote(n)}/{quote(v['path'])}", refs[n][1], state, "",
                      hashlib.sha1(json.dumps(v["pieces"]).encode()).hexdigest(), v["pieces"])
            self._step("Reading code on branches", i + 1, len(plan))
        for r in self.q("SELECT ref FROM docs WHERE repo=? AND kind='branch-code'", repo):
            if r["ref"] not in want:
                self._drop(repo, "branch-code", r["ref"])

        names = [n for n in refs if n != branch and not is_pr(n)]
        for i, n in enumerate(names):
            sha, date, _ = refs[n]
            behind, ahead = self.git(repo, "rev-list", "--left-right", "--count", f"refs/heads/{branch}...{sha}").decode().split()
            commits = self.git(repo, "log", "--format=- %h %as %an: %s", f"refs/heads/{branch}..{sha}").decode("utf-8", "replace").strip()
            files = self.git(repo, "diff-tree", "-r", "--no-renames", "--numstat", self._base(repo, branch, sha), sha).decode("utf-8", "replace")
            fs = [f.split("\t") for f in files.splitlines() if f.count("\t") == 2]
            num = pr_of.get(sha)
            text = (f"Branch {n}: {ahead} commit{'' if ahead == '1' else 's'} ahead of {branch}, {behind} behind. Last commit {date[:10]}.\n"
                    + (f"Pull request #{num}: {prs[num]['title']} ({prs[num]['state']})\n" if num in prs else "")
                    + (f"\nCommits not on {branch}:\n{commits}\n" if commits else f"\nEverything on it is on {branch}.\n")
                    + (f"\nFiles changed since it left {branch}:\n" + "\n".join(f"{p} (+{a} -{d})" for a, d, p in fs) if fs else ""))
            self._put(repo, "branch", n, n, f"https://github.com/{repo}/tree/{quote(n)}", date, pr_label(n), clean(text))
            self._step("Reading branches", i + 1, len(names))
        for r in self.q("SELECT ref FROM docs WHERE repo=? AND kind='branch'", repo):
            if r["ref"] not in names:
                self._drop(repo, "branch", r["ref"])
        st["branches_at"] = mark                           # only once all of it is in
        self._set_state(repo, st)

    def _sync_items(self, repo: str, typ: str, kind: str, st: dict) -> None:
        name = "pull requests" if kind == "pr" else "issues"
        mark = f"{kind}_since:{self.embedder.name}"
        since, newest = st.get(mark, ""), st.get(mark, "")
        self._step(f"Reading {name}…")
        for it in fetch_items(self.gh, repo, typ, since, lambda n, total: self._step(f"Reading {name}", n, total if not since else 0)):
            state = "merged" if it.get("mergedAt") else it["state"].lower()
            meta = {"base": it.get("baseRefOid"), "head": it.get("headRefOid")} if kind == "pr" else {}
            self._put(repo, kind, str(it["number"]), it["title"], it["url"], it["createdAt"], state,
                      clean(item_text(typ, it)), json.dumps(meta) + it["updatedAt"])
            newest = max(newest, it["updatedAt"])
        st[mark] = newest                                  # only once all were read: a stopped run starts over
        self._set_state(repo, st)

    def _sync_releases(self, repo: str) -> None:
        self._step("Reading releases…")
        after, owner_name = None, dict(zip("on", repo.split("/")))
        while True:
            c = self.gh.graphql("query($o:String!,$n:String!,$after:String){repository(owner:$o,name:$n){releases(first:50,after:$after)"
                                "{nodes{tagName name url createdAt description} pageInfo{hasNextPage endCursor}}}}",
                                {**owner_name, "after": after})["repository"]["releases"]
            for r in c["nodes"]:
                self._put(repo, "release", r["tagName"], r["name"] or r["tagName"], r["url"], r["createdAt"], "",
                          clean(f"Release {r['tagName']} ({r['createdAt'][:10]}): {r['name'] or ''}\n\n{r['description'] or ''}"))
            if not c["pageInfo"]["hasNextPage"]:
                return
            after = c["pageInfo"]["endCursor"]

    def _sync_wiki(self, repo: str) -> None:
        url = self.gh.url(repo)[:-4] + ".wiki.git"
        try:                                               # GitHub has the wiki repository only once a page exists
            self.git(repo, "fetch", "-q", "--force", url, "+HEAD:refs/wiki/HEAD", timeout=120)
        except RuntimeError:
            return
        for path in self.git(repo, "ls-tree", "-r", "--name-only", "-z", "refs/wiki/HEAD").decode("utf-8", "replace").split("\0"):
            if path.lower().endswith((".md", ".txt", ".rst")):
                text = self.git(repo, "show", f"refs/wiki/HEAD:{path}").decode("utf-8", "replace")
                self._put(repo, "wiki", path, path, f"https://github.com/{repo}/wiki/{Path(path).stem}", "", "", clean(text))

    def _put(self, repo, kind, ref, title, url, date, state, text, key: str = "", pieces: list | None = None) -> bool:
        h = key or hashlib.sha1(text.encode()).hexdigest()
        title = clean(title)[:300]
        old = self.q("SELECT id, hash, model, title, url, date, state FROM docs WHERE repo=? AND kind=? AND ref=?", repo, kind, ref)
        if old and old[0]["hash"] == h and old[0]["model"] == self.embedder.name:
            if [old[0][x] for x in ("title", "url", "date", "state")] != [title, url, date, state]:
                self.q("UPDATE docs SET title=?, url=?, date=?, state=? WHERE id=?", title, url, date, state, old[0]["id"])
            return False
        cs = chunks(text) if pieces is None else pieces
        path = ref if kind == "code" else ref.rsplit("@", 1)[0] if kind == "branch-code" else ""
        head = f"{path} {CAMEL.sub(' ', path)}" if path else f"{kind} {ref} {title}"
        if kind == "branch-code":
            vecs = self._vectors(repo, path, cs)
        else:
            vecs = self.embedder.embed([f"{path or title}\n{c[2]}" for c in cs]) if cs else []
        with self.lock:
            self.db.execute("BEGIN")
            try:
                put = []
                if old:
                    self._forget_doc(old[0]["id"])
                doc = self.db.execute("INSERT INTO docs(repo,kind,ref,title,url,date,state,hash,model,text) VALUES(?,?,?,?,?,?,?,?,?,?)",
                                      (repo, kind, ref, title, url, date, state, h, self.embedder.name, text)).lastrowid
                self._link(doc, repo, kind, ref, text)
                for (a, b, t), v in zip(cs, vecs):
                    cid = self.db.execute("INSERT INTO chunks(doc,a,b,text,vec) VALUES(?,?,?,?,?)",
                                          (doc, a, b, t, np.asarray(v, dtype=np.float32).tobytes())).lastrowid
                    self.db.execute("INSERT INTO chunks_fts(rowid,head,text) VALUES(?,?,?)", (cid, head, f"{t}\n{CAMEL.sub(' ', t)}"))
                    put.append(cid)
                self.db.execute("COMMIT")
            except BaseException:
                self.db.execute("ROLLBACK")
                self._vecs = None
                raise
            if self._vecs and put:
                self._vecs[1].put_many(put, np.stack([np.asarray(v, dtype=np.float32) for v in vecs]), [doc] * len(put))
        if self.job:
            self.job["changed"] += 1
        return True

    def _vectors(self, repo: str, path: str, cs: list) -> list:
        """Embeds pieces of a file; one that another version of the file has already keeps its vector."""
        have = {r["text"]: np.frombuffer(r["vec"], dtype=np.float32) for r in self.q(
            "SELECT c.text, c.vec FROM docs d JOIN chunks c ON c.doc=d.id WHERE d.repo=? AND d.kind='branch-code' AND d.model=? AND d.ref >= ? AND d.ref < ?",
            repo, self.embedder.name, path + "@", path + "A")}                   # "A" comes right after "@"
        new = [c[2] for c in cs if c[2] not in have]
        have.update(zip(new, self.embedder.embed([f"{path}\n{t}" for t in new]) if new else []))
        return [have[c[2]] for c in cs]

    def _forget_doc(self, doc: int) -> None:
        if self._vecs:
            for (c,) in self.db.execute("SELECT id FROM chunks WHERE doc=?", (doc,)).fetchall():
                self._vecs[1].remove(c)
        self.db.execute("DELETE FROM chunks_fts WHERE rowid IN (SELECT id FROM chunks WHERE doc=?)", (doc,))
        self.db.execute("DELETE FROM chunks WHERE doc=?", (doc,))
        self.db.execute("DELETE FROM links WHERE doc=?", (doc,))
        self.db.execute("DELETE FROM docs WHERE id=?", (doc,))

    def _drop(self, repo: str, kind: str, ref: str) -> None:
        with self.lock:
            for r in self.q("SELECT id FROM docs WHERE repo=? AND kind=? AND ref=?", repo, kind, ref):
                self._forget_doc(r["id"])

    def remove(self, repo: str) -> bool:
        if not self.q("SELECT 1 FROM repos WHERE name=?", repo):
            return False
        with self.lock:
            self.db.execute("BEGIN")
            self.db.execute("DELETE FROM chunks_fts WHERE rowid IN (SELECT c.id FROM chunks c JOIN docs d ON d.id=c.doc WHERE d.repo=?)", (repo,))
            self.db.execute("DELETE FROM chunks WHERE doc IN (SELECT id FROM docs WHERE repo=?)", (repo,))
            self.db.execute("DELETE FROM links WHERE repo=?", (repo,))
            self.db.execute("DELETE FROM docs WHERE repo=?", (repo,))
            self.db.execute("DELETE FROM repos WHERE name=?", (repo,))
            self.db.execute("COMMIT")
            self._vecs = None

        def writable(fn, path, _):                         # git marks its object files read-only
            Path(path).chmod(0o600)
            fn(path)
        shutil.rmtree(self.mirror(repo), onexc=writable) if self.mirror(repo).exists() else None
        return True

    # ---- search ----
    def _index(self) -> VectorIndex:
        """The vectors of all pieces, in memory: read once, then changed in place as files change."""
        with self.lock:
            name = self.embedder.name
            if not self._vecs or self._vecs[0] != name:
                n = self.db.execute("SELECT count(*) FROM chunks").fetchone()[0]
                ix = VectorIndex(self.embedder.dim, n + n // 20 + 1024)
                cur = self.db.execute("SELECT c.id, c.doc, c.vec FROM chunks c JOIN docs d ON d.id=c.doc WHERE d.model=?", (name,))
                while rows := cur.fetchmany(10_000):
                    ix.put_many([r[0] for r in rows], np.frombuffer(b"".join(r[2] for r in rows), dtype=np.float32).reshape(-1, ix.dim), [r[1] for r in rows])
                self._vecs = (name, ix)
            return self._vecs[1]

    def search(self, query: str, repo: str = "", kind: str = "", k: int = 8) -> list[dict]:
        """The best pieces for a question: by meaning and by words, merged, then re-ranked. At most two
        pieces per document. "PR 200", "#200" or the name of a branch in the query puts that one first."""
        query = query.strip()[:2000]
        if not query or not self.q("SELECT 1 FROM docs LIMIT 1"):
            return []
        where, args = [], []                               # the filter, on docs
        if repo:
            where.append("(repo=? OR substr(repo, instr(repo, '/') + 1)=?)")
            args += [repo, repo]
        if kinds := sorted({x.strip() for x in kind.split(",") if x.strip()}):
            where.append(f"kind IN ({','.join('?' * len(kinds))})")
            args += kinds
        cond = " AND ".join(where) or "1"
        ok = [r["id"] for r in self.q(f"SELECT id FROM docs WHERE {cond}", *args)] if where else None      # None: all
        if ok == []:
            return []
        rank: dict[int, float] = {}
        sim: dict[int, float] = {}
        for r, (c, s) in enumerate(self._index().search(self.embedder.embed_query(query), 40, ok)):
            if s > 0:
                rank[c] = 1 / (30 + r)
                sim[c] = s
        from .embed import content_words
        words = [w.replace('"', "") for w in dict.fromkeys(content_words(CAMEL.sub(" ", query)) + content_words(query))][:24]
        with self.lock:
            words = rare_words(self.db, "chunks_fts", words, WORD_BUDGET)
        if words:
            # "+rowid": match the words first, then filter; without it SQLite looks up every allowed piece one by one
            only = f" AND +rowid IN (SELECT id FROM chunks WHERE doc IN (SELECT id FROM docs WHERE {cond}))" if where else ""
            rows = self.q(f"SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH ?{only} ORDER BY bm25(chunks_fts, 4.0, 1.0) LIMIT 40",
                          " OR ".join(f'"{w}"' for w in words), *args)
            for r, x in enumerate(rows):
                rank[x["rowid"]] = rank.get(x["rowid"], 0) + 1 / (30 + r)
        named = {m.group(2): (m.group(1) or "").lower() for m in REF.finditer(query)}
        first = []
        for ref, what in named.items():
            for r in self.q(f"SELECT id FROM docs WHERE kind IN (?,?) AND ref=? AND {cond}",
                            *(("issue", "issue") if what == "issue" else ("pr", "pr") if what else ("pr", "issue")), ref, *args):
                first.append(r["id"])
        low = query.lower()                                # a branch by its name; one like "dev" only next to the word "branch"
        first += [b["id"] for b in self.q(f"SELECT id, ref FROM docs WHERE kind='branch' AND instr(?, lower(ref)) AND {cond}", low, *args)
                  if (re.search(r"[/_\d-]", b["ref"]) or "branch" in low)
                  and re.search(rf"(?<![\w/.-]){re.escape(b['ref'].lower())}(?![\w/-])", low)]
        for d in first:
            for c in self.q("SELECT id FROM chunks WHERE doc=? ORDER BY id LIMIT 1", d):
                rank[c["id"]] = 1.0
        if not rank:
            return []
        top = sorted(rank, key=lambda c: -rank[c])[:24]
        rows = {r["id"]: r for r in self.q(f"SELECT id, doc, a, b, text FROM chunks WHERE id IN ({','.join(map(str, top))})")}
        docs = {r["id"]: r for r in self.q("SELECT id, repo, kind, ref, title, url, date, state FROM docs "
                                           f"WHERE id IN ({','.join(str(r['doc']) for r in rows.values())})")}
        top = [c for c in top if c in rows and rows[c]["doc"] in docs]     # a sync may have replaced some meanwhile
        if not top:
            return []
        rr = self.reranker_of()
        rel = rr.scores(query, [f"{docs[rows[c]['doc']]['title']}. {rows[c]['text']}"[:700] for c in top]) if rr and rr.ready else None
        best = max(rank[c] for c in top if rank[c] < 1) if any(rank[c] < 1 for c in top) else 1
        # the re-ranker was trained on prose, so for code the two searches weigh as much as it does
        score = {c: (9.0 if rank[c] >= 1 else (0.5 * rank[c] / best + 0.5 * rel[i] if rel else rank[c] / best)) for i, c in enumerate(top)}
        for c in top:                                      # between equals, what is on the default branch comes first
            if docs[rows[c]["doc"]]["kind"] == "branch-code":
                score[c] *= 0.92
        relevance = {c: rel[i] if rel else None for i, c in enumerate(top)}
        out, per = [], {}
        for c in sorted(top, key=lambda c: -score[c]):
            r, d = rows[c], docs[rows[c]["doc"]]
            one = d["ref"].rsplit("@", 1)[0] if d["kind"] == "branch-code" else r["doc"]      # versions of a file count as one
            if per.get(one, 0) >= 2:
                continue
            per[one] = per.get(one, 0) + 1
            url = d["url"] + (f"#L{r['a']}-L{r['b']}" if d["kind"] in ("code", "branch-code") else "")
            out.append({"repo": d["repo"], "kind": d["kind"], "ref": d["ref"], "title": d["title"], "url": url, "date": d["date"],
                        "state": d["state"], "lines": [r["a"], r["b"]], "text": r["text"], "score": round(min(score[c], 1), 3),
                        "related": self.related(d["repo"], d["kind"], d["ref"], 5), "named": rank[c] >= 1, "similarity": round(sim.get(c, 0.0), 3),
                        "relevance": None if relevance[c] is None else round(relevance[c], 3)})
            if len(out) >= k:
                break
        return out

    def for_chat(self, query: str, k: int = 5) -> list[dict]:
        """Pieces good enough to put before the chat model unasked; [] when the question isn't about a repository."""
        hits = self.search(query, k=k * 2)
        about = any(r["name"].split("/")[1].lower() in query.lower() for r in self.q("SELECT name FROM repos"))
        good = [h for h in hits if h["named"] or (h["relevance"] or 0) >= 0.3 or h["similarity"] >= (0.45 if about else 0.55)]
        return good[:k]

    # ---- what belongs together ----
    def related(self, repo: str, kind: str, ref: str, k: int = 8) -> dict:
        """Exact links, no guessing: for a file the pull requests, commits and branches that changed it; for a
        pull request or issue what closes or mentions it. {relation: {"total": n, "items": newest first}}"""
        path = ref.rsplit("@", 1)[0] if kind == "branch-code" else ref
        asks = {"code": [("changed by", "touches", ("pr", "commit", "branch"))], "issue": [("closed by", "closes", ("pr", "commit")), ("mentioned in", "mentions", ("pr", "issue", "commit"))],
                "pr": [("mentioned in", "mentions", ("pr", "issue", "commit"))]}
        out = {}
        for name, how, kinds in asks.get("code" if kind == "branch-code" else kind, []):
            for from_kind in kinds:
                rows = self.q("SELECT d.kind, d.ref, d.title, d.url, d.date, d.state FROM links l JOIN docs d ON d.id=l.doc "
                              "WHERE l.repo=? AND l.how=? AND l.ref=? AND d.kind=? ORDER BY d.date DESC", repo, how, path, from_kind)
                if from_kind == "commit" and kind in ("pr", "issue"):       # a merge or squash commit only repeats its pull request's number
                    rows = [r for r in rows if not re.search(rf"\(#{re.escape(ref)}\)$|^Merge pull request #{re.escape(ref)}\b", r["title"])]
                if rows:
                    label = {"pr": "pull requests", "issue": "issues", "commit": "commits", "branch": "branches"}[from_kind]
                    out[f"{name} {label}"] = {"total": len(rows), "items": [dict(r) for r in rows[:k]]}
        if kind == "pr":
            r = self.q("SELECT i.kind, i.ref, i.title, i.url, i.date, i.state FROM docs p JOIN links l ON l.doc=p.id JOIN docs i ON i.repo=p.repo "
                       "AND i.kind='issue' AND i.ref=l.ref WHERE p.repo=? AND p.kind='pr' AND p.ref=? AND l.how='closes'", repo, ref)
            if r:
                out["closes issues"] = {"total": len(r), "items": [dict(x) for x in r[:k]]}
        return out

    # ---- reading one thing in full ----
    def read(self, ref: str, repo: str = "", offset: int = 0, limit: int = 30_000) -> dict:
        """A file by path, "path@branch" or "path@pr/200" for one that is elsewhere, "PR 200", "issue 12",
        "branch x", a commit or release, or "diff 200" / "diff x" for what a PR or a branch changes."""
        names = [r["name"] for r in self.q("SELECT name FROM repos ORDER BY name") if not repo or repo in (r["name"], r["name"].split("/")[1])]
        if not names:
            raise ValueError("No such repository in Brain.")
        ref = ref.strip()
        m = re.match(r"(?i)^(?:(pr|pull|issue|diff|commit|release|wiki|branch)(?=[\s#]|\d+$))?\s*#?\s*(.+)$", ref)
        want, key = (m.group(1) or "").lower(), m.group(2).strip()
        for name in names:
            if want == "diff":
                r = self.q("SELECT hash, title, url FROM docs WHERE repo=? AND kind='pr' AND ref=?", name, key)
                if r:
                    meta = json.loads(r[0]["hash"][:r[0]["hash"].index("}") + 1])
                    text = self._diff(name, meta["base"], meta["head"])
                    return self._page({"repo": name, "kind": "diff", "ref": key, "title": r[0]["title"], "url": r[0]["url"] + "/files"}, text, offset, limit)
                refs, main = self._refs(name), self._state(name).get("branch", "main")
                if key in refs:
                    return self._page({"repo": name, "kind": "diff", "ref": key, "title": key, "url": f"https://github.com/{name}/compare/{quote(main)}...{quote(key)}"},
                                      self._diff(name, self._base(name, main, refs[key][0]), refs[key][0]), offset, limit)
                continue
            if not want and "@" in ref and (d := self._file_at(name, ref)):
                return self._page({**d, "related": self.related(name, "code", d["ref"], 30)}, d.pop("text"), offset, limit)
            kinds = {"pr": ["pr"], "pull": ["pr"], "": ["code", "pr", "issue", "branch", "commit", "release", "wiki"]}.get(want, [want])
            for kind in kinds:
                k = key[:12] if kind == "commit" else (key if want else ref.lstrip("#"))
                r = self.q("SELECT * FROM docs WHERE repo=? AND kind=? AND ref=?", name, kind, k)
                if not r and kind == "code":
                    r = self.q("SELECT * FROM docs WHERE repo=? AND kind='code' AND substr(ref, -length(?)) = ? LIMIT 2", name, "/" + k, "/" + k)
                    r = r if len(r) == 1 else []
                if r:
                    d = r[0]
                    return self._page({**{x: d[x] for x in ("repo", "kind", "ref", "title", "url", "date", "state")},
                                       "related": self.related(name, kind, d["ref"], 30)}, d["text"], offset, limit)
        raise ValueError(f"Nothing called “{ref}” there.")

    def _file_at(self, repo: str, ref: str) -> dict | None:
        """"path@branch": the file as it is there. Names are looked up, never handed to git as typed."""
        refs = self._refs(repo)
        for m in re.finditer("@", ref):
            path, at = ref[:m.start()].strip().lstrip("/"), ref[m.end():].strip()
            if not path or at not in refs:
                continue
            row = self.git(repo, "--literal-pathspecs", "ls-tree", "-l", "-z", refs[at][0], "--", path).decode("utf-8", "replace").split("\0")[0]
            if not row or row.split("\t", 1)[1] != path or row.split()[1] != "blob":
                continue
            _, _, sha, size = row.split("\t", 1)[0].split()
            if why_skip(path, int(size)):
                raise ValueError(f"“{path}” is left out: it is a lock file, a very large file or one that holds secrets.")
            raw = self.git(repo, "cat-file", "blob", sha)
            if b"\0" in raw[:8000]:
                raise ValueError(f"“{path}” is not a text file.")
            return {"repo": repo, "kind": "branch-code", "ref": path, "title": f"{path}@{at}", "date": refs[at][1], "state": self._where(refs[at][2]),
                    "url": f"https://github.com/{repo}/blob/{refs[at][0]}/{quote(path)}", "text": clean(raw.decode("utf-8", "replace"))}
        return None

    def _diff(self, repo: str, base: str, head: str) -> str:
        """A pull request's diff from the mirror, without the files that hold secrets by name."""
        rng = f"{base}...{head}"
        try:
            paths = [p for p in self.git(repo, "diff", "--no-renames", "--name-only", "-z", rng).decode("utf-8", "replace").split("\0")
                     if p and not SECRET_FILE.search(p) and not LOCK_FILE.search(p)]
            if not paths:
                return "(no text changes)"
            out = b"".join(self.git(repo, "--literal-pathspecs", "diff", "--no-renames", rng, "--", *paths[i:i + 100])
                           for i in range(0, len(paths), 100))
        except RuntimeError as e:
            raise ValueError(f"The diff can't be shown: {e}") from None
        return clean(out.decode("utf-8", "replace"))

    @staticmethod
    def _page(d: dict, text: str, offset: int, limit: int) -> dict:
        offset = max(0, offset)
        limit = max(500, min(limit, 200_000))
        part = text[offset:offset + limit]
        end = offset + len(part)
        return {**d, "text": part, "size": len(text), "next": end if end < len(text) else None}

    # ---- keeping up ----
    async def loop(self) -> None:
        while True:
            await asyncio.sleep(120)
            try:
                old = []
                for r in self.q("SELECT name, state FROM repos"):
                    st = json.loads(r["state"])
                    if time.time() - max(st.get("synced") or 0, st.get("tried") or 0) > SYNC_EVERY_H * 3600:
                        old.append(r["name"])
                if old and not self.running():
                    self.start(old)
            except Exception:  # noqa: BLE001 - tried again on the next round
                log.exception("repository sync check failed")

    def start_loop(self) -> None:
        self.timer = asyncio.create_task(self.loop())

    def stop(self) -> None:
        for t in (self.timer, self.task):
            if t:
                t.cancel()


def render_related(rel: dict | None) -> str:
    """One line per relation: "Changed by pull requests (12): #200 Sort invoices (merged, 2026-11-02); ..."."""
    out = []
    for name, r in (rel or {}).items():
        items = "; ".join(f"{'#' if x['kind'] in ('pr', 'issue') else ''}{x['ref']}{'' if x['kind'] == 'branch' else ' ' + x['title'][:90]}"
                          f" ({', '.join(y for y in (x['state'], (x['date'] or '')[:10]) if y)})" for x in r["items"])
        more = f"; and {r['total'] - len(r['items'])} more" if r["total"] > len(r["items"]) else ""
        out.append(f"{name[0].upper()}{name[1:]} ({r['total']}): {items}{more}")
    return "\n".join(out)


def render(hits: list[dict], clip: int = 1400) -> str:
    """Search hits as plain text for a model."""
    out = []
    for h in hits:
        name = {"code": f"{h['ref']}:{h['lines'][0]}-{h['lines'][1]}", "pr": f"PR #{h['ref']} {h['title']}",
                "branch-code": f"{h['title']}:{h['lines'][0]}-{h['lines'][1]} NOT ON THE DEFAULT BRANCH", "branch": f"Branch {h['ref']}",
                "issue": f"Issue #{h['ref']} {h['title']}", "commit": f"Commit {h['ref']} {h['title']}"}.get(h["kind"], f"{h['kind']} {h['ref']}")
        extra = ", ".join(x for x in (h["state"], (h["date"] or "")[:10]) if x)
        out.append(f"## {name}{f' ({extra})' if extra else ''} [{h['repo']}]\n{h['url']}\n{h['text'][:clip]}"
                   + (f"\n{rel}" if (rel := render_related(h.get("related"))) else ""))
    return "\n\n".join(out)
