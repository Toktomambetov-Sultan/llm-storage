"""What a Claude Code session is about to do, in words, so that notes can come to mind at that moment.

"Finish this" says almost nothing; opening a stylesheet or asking for `git status` says a lot. Claude reads
what a hook adds together with the result of the tool, so it is no use to wait for the deciding step: a note
about commits has to come at `git status`, one about pages when the page is opened, not after it is changed.

situation() turns a tool call into (key, phrases): the key, so each kind of work is looked up once per
session, and phrases as the situations of notes are written (intuition.py), to compare with them. Work that
tells nothing gives None. Only the name of the program and its subcommand are looked at, nothing is stored.
"""
from __future__ import annotations

import re

FILES: list[tuple[str, str, tuple[str, ...]]] = [       # pattern of the path, key, phrases
    (r"(^|/)(tests?|e2e|__tests__|spec)/|(^|/)test_[^/]+$|[._](test|spec)\.\w+$", "tests", ("write or change automated tests",)),
    (r"(^|/)(migrations?|alembic)/|\.sql$", "schema", ("change the database schema", "write a database migration")),
    (r"(^|/)(dockerfile[^/]*|docker-compose[^/]*|compose\.ya?ml)$", "docker", ("change the Docker setup",)),
    (r"(^|/)\.github/workflows/|(^|/)\.gitlab-ci", "ci", ("change the CI pipeline",)),
    (r"\.(css|scss|less|html?|jsx|tsx|vue|svelte)$|(^|/)web/.*\.m?js$", "page", ("build or change a web page or dashboard", "design a layout or panel")),
    (r"\.(tex|bib)$", "paper", ("write a paper or thesis",)),
    (r"\.(docx?|pdf|rtf)$", "document", ("write a document or report",)),
    (r"\.(pptx?|key)$", "slides", ("make presentation slides",)),
    (r"\.(md|mdx|rst)$", "docs", ("write documentation or a readme",)),
]
COMMANDS: list[tuple[str, str, tuple[str, ...]]] = [    # pattern at the start of a command
    (r"git (status|diff|add|commit|push|stash)\b", "commit", ("commit and push finished changes",)),
    (r"git (fetch|pull|merge|rebase|cherry-pick)\b|gh pr (merge|update-branch)\b", "integrate", ("update a branch with main", "merge a branch or pull request", "resolve merge conflicts")),
    (r"git (reset|clean|restore|checkout --)", "undo", ("discard or undo changes in git",)),
    (r"gh pr (create|edit|view|checks|diff|list)\b", "pr", ("open or finish a pull request",)),
    (r"gh issue\b", "issue", ("work on a GitHub issue",)),
    (r"(rm|rmdir|del|remove-item)\b", "delete", ("delete files or folders",)),
    (r"docker(-compose| compose)?\b", "docker-run", ("build or restart a Docker container",)),
    (r"(kubectl|helm|devspace|terraform|ansible\S*)\b", "deploy", ("deploy or work on a server or cluster",)),
    (r"(alembic|prisma|flyway)\b|\S*manage\.py migrate", "schema", ("change the database schema", "write a database migration")),
    (r"(psql|mysql|sqlite3|mongosh?|redis-cli)\b", "database", ("query or change data in the database",)),
    (r"(pytest|jest|vitest|playwright|go test|cargo test|(npm|pnpm|yarn)( run)? test|(uv run|npx|python -m) (pytest|jest|vitest|playwright))\b", "run-tests", ("run the tests",)),
    (r"(pip3?|uv|npm|pnpm|yarn|cargo|go) (install|add|get|i)\b", "dependency", ("add or upgrade a dependency",)),
    (r"(ssh|scp|rsync)\b", "server", ("work on a remote server",)),
]
_FILES = [(re.compile(p, re.I), k, ph) for p, k, ph in FILES]
_COMMANDS = [(re.compile(p, re.I), k, ph) for p, k, ph in COMMANDS]
# what may stand before the program: cd somewhere &&, VAR=x, sudo, git -C path
_LEAD = re.compile(r"^(?:\w+=\S*\s+|sudo\s+|timeout\s+\S+\s+|time\s+)*")
_GIT_OPT = re.compile(r"^git\s+(?:-C\s+(?:\"[^\"]*\"|\S+)\s+|-c\s+\S+\s+)+", re.I)


def situation(tool: str, path: str = "", command: str = "") -> tuple[str, tuple[str, ...]] | None:
    if tool in ("Bash", "PowerShell"):
        for part in re.split(r"&&|\|\||[;|\n]", command[:2000]):
            part = _GIT_OPT.sub("git ", _LEAD.sub("", part.strip()))
            for rx, key, phrases in _COMMANDS:
                if rx.match(part):
                    return key, phrases
        return None
    p = path.replace("\\", "/")
    for rx, key, phrases in _FILES if p else []:
        if rx.search(p):
            return key, phrases
    return None
