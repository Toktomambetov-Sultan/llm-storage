"""Brain as an MCP server: any MCP client (Claude Code, Claude Desktop, other agents) can recall,
save and forget memories on purpose, instead of only being overheard by the hook.

  brain mcp          run it over stdio (register: claude mcp add --scope user brain -- brain mcp)

It is a thin client of the running app (`brain serve`, $BRAIN_URL), like the hook and the CLI,
so the memory keeps one owner. The folder the client starts it in names the project, so recall
puts that project's notes first and saved notes record where they came from.
"""
from __future__ import annotations

import os

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations

from .cli import base_url, call

INSTRUCTIONS = """Brain is the user's long-term memory, built from their past conversations with Claude.
Use `recall` before work that may depend on earlier decisions, preferences, fixes or project facts.
Use `remember` when you learn something durable worth knowing in a later session: a decision, a
preference, how a problem was fixed, where something lives. One fact per call, in plain words,
with dates for things that may change. Never save secrets, keys or passwords.
Brain also indexes GitHub repositories the user added. Use `search_repo` for why something was built,
earlier decisions in pull requests and issues, or code in a repository that isn't checked out here,
and `read_repo` to open one result in full."""

server = MCPServer(name="brain", title="Brain memory", instructions=INSTRUCTIONS)


def _cwd() -> str:
    return os.environ.get("BRAIN_MCP_CWD") or os.getcwd()


def _safe(fn, *a, **kw):
    try:
        return fn(*a, **kw)
    except SystemExit as e:                     # cli.call reports problems this way
        return {"error": str(e)}


@server.tool(annotations=ToolAnnotations(readOnlyHint=True))
def recall(query: str, k: int = 5) -> str:
    """Notes from long-term memory relevant to a question or task, the current project's first.
    Each note has an id (for get_note or forget), where it came from and its date."""
    r = _safe(call, "POST", "/api/agent/recall", {"query": query, "cwd": _cwd(), "k": max(1, min(k, 12))})
    if "error" in r:
        return r["error"]
    if not r["notes"]:
        return "Nothing relevant in memory."
    return "\n\n".join(f"[{n['id']}] {n['title']} ({n['source']}, {n['created'][:10]}{'' if n.get('reviewed', True) else ', not reviewed by the user'})\n{n['content']}" for n in r["notes"])


@server.tool()
def remember(fact: str, kind: str = "") -> str:
    """Save something durable to long-term memory. It is linked to related notes, merged into one
    that says the same, or replaces one it updates. kind: episodic (an event), semantic (a fact)
    or procedural (how something is done); leave empty to let Brain decide."""
    fact = fact.strip()
    if not fact:
        return "Nothing to save."
    r = _safe(call, "POST", "/api/memory/notes",
              {"content": fact[:8000], "kind": kind or None, "cwd": _cwd()}, timeout=180)
    if "error" in r:
        return r["error"]
    ev = r.get("events") or []
    if not ev:
        return "Nothing new: memory already had this."
    return "\n".join(f"{e.get('type')}: {e.get('title') or ''} [{e.get('id', '')}]" for e in ev)


@server.tool(annotations=ToolAnnotations(readOnlyHint=True))
def get_note(note_id: str) -> str:
    """One note in full: content, links, and whether a newer note replaced it."""
    r = _safe(call, "GET", f"/api/memory/notes/{note_id}")
    if "error" in r:
        return r["error"]
    links = "\n".join(f"- [{l['id']}] {l.get('title') or ''}" for l in r.get("links") or [])
    old = f"\nReplaced on {r['replaced_on'][:10]} by [{r['superseded_by']}]." if r.get("superseded_by") else ""
    return f"[{r['id']}] {r['title']} ({r['kind']}, {r['created'][:10]}){old}\n{r['content']}" + (f"\nLinks:\n{links}" if links else "")


@server.tool(annotations=ToolAnnotations(destructiveHint=True))
def forget(note_id: str, reason: str) -> str:
    """Delete a note that is wrong or must not be kept (for example it holds a secret). Prefer
    remember with the corrected fact when something merely changed: that keeps the history."""
    r = _safe(call, "DELETE", f"/api/memory/notes/{note_id}")
    if "error" in r:
        return r["error"]
    return f"Forgot {note_id} ({reason.strip()[:200]})."


@server.tool(annotations=ToolAnnotations(readOnlyHint=True))
def search_repo(query: str, repo: str = "", kind: str = "", k: int = 6) -> str:
    """Search the user's indexed GitHub repositories: code on every branch, pull requests with
    their reviews and comments, issues, commits and releases. Results also list exact links: which pull requests,
    commits and branches changed a file, what closes or mentions an issue. Code marked NOT ON THE DEFAULT BRANCH is
    unmerged or was dropped: say so when you use it. repo: owner/name or name (empty: all).
    kind, comma separated (empty: all): code (the default branch), branch-code (only what other branches
    and pull requests have), branch (overviews: commits and changed files), pr, issue, commit, release, wiki."""
    from .repos import render
    r = _safe(call, "POST", "/api/repos/search", {"query": query, "repo": repo, "kind": kind, "k": max(1, min(k, 15))})
    if "error" in r:
        return r["error"]
    return render(r["hits"]) or "Nothing found in the indexed repositories."


@server.tool(annotations=ToolAnnotations(readOnlyHint=True))
def read_repo(ref: str, repo: str = "", offset: int = 0) -> str:
    """One thing from an indexed repository in full: a file path (on the default branch), "path@branch" or
    "path@pr/200" for a file elsewhere, "branch x", "PR 200", "issue 12", "commit <sha>",
    "release <tag>", "diff 200" or "diff x" for what a pull request or a branch changes. A file starts with
    the pull requests, commits and branches that changed it, an issue with what closes or mentions it. Long texts come in parts: pass the
    offset given at the end to read on."""
    from urllib.parse import urlencode
    r = _safe(call, "GET", "/api/repos/read?" + urlencode({"ref": ref, "repo": repo, "offset": max(0, offset)}))
    if "error" in r:
        return r["error"]
    more = f"\n\n[{r['size'] - r['next']} more characters: read on with offset={r['next']}]" if r.get("next") else ""
    from .repos import render_related
    links = render_related(r.get("related")) if not offset else ""
    return f"{r['kind']} {r['ref']} {r['title']} [{r['repo']}]\n{r['url']}\n{links}\n\n{r['text']}{more}"


def main() -> None:
    server.run("stdio")


if __name__ == "__main__":
    main()
