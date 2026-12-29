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
with dates for things that may change. Never save secrets, keys or passwords."""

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
    return "\n\n".join(f"[{n['id']}] {n['title']} ({n['source']}, {n['created'][:10]})\n{n['content']}" for n in r["notes"])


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


def main() -> None:
    server.run("stdio")


if __name__ == "__main__":
    main()
