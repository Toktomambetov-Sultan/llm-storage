"""The `brain` command: run Brain, and use its memory from scripts, skills and other agents.

  brain serve [--port N]               run the app and API (http://127.0.0.1:4800)
  brain status                         is it running, how many notes, what the agent bridge is doing
  brain recall "question" [--cwd DIR] [-k N] [--json]
                                       notes worth knowing, this folder's project first
  brain remember "fact"                save a note (linked and merged like any other)
  brain rule "text" [--project NAME]   a rule every session starts with (--project: only in that project)
  brain rule                           the rules in force
  brain reflect [--now]                what Brain learned from how it did (--now: look back now)
  brain practice [--now]               how well the right notes come up, and notes that may be out of date
  brain style [--now]                  how you build each kind of project (--now: write it from your notes now)
  brain learn TRANSCRIPT [--now]       queue a Claude Code session to be learned (--now: don't wait)
  brain hook install|uninstall|status [--settings FILE]
                                       wire the Claude Code hook into ~/.claude/settings.json
  brain autostart on|off|status        start Brain hidden when you log in to Windows, so the hook
                                       always finds it
  brain mcp [install|uninstall]        run the MCP server (stdio), or register it with Claude Code
                                       for every project (claude mcp add --scope user)

  brain repo add URL | list | sync | remove OWNER/NAME
                                       GitHub repositories as knowledge: code, PRs, issues, commits
  brain repo search "question" [--kind code,branch-code,branch,pr,issue,commit,release] [-k N]
  brain repo read REF                  a file path, "path@branch", "PR 200", "issue 12", "branch x",
                                       "diff 200", "diff branch"

Every command but `serve` and `hook` talks to the running app at $BRAIN_URL (default
http://127.0.0.1:4800), so the memory has one owner and nothing reads its files behind its back.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import urllib.error
import urllib.request
from pathlib import Path

HOOK = Path(__file__).resolve().parent / "hooks" / "brain-hook.js"
HOOK_EVENTS = {"UserPromptSubmit": 5, "PostToolUse": 3, "Stop": 5, "SessionEnd": 5}     # event -> timeout (s)
HOOK_TOOLS = {"PostToolUse": "Read|Edit|Write|Bash|PowerShell"}
MARK = "brain-hook.js"


def base_url() -> str:
    return os.environ.get("BRAIN_URL", "http://127.0.0.1:4800").rstrip("/")


def call(method: str, route: str, body: dict | None = None, timeout: float = 30) -> dict:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(base_url() + route, data=data, method=method,
                                 headers={"content-type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        try:
            detail = json.loads(e.read()).get("detail")
        except (ValueError, AttributeError):
            detail = None
        raise SystemExit(f"brain: {detail or e}")
    except (urllib.error.URLError, OSError):
        raise SystemExit(f"brain: not running at {base_url()} (start it with `brain serve`)")


# ---- hook wiring ----
def settings_path(arg: str | None) -> Path:
    return Path(arg).expanduser() if arg else Path.home() / ".claude" / "settings.json"


def hook_command() -> str:
    return f'node "{HOOK.as_posix()}"'


def _ours(group: dict) -> bool:
    return any(MARK in str(h.get("command", "")) for h in group.get("hooks") or [])


def hook_install(path: Path) -> str:
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    if path.exists():
        shutil.copy2(path, path.with_name(path.name + ".brain-backup"))
    hooks = data.setdefault("hooks", {})
    for event, timeout in HOOK_EVENTS.items():
        groups = [g for g in hooks.get(event) or [] if not _ours(g)]
        only = {"matcher": HOOK_TOOLS[event]} if event in HOOK_TOOLS else {}
        groups.append({**only, "hooks": [{"type": "command", "command": hook_command(), "timeout": timeout}]})
        hooks[event] = groups
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return f"Hook installed in {path} for {', '.join(HOOK_EVENTS)}. New sessions pick it up."


def hook_uninstall(path: Path) -> str:
    if not path.exists():
        return "No settings file: nothing to remove."
    data = json.loads(path.read_text(encoding="utf-8"))
    hooks = data.get("hooks") or {}
    removed = 0
    for event in list(hooks):
        keep = [g for g in hooks[event] if not _ours(g)]
        removed += len(hooks[event]) - len(keep)
        if keep:
            hooks[event] = keep
        else:
            del hooks[event]
    if not hooks:
        data.pop("hooks", None)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return f"Removed {removed} Brain hook entr{'y' if removed == 1 else 'ies'} from {path}."


def hook_status(path: Path) -> str:
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    on = [e for e, gs in (data.get("hooks") or {}).items() if any(_ours(g) for g in gs)]
    if not on:
        return "Hook not installed."
    new = [e for e in HOOK_EVENTS if e not in on]
    return f"Hook installed for: {', '.join(on)}" + (f". New since: {', '.join(new)} (run `brain hook install` again)" if new else "")


# ---- start at login (Windows) ----
def startup_dir() -> Path:
    env = os.environ.get("BRAIN_STARTUP_DIR")
    if env:
        return Path(env)
    return Path(os.environ.get("APPDATA", Path.home())) / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "Startup"


def autostart(action: str) -> str:
    f = startup_dir() / "brain-memory.vbs"
    if action == "status":
        return f"Starts at login ({f})." if f.exists() else "Does not start at login."
    if action == "off":
        if f.exists():
            f.unlink()
        return "Brain will no longer start at login."
    if os.name != "nt" and "BRAIN_STARTUP_DIR" not in os.environ:
        raise SystemExit("brain: autostart is for Windows; elsewhere run `brain serve` from your login items.")
    exe = shutil.which("brain")
    cmd = f'""{exe}"" serve' if exe else f'""{sys.executable}"" -m brain.cli serve'
    # a .vbs runs the command with no console window; Brain's own folder is its working directory
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text('Set sh = CreateObject("WScript.Shell")\r\n'
                 f'sh.CurrentDirectory = "{Path.home()}"\r\n'
                 f'sh.Run "{cmd}", 0, False\r\n', encoding="utf-8")
    return f"Brain will start hidden at login ({f})."


# ---- MCP registration with Claude Code ----
def mcp_register(action: str) -> str:
    import subprocess
    claude = shutil.which("claude")
    if not claude:
        raise SystemExit("brain: the claude command is not on PATH")
    exe = shutil.which("brain")
    if action == "install" and not exe:
        raise SystemExit("brain: install the brain command first (uv tool install -e .)")
    subprocess.run([claude, "mcp", "remove", "--scope", "user", "brain"], capture_output=True, text=True)
    if action == "uninstall":
        return "Removed the brain MCP server from Claude Code."
    r = subprocess.run([claude, "mcp", "add", "--scope", "user", "brain", "--", exe, "mcp"], capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f"brain: claude mcp add failed: {(r.stderr or r.stdout).strip()[:300]}")
    return "Registered: every Claude Code session now has the brain tools (recall, remember, get_note, forget)."


# ---- commands ----
def repo_cmd(a) -> None:
    import time
    from urllib.parse import quote, urlencode
    what = " ".join(a.what)
    if a.action in ("add", "remove", "search", "read") and not what:
        raise SystemExit(f"brain: `brain repo {a.action}` needs an argument")
    if a.action in ("add", "sync"):
        call("POST", "/api/repos" if what else "/api/repos/sync", {"repo": what} if what else None)
        last = ""
        while True:
            r = call("GET", "/api/repos")
            j = r["job"]
            step = j["step"].rstrip("…")
            if step and step != last:
                last = step
                print(f"{j['repo']}: {step}", flush=True)
            if not r["running"]:
                break
            time.sleep(1)
        if j["error"]:
            raise SystemExit(f"brain: {j['error']}")
        print(f"Done in {j['finished'] - j['started']:.0f} s, {j['changed']} documents read.")
    if a.action in ("add", "sync", "list"):
        for x in call("GET", "/api/repos")["repos"]:
            print(f"{x['name']}: " + (", ".join(f"{n} {k}" for k, n in x["counts"].items()) or "nothing read yet") + f" ({x['pieces']} pieces)")
    elif a.action == "remove":
        call("DELETE", "/api/repos/" + quote(what), timeout=120)
        print(f"Removed {what}.")
    elif a.action == "search":
        from .repos import render
        print(render(call("POST", "/api/repos/search", {"query": what, "repo": a.repo, "kind": a.kind, "k": a.k})["hits"], 600) or "Nothing found.")
    elif a.action == "read":
        from .repos import render_related
        r = call("GET", "/api/repos/read?" + urlencode({"ref": what, "repo": a.repo, "limit": 200000}))
        if links := render_related(r.get("related")):
            print(links, file=sys.stderr)                  # not part of the file: `brain repo read x > x` stays clean
        print(r["text"])


def show_rules(rules: list[dict]) -> None:
    print(f"Rules ({len(rules)}):" if rules else "No rules yet.")
    for x in rules:
        print(f"  {x['id']}  [{x['project'] or 'everywhere'}{', learned' if x['learned'] else ''}{'' if x['given'] else ', does not fit at the start'}]  {x['content']}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="brain", description="Long-term memory for you and your agents.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("serve", help="run the app and API")
    p.add_argument("--port", type=int)
    sub.add_parser("status", help="is it running, and what the agent bridge is doing")
    p = sub.add_parser("recall", help="notes worth knowing about a question")
    p.add_argument("query")
    p.add_argument("--cwd", default=os.getcwd())
    p.add_argument("-k", type=int, default=5)
    p.add_argument("--json", action="store_true")
    p = sub.add_parser("remember", help="save a note")
    p.add_argument("text")
    p = sub.add_parser("rule", help="write a rule every session starts with, or list the rules")
    p.add_argument("text", nargs="?", default="")
    p.add_argument("--project", default="", help="the project it holds in (default: everywhere)")
    p = sub.add_parser("learn", help="queue a Claude Code session transcript to be learned")
    p.add_argument("transcript", nargs="?")
    p.add_argument("--now", action="store_true", help="learn what is queued now, without waiting")
    p = sub.add_parser("backup", help="the notes' own git history: status, now, restore")
    p.add_argument("action", nargs="?", default="status", choices=["status", "now", "restore"])
    p.add_argument("note", nargs="?", default="", help="restore: the note's id")
    p.add_argument("commit", nargs="?", default="", help="restore: from this commit (default: the last that has it)")
    p = sub.add_parser("reflect", help="what Brain learned from looking back at how it did; --now looks back now")
    p.add_argument("--now", action="store_true")
    p = sub.add_parser("practice", help="how well the right notes come up, and notes the code speaks against; --now practises now")
    p.add_argument("--now", action="store_true")
    p = sub.add_parser("style", help="how you build each kind of project; --now writes it from your notes now")
    p.add_argument("--now", action="store_true")
    p = sub.add_parser("hook", help="wire the Claude Code hook")
    p.add_argument("action", choices=["install", "uninstall", "status"])
    p.add_argument("--settings", help="settings file (default ~/.claude/settings.json)")
    p = sub.add_parser("mcp", help="the MCP server: recall, remember, get_note, forget")
    p.add_argument("action", nargs="?", default="run", choices=["run", "install", "uninstall"])
    p = sub.add_parser("repo", help="GitHub repositories as knowledge")
    p.add_argument("action", choices=["add", "list", "sync", "remove", "search", "read"])
    p.add_argument("what", nargs="*")
    p.add_argument("--kind", default="")
    p.add_argument("--repo", default="")
    p.add_argument("-k", type=int, default=8)
    p = sub.add_parser("autostart", help="start Brain when you log in (Windows)")
    p.add_argument("action", choices=["on", "off", "status"])
    a = ap.parse_args(argv)

    if a.cmd == "serve":
        if a.port:
            os.environ["BRAIN_PORT"] = str(a.port)
        from .server import main as serve
        serve()
    elif a.cmd == "status":
        r = call("GET", "/api/agent", timeout=5)
        print(f"Running at {base_url()}: {r['notes']} notes, engine {r['mode']}.")
        print(f"Agents: recall {'on' if r['recall'] else 'off'}, learning {'on' if r['learn'] else 'off'} "
              f"(after {r['idle_min']:g} min quiet), {r['pending']} session(s) waiting, "
              f"{r['learned_sessions']} learned, {r['recalls']} recalls since start.")
    elif a.cmd == "recall":
        r = call("POST", "/api/agent/recall", {"query": a.query, "cwd": a.cwd, "k": a.k})
        if a.json:
            print(json.dumps(r, indent=2, ensure_ascii=False))
        else:
            print(r["context"] or "Nothing relevant in memory.")
    elif a.cmd == "remember":
        r = call("POST", "/api/memory/notes", {"content": a.text}, timeout=180)
        for e in r.get("events") or []:
            print(f"{e.get('type', 'note')}: {e.get('title') or e.get('id', '')}")
    elif a.cmd == "rule":
        if a.text:
            r = call("POST", "/api/memory/rules", {"content": a.text, "project": a.project})
            print(f"Rule saved: {r['title']} [{r['scope'] or 'everywhere'}]")
        else:
            show_rules(call("GET", "/api/memory/reflection")["rules"])
    elif a.cmd == "backup":
        if a.action == "restore":
            r = call("POST", "/api/memory/backup/restore", {"id": a.note, "commit": a.commit})
            print(f"Restored {r['note']['title']} from {r['commit']}.")
            return
        r = call("POST" if a.action == "now" else "GET", "/api/memory/backup", {} if a.action == "now" else None, timeout=120)
        print("Backup is off." if r["off"] else f"{r['path']}" if r["commits"] else "No backup yet: it is made after a sleep, or with `brain backup now`.")
        for c in r["commits"]:
            print(f"  {c['id']}  {c['at'][:16]}  {c['what']}")
    elif a.cmd == "reflect":
        if a.now:
            r = call("POST", "/api/memory/reflect", {}, timeout=900)
            print(r.get("skipped") or f"Read {r['read']} exchange(s): {r['helped']} note(s) helped, {r['misled']} misled, "
                                      f"{len(r['lessons'])} rule(s) learned, {len(r['missed'])} note(s) that should have come up, "
                                      f"{len(r['gaps'])} open question(s), {r['prepared']} note(s) thought about.")
        v = call("GET", "/api/memory/reflection")
        show_rules(v["rules"])
        if v["gaps"]:
            print("Could not answer:")
            for g in v["gaps"]:
                print(f"  {g['question']}")
        print(f"{v['waiting']} exchange(s) waiting for the next reflection.")
    elif a.cmd == "practice":
        if a.now:
            r = call("POST", "/api/memory/practice", {}, timeout=1800)
            print(r.get("skipped") or f"Read {r['read']} past request(s), learned {r['learned']}, checked {r['checked']} note(s) with {r['calls']} model call(s)."
                  + (f" Stopped early: {r['error']}" if r.get("error") else ""))
        v = call("GET", "/api/memory/practice")
        if score := next((x for x in reversed(v["scores"]) if x["of"]), None):
            print(f"The right note came up for {score['right']} of {score['of']} past requests put aside.")
        for n in v["doubted"]:
            print(f"May be out of date: {n['title']} [{n['source']}]\n  The code now: {n['doubt']}")
        print(f"{sum(v['today'].values())} of {v['limit']} model calls used today.")
    elif a.cmd == "style":
        if a.now:
            r = call("POST", "/api/memory/playbooks", {}, timeout=900)
            print(r.get("skipped") or f"Wrote {len(r['written'])} note(s), updated {len(r['changed'])}, with {r['calls']} model call(s).")
        v = call("GET", "/api/memory/playbooks")
        for n in v["notes"]:
            print(f"{n['title']} [{n['id']}]" + (" (edited by you)" if n["by_hand"] else ""))
        if not v["notes"]:
            print("Nothing written yet: it happens during deep sleep, or with `brain style --now`.")
    elif a.cmd == "learn":
        if a.transcript:
            r = call("POST", "/api/agent/learn", {"transcript": str(Path(a.transcript).resolve()), "final": a.now})
            print(f"Queued ({r['queued']} waiting)." + ("" if r["learn"] else " Learning is off in Brain's settings."))
        if a.now or not a.transcript:
            r = call("POST", "/api/agent/learn/run")
            print("Learning started: see the Import page." if r["started"] else "Nothing to learn right now.")
    elif a.cmd == "hook":
        if not HOOK.exists():
            raise SystemExit(f"brain: hook script missing at {HOOK}")
        path = settings_path(a.settings)
        print({"install": hook_install, "uninstall": hook_uninstall, "status": hook_status}[a.action](path))
    elif a.cmd == "repo":
        repo_cmd(a)
    elif a.cmd == "autostart":
        print(autostart(a.action))
    elif a.cmd == "mcp":
        if a.action == "run":
            from .mcp_server import main as run_mcp
            run_mcp()
        else:
            print(mcp_register(a.action))


if __name__ == "__main__":
    main(sys.argv[1:])
