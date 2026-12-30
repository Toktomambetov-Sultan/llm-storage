"""Claude through the user's own subscription, by running the Claude Code CLI headless.

`claude -p` uses the claude.ai login stored by Claude Code, so no API key is needed and replies
count against the subscription's usage limits instead of being billed per token.

Each call is one isolated CLI run: no tools, no settings, hooks, plugins or MCP servers (so the
user's global CLAUDE.md and hooks never leak into the app), no saved session, and an empty
working folder. The CLI answers one prompt, so earlier turns are passed as a transcript.
"""
from __future__ import annotations

import asyncio
import json
import os
import shutil
import sys
import threading
import time
from pathlib import Path
from typing import AsyncIterator

from pydantic import BaseModel, ValidationError

from . import config
from .search import NAME as SEARCH_TOOL
from .llm import (CUE_PARTS, EXTRACT_PROMPT, LINK_PROMPT, Extraction, LinkDecision, LLMError, NoteDraft, StreamEvent,
                  Usage, _fmt_note)

ANSWER_TIMEOUT = 15 * 60
STRUCTURED_TIMEOUT = 5 * 60


def find_claude() -> str | None:
    """The Claude Code executable. On Windows the npm shim is a .cmd file, which can't take
    multi-line arguments safely, so prefer the native claude.exe it wraps."""
    env = os.environ.get("BRAIN_CLAUDE_BIN")
    if env:
        return env if Path(env).exists() else None
    found = shutil.which("claude")
    if not found:
        return None
    if sys.platform == "win32" and not found.lower().endswith(".exe"):
        exe = Path(found).parent / "node_modules" / "@anthropic-ai" / "claude-code" / "bin" / "claude.exe"
        if exe.exists():
            return str(exe)
        return None
    return found


class SubscriptionInfo:
    """Cached `claude auth status` (checked at most once a minute). Only non-personal fields are kept."""

    def __init__(self):
        self.exe: str | None = None
        self.logged_in = False
        self.plan = ""
        self.checked = 0.0
        self.error = ""
        self.lock = threading.Lock()

    def refresh(self, force: bool = False) -> "SubscriptionInfo":
        """The check takes about a second. Meanwhile others go on with what was known: taking the user for signed
        out would let the demo engine answer them. Only before the first check do they wait."""
        if not force and time.time() - self.checked < 60:
            return self
        if not self.lock.acquire(blocking=force or not self.checked):
            return self
        try:
            if force or time.time() - self.checked >= 60:       # else another caller did it while this one waited
                self._check()
                self.checked = time.time()
        finally:
            self.lock.release()
        return self

    def _check(self) -> None:
        exe = find_claude()
        if not exe:
            self.exe, self.logged_in, self.plan = None, False, ""
            self.error = "Claude Code isn't installed (the `claude` command wasn't found)."
            return
        import subprocess
        try:
            r = subprocess.run([exe, "auth", "status"], capture_output=True, text=True, timeout=20,
                               encoding="utf-8", errors="replace")
            d = json.loads(r.stdout or "{}")
            self.logged_in = bool(d.get("loggedIn")) and d.get("authMethod") == "claude.ai"
            self.plan = d.get("subscriptionType") or ""
            self.error = "" if self.logged_in else "Claude Code isn't signed in with a Claude subscription. Run `claude` and sign in."
        except (OSError, ValueError, subprocess.SubprocessError) as e:
            self.error = f"Couldn't check Claude Code's login: {e}"      # says nothing about the login: what was known stays
        self.exe = exe

    @property
    def available(self) -> bool:
        return bool(self.exe and self.logged_in)

    def to_dict(self) -> dict:
        return {"installed": bool(self.exe), "logged_in": self.logged_in, "plan": self.plan, "error": self.error}


def transcript(messages: list[dict]) -> str:
    """API-style messages -> one prompt: earlier turns as a transcript, then the new message."""
    *earlier, last = messages
    text = last["content"] if isinstance(last["content"], str) else str(last["content"])
    if not earlier:
        return text
    lines = ["Earlier in this conversation:", "<conversation>"]
    for m in earlier:
        lines.append(f"<{m['role']}>\n{m['content']}\n</{m['role']}>")
    lines += ["</conversation>", "", "The user's new message:", text]
    return "\n".join(lines)


class ClaudeCodeLLM:
    mode = "subscription"

    def __init__(self, exe: str):
        self.exe = exe
        self.cmd = [exe]                                       # tests swap in a fake CLI
        self.cwd = config.DATA_DIR / "claude-code-cwd"        # empty folder: no CLAUDE.md to discover

    def _args(self, model: str, system: str, effort: str | None) -> list[str]:
        a = [*self.cmd, "-p", "--model", model, "--tools", "", "--no-session-persistence",
             "--setting-sources", "", "--strict-mcp-config", "--system-prompt", system]
        if effort:
            a += ["--effort", effort]
        return a

    def _spawn(self, args: list[str]):
        # plain Popen + worker threads: works on any event loop (uvicorn may use one without subprocess support)
        import subprocess
        self.cwd.mkdir(parents=True, exist_ok=True)
        env = {k: v for k, v in os.environ.items() if k not in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")}
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            return subprocess.Popen(args, cwd=str(self.cwd), env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                    stderr=subprocess.PIPE, creationflags=flags)
        except OSError as e:
            raise LLMError(f"Couldn't start Claude Code: {e}", "unknown") from e

    @staticmethod
    def _kill(proc) -> None:
        if proc.poll() is None:
            try:
                proc.kill()
            except OSError:
                pass
        try:
            proc.wait(timeout=10)
        except Exception:  # noqa: BLE001
            pass

    @staticmethod
    def _result_error(res: dict) -> LLMError:
        msg = str(res.get("result") or res.get("error") or res.get("subtype") or "Claude Code failed")
        status = res.get("api_error_status")
        low = msg.lower()
        if status == 429 or "limit" in low and ("usage" in low or "rate" in low):
            return LLMError("Your Claude subscription's usage limit is reached. Wait for it to reset and try again.", "rate_limit")
        if status in (401, 403) or "login" in low or "authenticat" in low:
            return LLMError("Claude Code isn't signed in. Run `claude` in a terminal and sign in.", "auth")
        if status == 404 or "model" in low and "not" in low:
            return LLMError("That model isn't available on your subscription.", "not_found")
        return LLMError(f"Claude Code: {msg[:300]}", "server")

    @staticmethod
    def _usage(u: dict | None) -> Usage:
        u = u or {}
        return Usage(int(u.get("input_tokens") or 0), int(u.get("output_tokens") or 0),
                     int(u.get("cache_read_input_tokens") or 0), int(u.get("cache_creation_input_tokens") or 0))

    async def stream_answer(self, system: str, messages: list[dict], model: str, effort: str, search=None) -> AsyncIterator[StreamEvent]:
        """search: a search.Search the model may use while it answers."""
        args = self._args(model, system, effort) + ["--output-format", "stream-json", "--verbose", "--include-partial-messages"]
        if search and search.url:
            args += ["--mcp-config", json.dumps({"mcpServers": {"brain": {"type": "http", "url": search.url}}}), "--allowedTools", f"mcp__brain__{SEARCH_TOOL}"]
        said, cut = False, False                               # text so far; a tool ran since
        proc = self._spawn(args)
        result: dict | None = None
        used_model = model
        try:
            def feed():
                try:
                    proc.stdin.write(transcript(messages).encode("utf-8"))
                    proc.stdin.close()
                except OSError:
                    pass
            await asyncio.to_thread(feed)
            t_end = time.monotonic() + ANSWER_TIMEOUT
            while True:
                left = t_end - time.monotonic()
                if left <= 0:
                    raise LLMError("Claude Code took too long to answer.", "server")
                line = await asyncio.wait_for(asyncio.to_thread(proc.stdout.readline), timeout=left)
                if not line:
                    break
                try:
                    ev = json.loads(line)
                except ValueError:
                    continue
                t = ev.get("type")
                if t == "stream_event":
                    e = ev.get("event") or {}
                    if e.get("type") == "content_block_start" and (e.get("content_block") or {}).get("type") == "tool_use":
                        cut = said
                    if e.get("type") == "content_block_delta":
                        d = e.get("delta") or {}
                        if d.get("type") == "thinking_delta" and d.get("thinking"):
                            yield StreamEvent("thinking", d["thinking"])
                        elif d.get("type") == "text_delta" and d.get("text"):
                            yield StreamEvent("text", ("\n\n" if cut else "") + d["text"])
                            said, cut = True, False
                elif t == "assistant":
                    used_model = (ev.get("message") or {}).get("model") or used_model
                elif t == "result":
                    result = ev
            if result is None:
                err = (await asyncio.to_thread(proc.stderr.read)).decode("utf-8", "replace").strip()
                raise LLMError(f"Claude Code stopped without an answer{': ' + err[:300] if err else ''}.", "server")
            if result.get("is_error"):
                raise self._result_error(result)
        finally:
            await asyncio.to_thread(self._kill, proc)      # also what a Stop does: the CLI run ends at once
        stop = result.get("stop_reason") or "end_turn"
        if stop == "refusal":
            yield StreamEvent("text", "\n\n_I can't help with that request._")
        yield StreamEvent("done", usage=self._usage(result.get("usage")), stop_reason=stop, model=used_model)

    async def _structured(self, prompt: str, schema: type[BaseModel], model: str) -> tuple[BaseModel | None, Usage]:
        args = self._args(model, "Follow the instructions and answer only through the required JSON output.", "low")
        args += ["--output-format", "json", "--json-schema", json.dumps(schema.model_json_schema())]
        proc = self._spawn(args)
        try:
            out, err = await asyncio.to_thread(proc.communicate, prompt.encode("utf-8"), STRUCTURED_TIMEOUT)
        except Exception as e:  # noqa: BLE001 - subprocess.TimeoutExpired, or a broken pipe
            raise LLMError("Claude Code took too long writing to memory." if "Timeout" in type(e).__name__
                           else f"Claude Code failed: {e}", "server") from None
        finally:
            await asyncio.to_thread(self._kill, proc)
        try:
            res = json.loads(out.decode("utf-8", "replace"))
        except ValueError:
            raise LLMError(f"Claude Code gave no result: {err.decode('utf-8', 'replace')[:300]}", "server") from None
        if res.get("is_error"):
            raise self._result_error(res)
        usage = self._usage(res.get("usage"))
        data = res.get("structured_output")
        if data is None:
            return None, usage
        try:
            return schema.model_validate(data), usage
        except ValidationError:
            return None, usage

    async def extract_notes(self, user: str, assistant: str, known: list, model: str) -> tuple[list[NoteDraft], Usage]:
        from datetime import datetime
        prompt = EXTRACT_PROMPT.format(
            **CUE_PARTS, today=datetime.now().strftime("%A %d %B %Y"),
            known="\n\n".join(_fmt_note(n) for n in known) or "(none)",
            user=user, assistant=assistant[:6000])
        out, u = await self._structured(prompt, Extraction, model)
        return (out.notes if out else []), u

    async def decide_links(self, new: NoteDraft, cands: list, model: str) -> tuple[LinkDecision | None, Usage]:
        new_txt = (f"title: {new.title}\nkind: {new.kind}\ncontent: {new.content}\ncontext: {new.context}\n"
                   f"keywords: {', '.join(new.keywords)}\ntags: {', '.join(new.tags)}")
        prompt = LINK_PROMPT.format(new=new_txt, cands="\n\n".join(_fmt_note(c) for c, _ in cands))
        return await self._structured(prompt, LinkDecision, model)
