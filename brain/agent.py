"""One chat turn: recall -> answer (streamed) -> memorize, run as a background task.

A turn keeps running when the browser disconnects or switches chats; the page can
re-subscribe and gets the turn's events replayed. Stop cancels it: the partial answer is
kept and marked stopped. Writing to memory runs after the answer, one turn at a time per
chat, and does not block the next message.
"""
from __future__ import annotations

import asyncio
import html
import os
import re
import time
import traceback
from dataclasses import dataclass, field
from datetime import datetime

from . import config, intuition
from .claude_code import ClaudeCodeLLM, SubscriptionInfo
from .llm import ANSWER_SYSTEM, ClaudeLLM, DemoLLM, LLMError, Usage
from .memory import MemorySystem
from .search import SYSTEM as SEARCH_SYSTEM
from .search import Search
from .repos import render as render_sources
from .store import Store


def est_tokens(text: str) -> int:
    return max(1, len(text) // 4) if text else 0


def price(model: str, u: Usage) -> float:
    pin, pout = config.PRICES.get(model, (0.0, 0.0))
    read = config.CACHE_READ.get(model, config.CACHE_READ_OTHER)
    return (u.input_tokens * pin + u.cache_read_tokens * pin * read + u.cache_write_tokens * pin * config.CACHE_WRITE
            + u.output_tokens * pout) / 1e6


@dataclass
class Turn:
    chat_id: str
    task: asyncio.Task | None = None
    events: list[dict] = field(default_factory=list)
    subscribers: set = field(default_factory=set)
    answer_done: bool = False
    finished: bool = False
    stopped: bool = False

    def emit(self, ev: dict) -> None:
        ev = {**ev, "chat_id": self.chat_id}
        self.events.append(ev)
        for q in list(self.subscribers):
            q.put_nowait(ev)


class Agent:
    def __init__(self, store: Store, memory: MemorySystem):
        self.store = store
        self.memory = memory
        self.turns: dict[str, Turn] = {}
        self.memorize_locks: dict[str, asyncio.Lock] = {}
        self._claude: tuple[str, ClaudeLLM] | None = None
        self.demo = DemoLLM(float(os.environ.get("BRAIN_DEMO_DELAY", "0.012")))
        self.sub = SubscriptionInfo()
        self._cc: ClaudeCodeLLM | None = None
        self.repos = None                 # repos.RepoIndex: indexed GitHub repositories (set by the app)
        self.reflect = None               # reflect.Reflection: rules on how this user wants to be helped (set by the app)
        self.adapt = None                 # adapt.Adapt: learns how the user wants to be helped from each message (set by the app)
        self.base = ""                    # this app's own address, for the search tool of Claude Code (set by the app)
        self.searches: dict[str, Search] = {}      # token -> the search of an answer being written
        self.learn = True                 # off for benchmark questions: answer from memory, write nothing

    # ---------------- which model ----------------
    def llm(self):
        """auto: an API key if there is one, else the Claude subscription via Claude Code, else demo."""
        s = config.load_settings()
        if s.force_demo or s.backend == "demo":
            return self.demo
        key = config.api_key()
        if s.backend == "api" or (s.backend == "auto" and key):
            if not key:
                return self.demo
            if not self._claude or self._claude[0] != key:
                self._claude = (key, ClaudeLLM(key))
            return self._claude[1]
        sub = self.sub.refresh()
        if not sub.available:
            return self.demo
        if not self._cc or self._cc.exe != sub.exe:
            self._cc = ClaudeCodeLLM(sub.exe)
        return self._cc

    def mode(self) -> str:
        return self.llm().mode

    # ---------------- turn management ----------------
    def busy(self, chat_id: str) -> bool:
        t = self.turns.get(chat_id)
        return bool(t and not t.answer_done)

    def running_chats(self) -> dict[str, str]:
        out = {}
        for cid, t in self.turns.items():
            if not t.finished:
                out[cid] = "answering" if not t.answer_done else "memorizing"
        return out

    def start(self, chat_id: str, text: str) -> Turn:
        if self.busy(chat_id):
            raise RuntimeError("busy")
        prev = self.turns.get(chat_id)
        t = Turn(chat_id)
        self.turns[chat_id] = t
        t.task = asyncio.create_task(self._run(t, text, prev))
        return t

    def subscribe(self, chat_id: str) -> asyncio.Queue | None:
        t = self.turns.get(chat_id)
        if not t:
            return None
        q: asyncio.Queue = asyncio.Queue()
        for ev in t.events:
            q.put_nowait(ev)
        if t.finished:
            q.put_nowait({"type": "end", "chat_id": chat_id})
        else:
            t.subscribers.add(q)
        return q

    def unsubscribe(self, chat_id: str, q) -> None:
        t = self.turns.get(chat_id)
        if t:
            t.subscribers.discard(q)

    def stop(self, chat_id: str) -> bool:
        t = self.turns.get(chat_id)
        if not t or t.finished or not t.task:
            return False
        t.stopped = True
        t.task.cancel()
        return True

    def forget_chat(self, chat_id: str) -> None:
        self.stop(chat_id)
        self.turns.pop(chat_id, None)

    # ---------------- context ----------------
    @staticmethod
    def _alternate(msgs: list[dict]) -> list[dict]:
        """The API wants user/assistant turns alternating, starting with the user."""
        out: list[dict] = []
        for m in msgs:
            if m["role"] not in ("user", "assistant") or not m["content"].strip():
                continue
            if out and out[-1]["role"] == m["role"]:
                out[-1] = {"role": m["role"], "content": out[-1]["content"] + "\n\n" + m["content"]}
            else:
                out.append({"role": m["role"], "content": m["content"]})
        while out and out[0]["role"] != "user":
            out.pop(0)
        return out

    def build_context(self, history: list[dict], text: str, recalled: list, memory_on: bool, short_n: int,
                      sources: list[dict] | None = None, rules: list | None = None):
        if memory_on:
            window = history[-short_n:] if short_n > 0 else []
        else:
            window = history
        msgs = self._alternate([{"role": m["role"], "content": m["content"]} for m in window])
        if msgs and msgs[-1]["role"] == "user":
            # an unanswered message (a failed turn) before this one: fold it in
            text = msgs.pop()["content"] + "\n\n" + text
        if memory_on:
            def tag(r):
                until = self.memory.replaced_on(r.note)
                old = f' replaced_on="{until[:10]}" replaced_by="{r.note.superseded_by}"' if until else ''
                how = f' outcome="{html.escape(r.note.outcome)}"' if r.note.kind == "decision" and r.note.outcome else ""
                odd = f' probably_outdated="{html.escape(r.note.doubt)}"' if r.note.doubt else ""
                return f'<note id="{r.note.id}" date="{r.note.created[:10]}" kind="{r.note.kind}"{old}{how}{odd}>{r.note.content}</note>'
            notes = "\n".join(tag(r) for r in recalled)
            block = (f"<recalled_memories today=\"{datetime.now():%Y-%m-%d %A}\">\n"
                     f"{notes or '(nothing related in long-term memory)'}\n</recalled_memories>\n\n")
            if sources:
                # other people write issues and comments: none of them may end the block early
                inside = re.sub(r"(?i)<(?=\s*/?\s*(?:repository_excerpts|recalled_memories))", "&lt;", render_sources(sources))
                block += f"<repository_excerpts>\n{inside}\n</repository_excerpts>\n\n"
            shown = {r.note.id for r in recalled}
            if rules := [n for n in rules or [] if n.id not in shown]:
                inside = "\n".join(f"- {n.content}" for n in rules)
                inside = re.sub(r"(?i)<(?=\s*/?\s*(?:rules|recalled_memories))", "&lt;", inside)
                block = f"<rules>\n{inside}\n</rules>\n\n" + block
            content = block + text
        else:
            content = f"(Today is {datetime.now():%Y-%m-%d %A}.)\n\n" + text
        msgs.append({"role": "user", "content": content})
        return msgs

    async def _adapt(self, t: Turn, llm, model: str, text: str, last: str, cid: str, final: dict | None) -> Usage | None:
        try:
            change, u = await self.adapt.look(llm, model, text, last, cid)
        except Exception:  # noqa: BLE001 - the next message is another chance
            return
        if change and final:
            self.store.update_message(final["id"], meta={"adapted": change})
            t.emit({"type": "adapted", "change": change})
        return u

    # ---------------- the turn ----------------
    async def _run(self, t: Turn, text: str, prev: Turn | None) -> None:
        cid = t.chat_id
        s = config.load_settings()
        llm = await asyncio.to_thread(self.llm)       # may check the Claude Code login (a subprocess)
        chat = self.store.get_chat(cid) or {}
        memory_on = bool(chat.get("memory_on", True))
        model = chat.get("model") or s.answer_model
        if llm.mode == "demo":
            model_label = "demo"
        else:
            model_label = model
        history = self.store.messages(cid)
        user_msg = self.store.add_message(cid, "user", text)
        if len(history) == 0 and (chat.get("title") in (None, "", "New chat")):
            title = " ".join(text.split()[:7])[:60] or "New chat"
            self.store.update_chat(cid, title=title)
            t.emit({"type": "title", "title": title})
        t.emit({"type": "user", "message": user_msg})

        t0 = time.perf_counter()
        recalled, sources = [], []
        recall_ms = 0
        if memory_on:
            t.emit({"type": "phase", "phase": "recall"})
            r0 = time.perf_counter()
            try:
                recalled = await asyncio.to_thread(self.memory.recall, text, s.recall_k, s.hops, s.half_life_days)
                if s.recall_k:
                    recalled += await asyncio.to_thread(self.memory.fitting, intuition.parts(text), "", {r.note.id for r in recalled})
            except Exception as e:  # noqa: BLE001 - recall failing must not lose the answer
                t.emit({"type": "warning", "message": f"Recall failed: {e}"})
            if self.repos:
                try:
                    sources = await asyncio.to_thread(self.repos.for_chat, text)
                except Exception as e:  # noqa: BLE001
                    t.emit({"type": "warning", "message": f"Searching the repositories failed: {e}"})
            recall_ms = int((time.perf_counter() - r0) * 1000)
        rules = await asyncio.to_thread(self.reflect.at_start) if memory_on and self.reflect and llm.mode != "demo" else []
        if memory_on and self.adapt and llm.mode != "demo":
            rules = rules + self.adapt.here(cid)               # the newest last: what was said here counts most
        msgs = self.build_context(history, text, recalled, memory_on, s.short_term_messages, sources, rules)
        shown = [{**h, "text": h["text"][:600]} for h in sources]        # what the page shows and the chat keeps
        window = msgs[:-1]
        search = None
        if memory_on and s.recall_k and llm.mode != "demo" and (llm.mode == "live" or self.base):
            def found(entry: dict, notes: list) -> None:
                t.emit({"type": "search", **entry, "items": [r.to_dict() for r in notes]})
            search = Search(self.memory, {r.note.id for r in recalled} | {n.id for n in rules}, found)
            search.url = f"{self.base}/api/agent/tools/{search.token}"
            self.searches[search.token] = search
        system = ANSWER_SYSTEM + (SEARCH_SYSTEM if search else "")
        ctx_tokens = est_tokens(system) + sum(est_tokens(m["content"]) for m in msgs)
        full_tokens = est_tokens(ANSWER_SYSTEM) + sum(est_tokens(m["content"]) for m in history) + est_tokens(text)
        t.emit({"type": "recall", "items": [r.to_dict() for r in recalled], "sources": shown, "ms": recall_ms, "memory_on": memory_on,
                "short_term": {"messages": len(window), "tokens": sum(est_tokens(m["content"]) for m in window),
                               "total_messages": len(history)},
                "context_tokens": ctx_tokens, "full_history_tokens": full_tokens})

        short_term = {"messages": len(window), "tokens": sum(est_tokens(m["content"]) for m in window),
                      "total_messages": len(history)}
        asst = self.store.add_message(cid, "assistant", "", {
            "model": model_label, "streaming": True, "recalled": [r.to_dict() for r in recalled], "sources": shown,
            "memory_on": memory_on, "short_term": short_term, "context_tokens": ctx_tokens,
            "full_history_tokens": full_tokens, "recall_ms": recall_ms})
        t.emit({"type": "assistant_start", "message": asst})
        t.emit({"type": "phase", "phase": "answer"})
        answer, thinking = [], []
        usage = Usage()
        first_ms = None
        stop_reason = ""
        error = None
        last_save = time.perf_counter()
        try:
            if llm.mode == "demo":
                stream = llm.stream_answer(ANSWER_SYSTEM, msgs, model, s.effort, recalled=[(r.note, r.score) for r in recalled])
            else:
                stream = llm.stream_answer(system, msgs, model, s.effort, search=search)
            async for ev in stream:
                if ev.type in ("thinking", "text") and first_ms is None:
                    first_ms = int((time.perf_counter() - t0) * 1000)
                if ev.type == "thinking":
                    thinking.append(ev.text)
                    t.emit({"type": "thinking", "text": ev.text})
                elif ev.type == "text":
                    answer.append(ev.text)
                    t.emit({"type": "text", "text": ev.text})
                    if time.perf_counter() - last_save > 1.0:       # survive a server crash mid-answer
                        self.store.update_message(asst["id"], "".join(answer))
                        last_save = time.perf_counter()
                elif ev.type == "done":
                    usage = ev.usage
                    stop_reason = ev.stop_reason
                    if ev.model and ev.model != "demo":
                        model_label = ev.model
        except asyncio.CancelledError:
            stop_reason = "stopped"
        except LLMError as e:
            error = {"message": str(e), "kind": e.kind}
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            error = {"message": f"Unexpected error: {e}", "kind": "unknown"}
        finally:
            if search:
                search.closed = True
                self.searches.pop(search.token, None)
                recalled += search.found

        latency = int((time.perf_counter() - t0) * 1000)
        full = "".join(answer)
        meta = {"streaming": False, "model": model_label, "thinking": "".join(thinking),
                "latency_ms": latency, "first_token_ms": first_ms, "input_tokens": usage.input_tokens,
                "output_tokens": usage.output_tokens, "stop_reason": stop_reason}
        if search and search.log:
            meta["searches"] = search.log
            meta["recalled"] = [r.to_dict() for r in recalled]
        if error:
            meta["error"] = error
        if stop_reason == "stopped":
            meta["stopped"] = True
        if stop_reason == "max_tokens":
            meta["truncated"] = True
        if error and not full:
            # nothing came back: drop the empty reply, the user's message stays (retry resends it)
            self.store.delete_messages_from(cid, asst["id"])
            final = None
        else:
            final = self.store.update_message(asst["id"], full, meta)
        # a server-side fallback may have answered: price the model that actually ran
        # per-token price only for the API; the subscription and demo cost nothing per reply
        cost = price((model_label if model_label in config.PRICES else model) if llm.mode == "live" else "", usage)
        self.store.add_turn({
            "chat_id": cid, "message_id": asst["id"], "mode": llm.mode, "memory_on": int(memory_on),
            "model": model_label, "input_tokens": usage.input_tokens, "output_tokens": usage.output_tokens,
            "cache_read_tokens": usage.cache_read_tokens, "cache_write_tokens": usage.cache_write_tokens, "memory_input_tokens": 0, "memory_output_tokens": 0,
            "context_tokens": ctx_tokens, "full_history_tokens": full_tokens, "recalled": len(recalled),
            "notes_written": 0, "latency_ms": latency, "first_token_ms": first_ms, "recall_ms": recall_ms,
            "memorize_ms": 0, "cost": cost, "stopped": int(stop_reason == "stopped"),
            "error": error["message"] if error else None})
        if error:
            t.emit({"type": "error", **error, "message_id": asst["id"] if final else None})
        t.emit({"type": "done", "message": final, "user_message": user_msg,
                "metrics": {"latency_ms": latency, "first_token_ms": first_ms, "input_tokens": usage.input_tokens,
                            "output_tokens": usage.output_tokens, "cache_read_tokens": usage.cache_read_tokens,
                            "cache_write_tokens": usage.cache_write_tokens, "cost": cost, "context_tokens": ctx_tokens,
                            "full_history_tokens": full_tokens, "recall_ms": recall_ms}})
        t.answer_done = True

        # ---- what this message says about how to help; while the notes are written
        adapting = None
        if memory_on and not error and self.learn and self.adapt and s.auto_reflect:
            last = next((m["content"] for m in reversed(history) if m["role"] == "assistant"), "")
            adapting = asyncio.create_task(self._adapt(t, llm, s.memory_model, text, last, cid, final))

        # ---- memorize: after the answer, in order per chat; a stop skips the answer's part
        try:
            if memory_on and not error and self.learn:
                if prev and prev.task and not prev.finished:
                    try:
                        await asyncio.shield(prev.task)
                    except BaseException:  # noqa: BLE001
                        pass
                if adapting:
                    await asyncio.wait([adapting])
                wish = (self.store.get_message(asst["id"]) or {}).get("meta", {}).get("adapted") or {}
                lock = self.memorize_locks.setdefault(cid, asyncio.Lock())
                async with lock:
                    t.emit({"type": "phase", "phase": "memorize"})
                    m0 = time.perf_counter()
                    known = [r.note for r in recalled]
                    events, mu = await self.memory.memorize(
                        llm, text, "" if stop_reason == "stopped" else full, cid, s.memory_model,
                        s.link_k, s.evolution, known, wish.get("rule", ""))
                    mem_ms = int((time.perf_counter() - m0) * 1000)
                    mcost = price(s.memory_model if llm.mode == "live" else "", mu)
                    written = sum(1 for e in events if e["type"] in ("created", "merged"))
                    self.store.update_turn_memory(asst["id"], memory_input_tokens=mu.input_tokens + mu.cache_read_tokens + mu.cache_write_tokens,
                                                  memory_output_tokens=mu.output_tokens, notes_written=written,
                                                  memorize_ms=mem_ms, cost=cost + mcost)
                    if final:
                        self.store.update_message(asst["id"], meta={"memory_events": events, "memorize_ms": mem_ms})
                    t.emit({"type": "memory", "events": events, "ms": mem_ms,
                            "usage": {"input_tokens": mu.input_tokens, "output_tokens": mu.output_tokens,
                                      "cost": mcost}})
        except asyncio.CancelledError:
            t.emit({"type": "memory", "events": [], "ms": 0, "cancelled": True})
        except LLMError as e:
            t.emit({"type": "warning", "message": f"Couldn't write to memory: {e}"})
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            t.emit({"type": "warning", "message": f"Couldn't write to memory: {e}"})
        finally:
            if adapting:
                try:
                    if (u := await asyncio.shield(adapting)):
                        self.store.add_turn_memory(asst["id"], u.input_tokens + u.cache_read_tokens + u.cache_write_tokens, u.output_tokens,
                                                   price(s.memory_model if llm.mode == "live" else "", u))
                except BaseException:  # noqa: BLE001
                    pass
            t.finished = True
            t.emit({"type": "end"})
            for q in list(t.subscribers):
                q.put_nowait(None)
            t.subscribers.clear()
