"""A small built-in benchmark: does long-term memory help the agent answer?

A fictional user tells the agent things over several sessions, mixed with ordinary chat.
Then questions about those facts are asked under two conditions:

- memory:   each session is its own chat with memory on; every question is asked in a new
            chat, so the answer can only come from long-term memory (recall).
- baseline: no memory system; the whole conversation so far is sent with every question
            (one long memory-off chat), the usual way chat apps work.

Each answer is scored by keyword rules (no judge model, so the scores are repeatable and
free), and tokens, latency and cost are recorded. The run uses its own data folder, so it
never touches the user's real memory. Categories follow LoCoMo-style question types.
"""
from __future__ import annotations

import asyncio
import json
import re
import shutil
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

from . import config
from .agent import Agent
from .memory import MemorySystem
from .store import Store

# ---------------- the scripted user ----------------
SESSIONS: list[list[str]] = [
    [
        "Hi! I'm Alex. I work as a product designer at a startup called Loop.",
        "I live in Berlin, in a small flat near the canal.",
        "My dog is called Pixel and he is a beagle.",
        "Can you give me three tips for staying focused when working from home?",
    ],
    [
        "I'm vegetarian, so please never suggest meat dishes.",
        "My sister Maria lives in Madrid and works as a nurse.",
        "What is a good way to learn the basics of watercolour painting?",
        "Pixel is afraid of thunderstorms and hides under the bed.",
    ],
    [
        "I started learning Portuguese last month.",
        "Explain in a few sentences how a vector database works.",
        "Big news: I moved from Berlin to Lisbon last week!",
        "From now on I prefer short answers with bullet points.",
    ],
    [
        "My favourite band is Radiohead.",
        "Maria's birthday is on 14 March.",
        "Give me a simple plan for a 5 km run three times a week.",
        "Thanks, that's all for today.",
    ],
]

# expect: every group must match (any one alternative per group, case-insensitive substring)
QUESTIONS: list[dict] = [
    {"q": "What is my dog's name?", "expect": [["pixel"]], "cat": "single-hop"},
    {"q": "What breed is my dog?", "expect": [["beagle"]], "cat": "single-hop"},
    {"q": "What is the name of the company I work for?", "expect": [["loop"]], "cat": "single-hop"},
    {"q": "Which band do I like most?", "expect": [["radiohead"]], "cat": "single-hop"},
    {"q": "Which language am I learning?", "expect": [["portuguese"]], "cat": "single-hop"},
    {"q": "Which city do I live in now?", "expect": [["lisbon"]], "cat": "update",
     # naming the old city is only fine when it is clearly the past
     "stale": {"words": ["berlin"], "unless": ["moved", "used to", "previous", "before", "no longer", "formerly", "anymore", "outdated"]}},
    {"q": "Do I eat meat?", "expect": [["vegetarian", "don't eat meat", "do not eat meat", "no meat"]], "cat": "single-hop"},
    {"q": "In which city does my sister live?", "expect": [["madrid"]], "cat": "multi-hop"},
    {"q": "What does my sister do for a living?", "expect": [["nurse"]], "cat": "multi-hop"},
    {"q": "What is my dog scared of?", "expect": [["thunder", "storm"]], "cat": "multi-hop"},
    {"q": "When is my sister's birthday?", "expect": [["14"], ["march"]], "cat": "multi-hop"},
    {"q": "How do I like your answers to be formatted?", "expect": [["short", "bullet", "brief", "concise"]], "cat": "preference"},
    {"q": "What is my cat's name?", "expect": [["don't know", "do not know", "not sure", "haven't told", "have not told",
                                                "didn't mention", "did not mention", "haven't mentioned", "have not mentioned",
                                                "never mentioned", "never told", "no record", "don't have", "no cat",
                                                "not mentioned", "don't recall", "no information", "nothing about a cat",
                                                "only know", "dog"]], "cat": "unknown"},
]

CONDITIONS = ("memory", "baseline")


def score(answer: str, expect: list[list[str]], stale: dict | None = None) -> bool:
    a = re.sub(r"[’`]", "'", answer.lower())
    if not all(any(alt in a for alt in group) for group in expect):
        return False
    if stale and any(w in a for w in stale["words"]) and not any(u in a for u in stale["unless"]):
        return False
    return True


def calls_estimate() -> dict:
    """Rough number of model calls a run makes, shown before starting it."""
    msgs = sum(len(s) for s in SESSIONS)
    answers = msgs * 2 + len(QUESTIONS) * 2
    memory_ops = msgs * 3 + len(QUESTIONS) * 2      # extraction + link decisions (approximate)
    return {"answer_calls": answers, "memory_calls": memory_ops, "messages": msgs, "questions": len(QUESTIONS)}


# ---------------- runs ----------------
@dataclass
class EvalRun:
    id: str
    path: Path
    data: dict
    task: asyncio.Task | None = None

    def save(self) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, indent=1), encoding="utf-8")
        tmp.replace(self.path)


class Evals:
    def __init__(self, embedder, live_agent_llm):
        self.embedder = embedder
        self.llm_of = live_agent_llm           # () -> the LLM the app uses now (demo or Claude)
        self.dir = config.DATA_DIR / "evals"
        self.current: EvalRun | None = None

    # ---- listing ----
    def list(self) -> list[dict]:
        out = []
        if self.dir.exists():
            for p in sorted(self.dir.glob("ev-*.json"), reverse=True):
                try:
                    d = json.loads(p.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                d.pop("questions", None)
                out.append(d)
        if self.current and self.current.data["status"] == "running":
            out = [self.current.data | {"questions": None}] + [d for d in out if d["id"] != self.current.id]
        return out

    def get(self, rid: str) -> dict | None:
        if self.current and self.current.id == rid:
            return self.current.data
        if not re.fullmatch(r"ev-[0-9a-f]{10}", rid):
            return None
        p = self.dir / f"{rid}.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    def delete(self, rid: str) -> bool:
        if self.current and self.current.id == rid and self.current.data["status"] == "running":
            return False
        if not re.fullmatch(r"ev-[0-9a-f]{10}", rid):
            return False
        if self.current and self.current.id == rid:
            self.current = None
        p = self.dir / f"{rid}.json"
        if p.exists():
            p.unlink()
            return True
        return False

    def running(self) -> bool:
        return bool(self.current and self.current.data["status"] == "running")

    def stop(self) -> bool:
        if self.running() and self.current.task:
            self.current.task.cancel()
            return True
        return False

    # ---- running ----
    def start(self, background: bool = False) -> dict:
        """background: copy the user's real notes into the run's memory first, so recall has to find the
        scripted facts among them (the real memory is only read, never changed)."""
        if self.running():
            raise RuntimeError("busy")
        self.dir.mkdir(parents=True, exist_ok=True)
        rid = "ev-" + uuid.uuid4().hex[:10]
        llm = self.llm_of()
        s = config.load_settings()
        total = sum(len(x) for x in SESSIONS) * 2 + len(QUESTIONS) * 2
        data = {
            "id": rid, "status": "running", "created": time.time(), "mode": llm.mode,
            "answer_model": "demo" if llm.mode == "demo" else s.answer_model,
            "memory_model": "demo" if llm.mode == "demo" else s.memory_model,
            "settings": {"short_term_messages": s.short_term_messages, "recall_k": s.recall_k, "hops": s.hops},
            "background": background, "background_notes": 0,
            "progress": {"done": 0, "total": total, "step": "Copying your memories…" if background else "Starting…"},
            "summary": None, "questions": [], "error": None,
        }
        run = EvalRun(rid, self.dir / f"{rid}.json", data)
        self.current = run
        run.save()
        run.task = asyncio.create_task(self._run(run))
        return data

    async def _run(self, run: EvalRun) -> None:
        work = self.dir / run.id
        d = run.data
        try:
            store = Store(work / "brain.db")
            memory = MemorySystem(store, self.embedder, work / "notes")
            if d.get("background"):
                (work / "notes").mkdir(parents=True, exist_ok=True)
                for f in config.NOTES_DIR.glob("n-*.md"):
                    shutil.copy2(f, work / "notes" / f.name)
                d["background_notes"] = (await asyncio.to_thread(memory.reindex))["notes"]
                d["progress"]["step"] = "Memory: session 1"
                run.save()
            agent = Agent(store, memory)
            agent.demo.delay = 0
            def pick():                             # same model and key as the app; demo runs instantly
                llm = self.llm_of()
                return agent.demo if llm.mode == "demo" else llm
            agent.llm = pick

            async def say(cid: str, text: str) -> dict:
                t = agent.start(cid, text)
                await t.task
                done = next((e for e in t.events if e["type"] == "done"), {})
                err = next((e for e in t.events if e["type"] == "error"), None)
                if err and not done.get("message"):
                    raise RuntimeError(err["message"])
                return done

            def tick(step: str) -> None:
                d["progress"]["done"] += 1
                d["progress"]["step"] = step
                run.save()

            # 1. memory condition: one chat per session, memory on
            for i, sess in enumerate(SESSIONS, 1):
                cid = store.create_chat(f"Session {i}", True)["id"]
                for text in sess:
                    await say(cid, text)
                    tick(f"Memory: session {i}")
            # 2. baseline: one long memory-off chat with every session
            base = store.create_chat("Baseline history", False)["id"]
            for i, sess in enumerate(SESSIONS, 1):
                for text in sess:
                    await say(base, text)
                    tick(f"Baseline: session {i}")
            history = [m for m in store.messages(base) if m["content"].strip()]

            # 3. questions
            for qi, q in enumerate(QUESTIONS):
                row = {"q": q["q"], "cat": q["cat"], "expect": q["expect"]}
                for cond in CONDITIONS:
                    if cond == "memory":
                        cid = store.create_chat(f"Q{qi + 1}", True)["id"]
                    else:
                        cid = store.create_chat(f"Q{qi + 1} baseline", False)["id"]
                        for m in history:
                            store.add_message(cid, m["role"], m["content"])
                    done = await say(cid, q["q"])
                    msg = done.get("message") or {}
                    met = done.get("metrics") or {}
                    ans = msg.get("content", "")
                    rec = (msg.get("meta") or {}).get("recalled") or []
                    row[cond] = {
                        "answer": ans, "correct": score(ans, q["expect"], q.get("stale")),
                        # retrieval on its own: was the needed fact among the recalled notes?
                        "recall_hit": (score(" ".join(r.get("content", "") for r in rec), q["expect"])
                                       if cond == "memory" and q["cat"] != "unknown" else None),
                        "input_tokens": met.get("input_tokens") or 0, "context_tokens": met.get("context_tokens") or 0,
                        "latency_ms": met.get("latency_ms") or 0, "cost": met.get("cost") or 0,
                        "recalled": [r.get("title") or r.get("content", "")[:60] for r in rec][:6],
                    }
                    tick(f"Question {qi + 1} of {len(QUESTIONS)} ({cond})")
                d["questions"].append(row)
                run.save()

            # memory-side cost of building the memory (extraction and linking) is part of the price
            build = store.q("SELECT sum(cost) c, sum(memory_input_tokens) mi, sum(memory_output_tokens) mo FROM turns")[0]
            d["summary"] = summarize(d["questions"])
            d["summary"]["total_cost"] = round(build["c"] or 0, 6)
            d["summary"]["notes"] = len(store.all_notes()) - (d.get("background_notes") or 0)
            d["status"] = "done"
            d["progress"]["step"] = "Done"
        except asyncio.CancelledError:
            d["status"] = "stopped"
            d["progress"]["step"] = "Stopped"
            if d["questions"]:
                d["summary"] = summarize(d["questions"])
        except Exception as e:  # noqa: BLE001
            d["status"] = "error"
            d["error"] = str(e) or e.__class__.__name__
            d["progress"]["step"] = "Failed"
            if d["questions"]:
                d["summary"] = summarize(d["questions"])
        finally:
            d["finished"] = time.time()
            run.save()
            try:
                store.db.close()
            except Exception:  # noqa: BLE001
                pass
            shutil.rmtree(work, ignore_errors=True)


def summarize(rows: list[dict]) -> dict:
    out: dict = {"n": len(rows), "by_condition": {}, "by_category": {}}
    for cond in CONDITIONS:
        rs = [r[cond] for r in rows if cond in r]
        if not rs:
            continue
        out["by_condition"][cond] = {
            "accuracy": sum(r["correct"] for r in rs) / len(rs),
            "correct": sum(r["correct"] for r in rs),
            "avg_context_tokens": sum(r["context_tokens"] for r in rs) / len(rs),      # estimated, any mode
            "avg_input_tokens": sum(r["input_tokens"] for r in rs) / len(rs),          # billed (live mode only)
            "avg_latency_ms": sum(r["latency_ms"] for r in rs) / len(rs),
            "answer_cost": sum(r["cost"] for r in rs),
        }
        hits = [r["recall_hit"] for r in rs if r.get("recall_hit") is not None]
        if hits:
            out["by_condition"][cond]["recall_hits"] = sum(hits)
            out["by_condition"][cond]["recall_questions"] = len(hits)
    for cat in dict.fromkeys(r["cat"] for r in rows):
        rs = [r for r in rows if r["cat"] == cat]
        out["by_category"][cat] = {c: sum(r[c]["correct"] for r in rs if c in r) for c in CONDITIONS} | {"n": len(rs)}
    return out
