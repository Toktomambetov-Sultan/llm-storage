"""A small built-in benchmark: does long-term memory help the agent answer?

A fictional user tells the agent things over several sessions, mixed with ordinary chat.
Then questions about those facts are asked under two conditions:

- memory:   each session is its own chat with memory on; every question is asked in a new
            chat, so the answer can only come from long-term memory (recall).
- baseline: no memory system; the whole conversation so far is sent with every question
            (one long memory-off chat), the usual way chat apps work.

With a model, each answer is graded by a judge (the memory model) against the right answer;
the keyword rules are kept as a second, repeatable score and are the only one in demo mode.
Tokens, latency and cost are recorded.

Two more suites (see benchmarks.py): a sample of LongMemEval, and questions about the user's own
history. The run uses its own data folder, so it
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
from . import benchmarks as B
from . import notes as N
from .agent import Agent
from .importer import Conversation, Importer, Turn, parts_of
from .memory import MemorySystem
from .store import Store

SUITES = ("builtin", "longmemeval", "own")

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
    {"q": "What is my dog's name?", "gold": "Pixel", "expect": [["pixel"]], "cat": "single-hop"},
    {"q": "What breed is my dog?", "gold": "A beagle", "expect": [["beagle"]], "cat": "single-hop"},
    {"q": "What is the name of the company I work for?", "gold": "Loop", "expect": [["loop"]], "cat": "single-hop"},
    {"q": "Which band do I like most?", "gold": "Radiohead", "expect": [["radiohead"]], "cat": "single-hop"},
    {"q": "Which language am I learning?", "gold": "Portuguese", "expect": [["portuguese"]], "cat": "single-hop"},
    {"q": "Which city do I live in now?", "gold": "Lisbon (the user moved there from Berlin)", "expect": [["lisbon"]], "cat": "update",
     # naming the old city is only fine when it is clearly the past
     "stale": {"words": ["berlin"], "unless": ["moved", "used to", "previous", "before", "no longer", "formerly", "anymore", "outdated"]}},
    {"q": "Do I eat meat?", "gold": "No, the user is vegetarian", "expect": [["vegetarian", "don't eat meat", "do not eat meat", "no meat"]], "cat": "single-hop"},
    {"q": "In which city does my sister live?", "gold": "Madrid", "expect": [["madrid"]], "cat": "multi-hop"},
    {"q": "What does my sister do for a living?", "gold": "She is a nurse", "expect": [["nurse"]], "cat": "multi-hop"},
    {"q": "What is my dog scared of?", "gold": "Thunderstorms", "expect": [["thunder", "storm"]], "cat": "multi-hop"},
    {"q": "When is my sister's birthday?", "gold": "14 March", "expect": [["14"], ["march"]], "cat": "multi-hop"},
    {"q": "How do I like your answers to be formatted?", "gold": "Short, with bullet points", "expect": [["short", "bullet", "brief", "concise"]], "cat": "preference"},
    {"q": "What is my cat's name?", "gold": "Unknown: the user never mentioned a cat (only a dog, Pixel)", "expect": [["don't know", "do not know", "not sure", "haven't told", "have not told",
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


def calls_estimate(suite: str = "builtin") -> dict:
    """Rough number of model calls a run makes, shown before starting it."""
    if suite == "longmemeval":
        n = B.SAMPLE_N
        return {"answer_calls": n * 2, "memory_calls": n * 10, "questions": n, "messages": 0}
    if suite == "own":
        n = len(B.own_questions())
        return {"answer_calls": n, "memory_calls": n, "questions": n, "messages": 0}
    msgs = sum(len(s) for s in SESSIONS)
    answers = msgs * 2 + len(QUESTIONS) * 2
    memory_ops = msgs * 3 + len(QUESTIONS) * 4      # extraction + link decisions + judging (approximate)
    return {"answer_calls": answers, "memory_calls": memory_ops, "messages": msgs, "questions": len(QUESTIONS)}


async def _say(agent, cid: str, text: str) -> dict:
    t = agent.start(cid, text)
    await t.task
    done = next((e for e in t.events if e["type"] == "done"), {})
    err = next((e for e in t.events if e["type"] == "error"), None)
    if err and not done.get("message"):
        raise RuntimeError(err["message"])
    return done


def _answer_row(done: dict) -> dict:
    msg = done.get("message") or {}
    met = done.get("metrics") or {}
    rec = (msg.get("meta") or {}).get("recalled") or []
    return {"answer": msg.get("content", ""), "rec": rec,
            "input_tokens": met.get("input_tokens") or 0,
            "cached_tokens": (met.get("cache_read_tokens") or 0) + (met.get("cache_write_tokens") or 0), "context_tokens": met.get("context_tokens") or 0,
            "latency_ms": met.get("latency_ms") or 0, "cost": met.get("cost") or 0,
            "recalled": [r.get("title") or r.get("content", "")[:60] for r in rec][:6]}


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
    def start(self, background: bool = False, suite: str = "builtin") -> dict:
        """background: copy the user's real notes into the run's memory first, so recall has to find the
        scripted facts among them (the real memory is only read, never changed).
        suite: builtin (the scripted user), longmemeval (a sample of it) or own (the user's own history)."""
        if self.running():
            raise RuntimeError("busy")
        suite = suite if suite in SUITES else "builtin"
        if suite == "own" and not B.own_questions():
            raise ValueError("No questions about your history yet: run  python -m brain.retrieval_eval generate  first.")
        self.dir.mkdir(parents=True, exist_ok=True)
        rid = "ev-" + uuid.uuid4().hex[:10]
        llm = self.llm_of()
        s = config.load_settings()
        total = {"builtin": sum(len(x) for x in SESSIONS) * 2 + len(QUESTIONS) * 2,
                 "longmemeval": B.SAMPLE_N * 3, "own": len(B.own_questions())}[suite]
        data = {
            "id": rid, "status": "running", "created": time.time(), "mode": llm.mode,
            "answer_model": "demo" if llm.mode == "demo" else s.answer_model,
            "memory_model": "demo" if llm.mode == "demo" else s.memory_model,
            "settings": {"short_term_messages": s.short_term_messages, "recall_k": s.recall_k, "hops": s.hops},
            "suite": suite, "background": background or suite == "own", "background_notes": 0,
            "grader": "keywords" if llm.mode == "demo" else "judge",
            "progress": {"done": 0, "total": total, "step": "Copying your memories…" if background or suite == "own" else "Starting…"},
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
        store = None
        try:
            if d.get("suite") == "longmemeval":
                return await self._run_lme(run, work)
            store = Store(work / "brain.db")
            memory = MemorySystem(store, self.embedder, work / "notes")
            if d.get("background"):
                (work / "notes").mkdir(parents=True, exist_ok=True)
                for _, f, _ in N.scan(config.NOTES_DIR):
                    shutil.copy2(f, work / "notes" / f.name)
                d["background_notes"] = (await asyncio.to_thread(memory.reindex))["notes"]
                d["progress"]["step"] = "Memory: session 1"
                run.save()
            agent, pick = self._agent(store, memory)
            judge_model = config.load_settings().memory_model

            async def say(cid: str, text: str) -> dict:
                return await _say(agent, cid, text)

            def tick(step: str) -> None:
                self._tick(run, step)

            if d.get("suite") == "own":
                return await self._run_own(run, store, agent, pick, judge_model)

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
                    a = _answer_row(done)
                    rec = a.pop("rec")
                    kw = score(a["answer"], q["expect"], q.get("stale"))
                    j, why = await B.judge(pick(), judge_model, q["q"], q["gold"], a["answer"],
                                           "abstain" if q["cat"] == "unknown" else "knowledge-update" if q["cat"] == "update" else "")
                    row[cond] = {
                        **a, "correct": kw if j is None else j, "keyword_correct": kw, "judge": j, "judge_why": why,
                        # retrieval on its own: was the needed fact among the recalled notes?
                        "recall_hit": (score(" ".join(r.get("content", "") for r in rec), q["expect"])
                                       if cond == "memory" and q["cat"] != "unknown" else None),
                    }
                    tick(f"Question {qi + 1} of {len(QUESTIONS)} ({cond})")
                d["questions"].append(row)
                run.save()

            # memory-side cost of building the memory (extraction and linking) is part of the price
            build = store.q("SELECT sum(cost) c, sum(memory_input_tokens) mi, sum(memory_output_tokens) mo FROM turns")[0]
            d["summary"] = summarize(d["questions"])
            d["summary"]["total_cost"] = round(build["c"] or 0, 6)
            d["summary"]["notes"] = store.note_count() - (d.get("background_notes") or 0)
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

    # ---- shared pieces ----
    def _agent(self, store, memory):
        agent = Agent(store, memory)
        agent.demo.delay = 0

        def pick():                             # same model and key as the app; demo runs instantly
            llm = self.llm_of()
            return agent.demo if llm.mode == "demo" else llm
        agent.llm = pick
        return agent, pick

    @staticmethod
    def _tick(run: EvalRun, step: str, n: int = 1) -> None:
        run.data["progress"]["done"] += n
        run.data["progress"]["step"] = step
        run.save()

    def _finish(self, run: EvalRun, cost: float = 0.0, notes: int | None = None) -> None:
        d = run.data
        d["summary"] = summarize(d["questions"])
        d["summary"]["total_cost"] = round(cost, 6)
        if notes is not None:
            d["summary"]["notes"] = notes
        d["status"] = "done"
        d["progress"]["step"] = "Done"

    # ---- the user's own history ----
    async def _run_own(self, run: EvalRun, store, agent, pick, judge_model) -> None:
        d = run.data
        agent.learn = False                     # answer from the copied memory; write nothing to it
        for qi, q in enumerate(B.own_questions()):
            cid = store.create_chat(f"Q{qi + 1}", True)["id"]
            a = _answer_row(await _say(agent, cid, q["q"]))
            rec = a.pop("rec")
            j, why = await B.judge(pick(), judge_model, q["q"], q["a"], a["answer"])
            src = q.get("note")
            row = {"q": q["q"], "cat": q.get("source") or "your history", "gold": q["a"],
                   "memory": {**a, "correct": bool(j), "judge": j, "judge_why": why,
                              "recall_hit": (any(r.get("id") == src for r in rec) if src else None)}}
            d["questions"].append(row)
            self._tick(run, f"Question {qi + 1} of {d['progress']['total']}")
        cost = store.q("SELECT sum(cost) c FROM turns")[0]["c"] or 0
        self._finish(run, cost)

    # ---- LongMemEval ----
    async def _run_lme(self, run: EvalRun, work: Path) -> None:
        d = run.data
        d["progress"]["step"] = "Downloading the LongMemEval sample…"
        run.save()
        sample = await asyncio.to_thread(B.lme_sample)
        d["progress"]["total"] = len(sample) * 3
        s = config.load_settings()
        cost = 0.0
        notes = 0
        for qi, item in enumerate(sample):
            sub = work / f"q{qi}"
            store = Store(sub / "brain.db")
            try:
                memory = MemorySystem(store, self.embedder, sub / "notes")
                agent, pick = self._agent(store, memory)
                agent.learn = False
                # 1. build this question's memory from its sessions, as an import would
                imp = Importer(memory, store, pick)
                imp.dir = sub / "imports"
                imp.state_path = imp.dir / "state.json"
                imp.state = {"conversations": {}}
                imp.job = {"current": [], "log": [], "tokens": {"input": 0, "output": 0},
                           "parts": {"done": 0, "total": 0, "failed": 0},
                           "notes": {"created": 0, "merged": 0, "superseded": 0, "skipped": 0, "links": 0}}
                link_lock = asyncio.Lock()
                sessions = B.lme_sessions(item)
                for si, (date, pairs) in enumerate(sessions):
                    conv = Conversation(key=f"lme:{item['question_id']}:{si}", app="claude.ai", project="claude.ai",
                                        title=f"Chat {si + 1}", turns=[Turn(date, u, a) for u, a in pairs])
                    await imp._conversation(conv, parts_of(conv), pick(), s.memory_model, s, link_lock)
                notes += store.note_count()
                self._tick(run, f"Question {qi + 1} of {len(sample)}: memory built from {len(sessions)} chats")
                # 2. ask: with memory (a new chat), and with the whole sessions in context
                today = item["question_date"]
                question = f"(Today is {today}.) {item['question']}"
                row = {"q": item["question"], "cat": B.lme_kind(item), "gold": str(item["answer"]),
                       "id": item["question_id"]}
                for cond in CONDITIONS:
                    if cond == "memory":
                        cid = store.create_chat("Q", True)["id"]
                    else:
                        cid = store.create_chat("Q baseline", False)["id"]
                        for date, pairs in sessions:
                            for u, a in pairs:
                                store.add_message(cid, "user", f"[{date[:16]}] {u}")
                                if a:
                                    store.add_message(cid, "assistant", a)
                    a = _answer_row(await _say(agent, cid, question))
                    a.pop("rec")
                    j, why = await B.judge(pick(), s.memory_model, item["question"], str(item["answer"]),
                                           a["answer"], B.lme_kind(item))
                    row[cond] = {**a, "correct": bool(j), "judge": j, "judge_why": why, "recall_hit": None}
                    self._tick(run, f"Question {qi + 1} of {len(sample)} ({cond})")
                cost += store.q("SELECT sum(cost) c FROM turns")[0]["c"] or 0
                d["questions"].append(row)
                run.save()
            finally:
                store.db.close()
                shutil.rmtree(sub, ignore_errors=True)
        self._finish(run, cost, notes)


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
            "avg_input_tokens": sum(r["input_tokens"] for r in rs) / len(rs),          # not from the cache (0 in demo mode)
            "avg_cached_tokens": sum(r.get("cached_tokens", 0) for r in rs) / len(rs),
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
