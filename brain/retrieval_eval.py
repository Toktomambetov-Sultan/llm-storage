"""Retrieval benchmark on your own memory: does recall find the right note, and stay quiet when
nothing fits?

  python -m brain.retrieval_eval generate   write questions from your notes (Haiku, ~5 calls, once)
  python -m brain.retrieval_eval run        compare embedding models, re-ranking and hook policies

`generate` picks notes that came from your past conversations and asks the memory model for the
question you might type in a later session to get each one back, in your own words. `run` copies
the index to data/evals/retrieval-work (your memory is never touched), embeds it with each model
and reports, per configuration:

  hit@1, hit@5, MRR   the question's own note ranks first / in the top 5 (mean reciprocal rank)
  hook: found         the hook would add the question's note to the session
  hook: off-topic     notes the hook would add, on average, to prompts with nothing to do with you
"""
from __future__ import annotations

import asyncio
import json
import random
import shutil
import sqlite3
import sys
import time
from pathlib import Path

from pydantic import BaseModel

from . import config
from . import memory as M
from .embed import MODELS, Embedder
from .memory import MemorySystem
from .rerank import Reranker
from .store import Store

QUESTIONS = config.DATA_DIR / "evals" / "own-questions.json"
WORK = config.DATA_DIR / "evals" / "retrieval-work"

# prompts a coding agent gets that have nothing to do with the person's own work
OFF_TOPIC = [
    "write a haiku about autumn leaves", "what's the capital of Australia?", "explain TCP vs UDP in two sentences",
    "how do I center a div horizontally and vertically in CSS?", "write a python function that reverses a linked list",
    "what's the difference between a process and a thread?", "convert 72 fahrenheit to celsius",
    "give me a regex that matches an email address", "what is the time complexity of quicksort?",
    "suggest three names for a cat", "summarize the plot of Romeo and Juliet", "what does HTTP 418 mean?",
    "how many bytes are in a kilobyte?", "write a SQL query that counts rows per day",
    "explain what a monad is like I'm five", "translate 'good morning' into Spanish and French",
    "what is the boiling point of water at sea level?", "fix the grammar: 'me and him goes to school'",
    "list the planets of the solar system", "how does a bloom filter work?",
    "write a bash one-liner to count lines in all .txt files", "what's a good stretching routine for the morning?",
    "explain the CAP theorem", "recommend a book about the history of mathematics",
    "what year did the Berlin wall fall?",
]


class Q(BaseModel):
    note: int
    question: str
    answer: str


class QS(BaseModel):
    items: list[Q]


GEN_PROMPT = """Below are notes from a person's long-term memory, taken from their past conversations with an AI assistant.

For each note, write the question this person might naturally type in a LATER session, when they need this information again: in their own words, the way someone who half-remembers would ask. Do not copy the note's title or its rare phrases word for word. The question must be answerable from that note alone, and should not be answerable from general knowledge. Also give the short answer.

Return one item per note, with the note's number.

{notes}"""


def pick_notes(store: Store, n: int = 40, seed: int = 7) -> list:
    pool = [x for x in store.all_notes()
            if (x.origin or {}).get("app") in ("claude-code", "claude.ai") and not x.superseded_by
            and x.kind in ("semantic", "procedural") and len(x.content) > 150]
    random.Random(seed).shuffle(pool)
    by_src: dict[str, list] = {}
    for x in pool:
        by_src.setdefault(MemorySystem.source_of(x), []).append(x)
    out = []
    while len(out) < n and any(by_src.values()):          # round-robin over sources
        for src in list(by_src):
            if by_src[src] and len(out) < n:
                out.append(by_src[src].pop())
    return out


async def generate(n: int = 40) -> None:
    from .claude_code import ClaudeCodeLLM, SubscriptionInfo

    sub = SubscriptionInfo().refresh()
    if not sub.available:
        raise SystemExit("Needs the Claude Code subscription (claude login) to write questions.")
    llm = ClaudeCodeLLM(sub.exe)
    store = Store(config.DB_PATH)
    notes = pick_notes(store, n)
    out = []
    for i in range(0, len(notes), 8):
        batch = notes[i:i + 8]
        text = "\n\n".join(f"[{j}] {x.title}\n{x.content}" for j, x in enumerate(batch))
        res, _ = await llm._structured(GEN_PROMPT.format(notes=text), QS, config.load_settings().memory_model)
        for item in (res.items if res else []):
            if 0 <= item.note < len(batch):
                x = batch[item.note]
                out.append({"q": item.question, "a": item.answer, "note": x.id, "title": x.title,
                            "source": MemorySystem.source_of(x)})
        print(f"  {len(out)} questions so far")
    QUESTIONS.parent.mkdir(parents=True, exist_ok=True)
    QUESTIONS.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {len(out)} questions to {QUESTIONS}")


def copy_index() -> Path:
    WORK.mkdir(parents=True, exist_ok=True)
    dst = WORK / "brain.db"
    if dst.exists():
        dst.unlink()
    src = sqlite3.connect(str(config.DB_PATH))
    out = sqlite3.connect(str(dst))
    with out:
        src.backup(out)
    src.close(); out.close()
    return dst


def embed_all(store: Store, emb: Embedder) -> None:
    notes = store.all_notes()
    for i in range(0, len(notes), 64):
        batch = notes[i:i + 64]
        vecs = emb.embed([MemorySystem._embed_text(n) for n in batch])
        for n, v in zip(batch, vecs):
            store.upsert_note(n, v, emb.name)


def wait(obj, attr="status", ok=("ready",), secs=300):
    t0 = time.time()
    while getattr(obj, attr) not in ok and time.time() - t0 < secs:
        if getattr(obj, attr) in ("fallback", "off"):
            raise SystemExit(f"{type(obj).__name__} could not load")
        time.sleep(0.3)


def evaluate(mem: MemorySystem, qs: list[dict], rerank: bool, policy) -> dict:
    s = config.load_settings()
    hits1 = hits5 = 0
    rr = 0.0
    found = 0
    for q in qs:
        res = mem.recall(q["q"], 10, s.hops, s.half_life_days, reinforce=False, rerank=rerank)
        ids = [r.note.id for r in res]
        if q["note"] in ids:
            rank = ids.index(q["note"]) + 1
            rr += 1 / rank
            hits1 += rank == 1
            hits5 += rank <= 5
        if q["note"] in [r.note.id for r in policy(res)]:
            found += 1
    off = [len(policy(mem.recall(p, 10, s.hops, s.half_life_days, reinforce=False, rerank=rerank))) for p in OFF_TOPIC]
    n = len(qs)
    return {"hit@1": hits1 / n, "hit@5": hits5 / n, "mrr": rr / n, "hook_found": found / n,
            "hook_offtopic_avg": sum(off) / len(off), "hook_offtopic_any": sum(1 for o in off if o) / len(off)}


def run(models: list[str] | None = None) -> None:
    if not QUESTIONS.exists():
        raise SystemExit("No questions yet: run `python -m brain.retrieval_eval generate` first.")
    qs = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    db = copy_index()
    rer = Reranker()
    wait(rer)
    rows = []
    for label in models or list(MODELS):
        store = Store(db)
        emb = Embedder(model=label)
        wait(emb)
        t0 = time.time()
        embed_all(store, emb)
        mem = MemorySystem(store, emb, WORK / "notes")
        print(f"\n{label}: embedded {store.note_count()} notes in {time.time() - t0:.0f}s")
        vec_gate = lambda res, t=emb.link_threshold * 0.9: [r for r in res if r.vector >= t][:5]
        configs = [("no re-rank, hook: vector gate", False, vec_gate)]
        mem.reranker = rer
        for t in (0.05, 0.15, 0.3, 0.5):
            configs.append((f"re-rank, hook: relevance >= {t}", True,
                            lambda res, t=t: [r for r in res if (r.relevance or 0) >= t][:5]))
        for name, rk, pol in configs:
            m = evaluate(mem, qs, rk, pol)
            rows.append({"model": label, "config": name, **m})
            print(f"  {name:34} hit@1 {m['hit@1']:.0%}  hit@5 {m['hit@5']:.0%}  MRR {m['mrr']:.2f}  "
                  f"| hook found {m['hook_found']:.0%}, off-topic {m['hook_offtopic_avg']:.2f}/prompt "
                  f"({m['hook_offtopic_any']:.0%} get any)")
        store.db.close()
    out = config.DATA_DIR / "evals" / "retrieval-results.json"
    out.write_text(json.dumps({"at": time.time(), "questions": len(qs), "rows": rows}, indent=1), encoding="utf-8")
    shutil.rmtree(WORK, ignore_errors=True)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "run"
    if cmd == "generate":
        asyncio.run(generate())
    else:
        run(sys.argv[2:] or None)
