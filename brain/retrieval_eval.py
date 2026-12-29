"""Retrieval benchmark on your own memory: does the hook find the right note, in the language you
type in, and stay quiet when nothing fits?

  python -m brain.retrieval_eval generate   write questions from your notes (memory model, ~5 calls, once)
  python -m brain.retrieval_eval harden     put them in Russian and in mixed Russian-English, and label
                                            prompts from your real sessions with the notes that would
                                            help (memory model, ~15 calls, once)
  python -m brain.retrieval_eval run        compare models and thresholds; no model calls

`run` copies the index to data/evals/retrieval-work (your memory is never touched) and embeds it with
each model. A question written from a note is easy to match, and a haiku is easy to ignore, so what
counts most are the real prompts: they use the same words as the notes whether or not one fits.

The threshold is chosen on one half of the questions and prompts ("tune") and reported on the other
("check"), so the numbers are not the ones it was fitted to:

  found en/ru/mixed   the hook would add the question's own note
  noise real          share of real prompts no note fits that would still get one
  noise off-topic     the same for prompts with nothing to do with you
  helped real         share of real prompts with a fitting note that would get one of them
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
PROMPTS = config.DATA_DIR / "evals" / "real-prompts.json"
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


# ---------------- harder questions ----------------
class Wording(BaseModel):
    n: int
    russian: str
    mixed: str


class Wordings(BaseModel):
    items: list[Wording]


class Label(BaseModel):
    prompt: int
    helpful: list[str]


class Labels(BaseModel):
    items: list[Label]


WORDING_PROMPT = """A Russian-speaking developer types these questions to a coding assistant. Rewrite each one twice:
- russian: natural Russian. Keep only names of products, files and code as they are.
- mixed: how such a developer really types: Russian sentences with English technical words left in.
Do not translate word for word and do not add information. Return one item per question with its number.

{items}"""

LABEL_PROMPT = """A tool adds notes from a developer's long-term memory to the prompts they type to a coding assistant.
For each prompt below, list the ids of the candidate notes the assistant would do worse WITHOUT: the note
holds a specific fact, decision, preference or fix that changes what the right answer or action is.
Return an empty list when the notes only share a topic, a project or some words with the prompt; when they
are background that is merely nice to know; or when the prompt can't be understood without the conversation
it was typed in ("yes, do it", "fix all of them"). Most prompts need none. Be strict.

{items}"""


def real_prompts(n: int = 72, seed: int = 11) -> list[dict]:
    """Prompts typed in past Claude Code sessions, spread over projects, cleaned as the hook cleans them."""
    from .bridge import MIN_WORDS_CHARS, clean_prompt
    from .importer import is_scratch, parse_claude_code, projects_root
    from .redact import redact

    by: dict[str, list[dict]] = {}
    for f in sorted(projects_root().glob("*/*.jsonl")):
        conv = parse_claude_code(f)
        if not conv:
            continue
        for t in conv.turns:
            q = redact(clean_prompt(t.user))
            if MIN_WORDS_CHARS <= len(q) <= 500 and not t.user.startswith("/"):
                by.setdefault(conv.project, []).append({"q": q, "project": conv.project, "key": conv.key})
    rng = random.Random(seed)
    for v in by.values():
        rng.shuffle(v)
    out, seen = [], set()
    while len(out) < n and any(by.values()):
        for v in by.values():
            if v and len(out) < n:
                x = v.pop()
                if x["q"] not in seen:
                    seen.add(x["q"])
                    out.append(x)
    return out


async def harden(n: int = 72) -> None:
    from .claude_code import ClaudeCodeLLM, SubscriptionInfo

    sub = SubscriptionInfo().refresh()
    if not sub.available:
        raise SystemExit("Needs the Claude Code subscription (claude login).")
    llm, model = ClaudeCodeLLM(sub.exe), config.load_settings().memory_model
    gate = asyncio.Semaphore(4)

    async def ask(prompt, schema):
        async with gate:
            return (await llm._structured(prompt, schema, model))[0]

    # A prompt's own conversation was learned too: its notes would fit perfectly and prove nothing, so
    # they are left out here and when measuring.
    qs = json.loads(QUESTIONS.read_text(encoding="utf-8"))

    async def word(i):
        part = qs[i:i + 10]
        out = await ask(WORDING_PROMPT.format(items="\n".join(f"[{j}] {q['q']}" for j, q in enumerate(part))), Wordings)
        for w in out.items if out else []:
            if 0 <= w.n < len(part):
                part[w.n].update(ru=w.russian, mixed=w.mixed)

    prompts = real_prompts(n)
    # candidates from every way of searching, so the labels don't favour one model
    store = Store(copy_index())
    embs = [Embedder(model=m) for m in ("all-MiniLM-L6-v2", "paraphrase-multilingual-MiniLM-L12-v2")]
    for p in prompts:
        p["cands"] = [i for i, _ in store.fts(p["q"], 8)]
    for emb in embs:
        wait(emb)
        embed_all(store, emb)
        mem = MemorySystem(store, emb, WORK / "notes")
        for p in prompts:
            p["cands"] += [i for i, _ in mem.vector_search(emb.embed_query(p["q"]), 8)]

    async def label(i):
        part, items = prompts[i:i + 6], []
        for j, p in enumerate(part):
            notes = [x for x in (store.get_note(c) for c in dict.fromkeys(p["cands"]))
                     if x and not x.superseded_by and (x.origin or {}).get("key") != p["key"]]
            items.append(f"<prompt n={j} project={p['project']}>\n{p['q']}\n</prompt>\nCandidates:\n" +
                         "\n".join(f"[{x.id}] {x.title}: {x.content[:350]}" for x in notes))
        out = await ask(LABEL_PROMPT.format(items="\n\n".join(items)), Labels)
        for x in out.items if out else []:
            if 0 <= x.prompt < len(part):
                part[x.prompt]["notes"] = [h.strip("[]") for h in x.helpful if h.strip("[]") in part[x.prompt]["cands"]]

    await asyncio.gather(*(word(i) for i in range(0, len(qs), 10) if "ru" not in qs[i]), *(label(i) for i in range(0, len(prompts), 6)))
    store.db.close()
    shutil.rmtree(WORK, ignore_errors=True)
    prompts = [{"q": p["q"], "project": p["project"], "key": p["key"], "notes": p["notes"]} for p in prompts if "notes" in p]
    QUESTIONS.write_text(json.dumps(qs, indent=1, ensure_ascii=False), encoding="utf-8")
    PROMPTS.write_text(json.dumps(prompts, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{sum('ru' in q for q in qs)} questions in Russian and mixed wording; {len(prompts)} real prompts, "
          f"{sum(not p['notes'] for p in prompts)} of which need no note")


# ---------------- measuring ----------------
def cases() -> list[dict]:
    """Every prompt to try: {set, half, q, want}. want: the notes that fit ([] = the hook should add none)."""
    out = []
    for i, q in enumerate(json.loads(QUESTIONS.read_text(encoding="utf-8"))):
        for lang, key in (("en", "q"), ("ru", "ru"), ("mixed", "mixed")):
            if q.get(key):
                out.append({"set": lang, "half": i % 2, "q": q[key], "want": [q["note"]]})
    if PROMPTS.exists():
        for i, p in enumerate(json.loads(PROMPTS.read_text(encoding="utf-8"))):
            out.append({"set": "real+" if p["notes"] else "real-", "half": i % 2, "q": p["q"], "want": p["notes"],
                        "key": p["key"]})
    return out + [{"set": "off", "half": i % 2, "q": q, "want": []} for i, q in enumerate(OFF_TOPIC)]


def search(mem: MemorySystem, cs: list[dict], pool: int, rerank: bool, hops: int) -> list[dict]:
    """Run every case once; thresholds are applied to the stored scores afterwards."""
    s = config.load_settings()
    out = []
    for c in cs:
        t0 = time.perf_counter()
        res = mem.recall(c["q"], pool, hops, s.half_life_days, reinforce=False, rerank=rerank)
        out.append({**c, "ms": (time.perf_counter() - t0) * 1000,
                    "hits": [(r.note.id, r.relevance if rerank else r.vector, round(r.vector, 3)) for r in res
                             if not r.note.superseded_by and (r.note.origin or {}).get("key", "") != c.get("key")]})
    return out


def score(rows: list[dict], threshold: float, k: int, half: int | None = None) -> dict:
    """Share of cases per set in which a wanted note (or, for "real-" and "off", any note) would be added."""
    got: dict[str, list[bool]] = {}
    for r in rows:
        if half is not None and r["half"] != half:
            continue
        added = [i for i, v, _ in r["hits"] if (v or 0) >= threshold][:k]
        got.setdefault(r["set"], []).append(bool(set(added) & set(r["want"])) if r["want"] else bool(added))
    return {s: sum(v) / len(v) for s, v in got.items()}


def goodness(m: dict) -> float:
    """What the threshold is tuned for: notes found in every wording, less noise on real prompts."""
    found = [m[s] for s in ("en", "ru", "mixed", "real+") if s in m]
    noise = [m[s] for s in ("real-", "off") if s in m]
    return sum(found) / max(1, len(found)) - sum(noise) / max(1, len(noise))


SETUPS = [  # (label, embedder, re-ranker or None, candidates it reads)
    ("english, 15 candidates", "all-MiniLM-L6-v2", "Xenova/ms-marco-MiniLM-L-6-v2", 15),
    ("multilingual, no re-ranker", "paraphrase-multilingual-MiniLM-L12-v2", None, 15),
    ("multilingual, 8 candidates", "paraphrase-multilingual-MiniLM-L12-v2", "BAAI/bge-reranker-v2-m3-int8", 8),
]


def run(only: list[str] | None = None, hops: tuple[int, ...] = (0, 2)) -> None:
    if not QUESTIONS.exists():
        raise SystemExit("No questions yet: run `python -m brain.retrieval_eval generate` first.")
    cs = cases()
    store, rows, raw, embedded, rankers = Store(copy_index()), [], [], "", {}
    for label, model, ranker, pool in SETUPS:
        if only and not any(o in label for o in only):
            continue
        emb = Embedder(model=model)
        wait(emb)
        if embedded != model:
            embed_all(store, emb)
            embedded = model
        mem = MemorySystem(store, emb, WORK / "notes")
        if ranker:
            rankers.setdefault(ranker, Reranker(model=ranker))
            wait(rankers[ranker])
            mem.reranker = rankers[ranker]
        M.RERANK_POOL = pool
        for h in hops:
            res = search(mem, cs, pool, bool(ranker), h)
            ms = sorted(r["ms"] for r in res)
            # every score, without the texts: other thresholds can be tried without running it all again
            raw.append({"setup": label, "hops": h, "cases": [{x: r[x] for x in ("set", "half", "want", "hits", "ms")} for r in res]})
            for k in (3, 5):
                grid = [x / 100 for x in (range(2, 80, 3) if ranker else range(30, 70, 2))]
                th = max(grid, key=lambda x: (round(goodness(score(res, x, k, 0)), 4), x))
                m = score(res, th, k, 1)
                rows.append({"setup": label, "hops": h, "k": k, "threshold": th, "check": m, "tune": score(res, th, k, 0),
                             "ms_median": ms[len(ms) // 2], "ms_p95": ms[int(len(ms) * .95)]})
                print(f"{label}, hops {h}, up to {k} notes, threshold {th:.2f} | " +
                      "  ".join(f"{s} {v:.0%}" for s, v in m.items()) + f" | {ms[len(ms) // 2]:.0f} ms, p95 {ms[int(len(ms) * .95)]:.0f}")
    store.db.close()
    out = config.DATA_DIR / "evals" / "retrieval-results.json"
    out.write_text(json.dumps({"at": time.time(), "cases": len(cs), "rows": rows}, indent=1), encoding="utf-8")
    out.with_name("retrieval-scores.json").write_text(json.dumps(raw), encoding="utf-8")
    shutil.rmtree(WORK, ignore_errors=True)
    print(f"Saved {out}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "run"
    if cmd == "generate":
        asyncio.run(generate())
    elif cmd == "harden":
        asyncio.run(harden())
    else:
        run(sys.argv[2:] or None)
