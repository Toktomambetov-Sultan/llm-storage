"""Benchmarks beyond the built-in scripted user: a sample of LongMemEval, and questions about the
user's own history. Answers are graded by a judge model (the memory model, Haiku by default).

longmemeval  LongMemEval (Wu et al., 2024; MIT licence), the "oracle" version: each question comes
             with the few chat sessions that hold its answer, between a user and an assistant, with
             dates. For each question Brain builds a fresh memory from those sessions (the importer
             reads them as it reads Claude Code or claude.ai chats), then answers in a new chat. The
             baseline gets the whole sessions in its context instead. A sample of SAMPLE_N questions,
             spread evenly over the six question types, is drawn once and kept, so runs compare.
own          Questions about the user's own notes (written by the memory model from a spread of notes,
             see retrieval_eval.py generate), asked among a copy of the real memory. There is no
             baseline: no context window holds a whole history.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import urllib.request
from datetime import datetime
from pathlib import Path

from pydantic import BaseModel, Field

from . import config

LME_URL = "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_oracle.json"
SAMPLE_N = 30
MAX_HISTORY_CHARS = 40_000            # leave out the longest histories: they cost the most to build


class Judgement(BaseModel):
    correct: bool
    why: str = Field("", description="One short sentence")


JUDGE_PROMPT = """You grade an assistant's answer to a question about the user's past conversations.

Question: {question}
Correct answer: {gold}
Assistant's answer: {answer}

{rule}
Judge meaning, not wording. Extra detail is fine unless it contradicts the correct answer.
Is the assistant's answer correct?"""

RULES = {
    "abstain": "The correct answer is that the question cannot be answered from the conversations. The answer "
               "is correct only if it says it does not know or that this was never mentioned.",
    "temporal-reasoning": "For counts of days, weeks or months, an answer off by one is still correct.",
    "knowledge-update": "The user's information changed over time. The answer is correct if it gives the "
                        "latest value, even if it also mentions the earlier one as past.",
    "single-session-preference": "The correct answer describes what the user would want. The answer is correct "
                                 "if it follows those preferences; it need not repeat them.",
}


async def judge(llm, model: str, question: str, gold: str, answer: str, kind: str = "") -> tuple[bool | None, str]:
    """(correct, why), or (None, "") when there is no model to judge (demo) or the judge failed."""
    if getattr(llm, "mode", "demo") == "demo" or not hasattr(llm, "_structured"):
        return None, ""
    if not answer.strip():
        return False, "no answer"
    prompt = JUDGE_PROMPT.format(question=question, gold=gold, answer=answer[:4000], rule=RULES.get(kind, ""))
    try:
        out, _ = await llm._structured(prompt, Judgement, model)
    except Exception:  # noqa: BLE001 - a judge failure falls back to the keyword score
        return None, ""
    return (out.correct, out.why[:200]) if out else (None, "")


# ---------------- LongMemEval ----------------
def _evals_dir() -> Path:
    return config.DATA_DIR / "evals"


def lme_sample(n: int = SAMPLE_N, seed: int = 7) -> list[dict]:
    """The kept sample; drawn (and the dataset downloaded, ~15 MB) the first time."""
    d = _evals_dir()
    d.mkdir(parents=True, exist_ok=True)
    path = d / "longmemeval-sample.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    raw = d / "longmemeval_oracle.json"
    if not raw.exists():
        tmp = raw.with_suffix(".part")
        with urllib.request.urlopen(LME_URL, timeout=120) as r, open(tmp, "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
        tmp.replace(raw)
    data = json.loads(raw.read_text(encoding="utf-8"))
    by_type: dict[str, list[dict]] = {}
    for q in data:
        size = sum(len(t["content"]) for s in q["haystack_sessions"] for t in s)
        if size <= MAX_HISTORY_CHARS:
            by_type.setdefault(q["question_type"], []).append(q)
    rng = random.Random(seed)
    types = sorted(by_type)
    per = max(1, n // len(types))
    out = []
    for t in types:
        pool = sorted(by_type[t], key=lambda q: hashlib.sha1(q["question_id"].encode()).hexdigest())
        out += rng.sample(pool, min(per, len(pool)))
    path.write_text(json.dumps(out), encoding="utf-8")
    return out


def lme_date(s: str) -> str:
    """'2023/04/10 (Mon) 17:50' -> ISO."""
    m = re.match(r"(\d{4})/(\d{2})/(\d{2})\D+(\d{2}):(\d{2})", s or "")
    if not m:
        return ""
    y, mo, d, h, mi = map(int, m.groups())
    return datetime(y, mo, d, h, mi).isoformat()


def lme_sessions(q: dict) -> list[tuple[str, list[tuple[str, str]]]]:
    """[(iso date, [(user, assistant), ...]), ...] in date order."""
    out = []
    for date, sess in zip(q["haystack_dates"], q["haystack_sessions"]):
        pairs, user = [], None
        for t in sess:
            if t["role"] == "user":
                if user is not None:
                    pairs.append((user, ""))
                user = t["content"]
            elif user is not None:
                pairs.append((user, t["content"]))
                user = None
        if user is not None:
            pairs.append((user, ""))
        out.append((lme_date(date), pairs))
    return sorted(out, key=lambda x: x[0])


def lme_kind(q: dict) -> str:
    return "abstain" if q["question_id"].endswith("_abs") else q["question_type"]


# ---------------- own history ----------------
def own_questions() -> list[dict]:
    path = _evals_dir() / "own-questions.json"
    if not path.exists():
        return []
    return [q for q in json.loads(path.read_text(encoding="utf-8")) if q.get("q") and q.get("a")]
