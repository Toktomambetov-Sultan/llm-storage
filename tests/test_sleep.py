"""Deep sleep: episodes folded into lasting facts, contradicted facts retired; and sleeping on its own."""
import asyncio
import re
import time

import pytest

from brain import notes as N
from brain.embed import Embedder
from brain.memory import MemorySystem
from brain.sleep import AutoSleep, ConflictOut, DeepSleep, FoldFact, FoldOut, Verdict
from brain.store import Store


@pytest.fixture
def mem(tmp_path, monkeypatch):
    monkeypatch.setenv("BRAIN_DATA", str(tmp_path / "data"))
    import importlib

    from brain import config
    importlib.reload(config)
    config.ensure_dirs()
    return MemorySystem(Store(tmp_path / "b.db"), Embedder(load_model=False), tmp_path / "notes")


def add(mem, content, kind, created):
    n = N.Note(id=N.new_id(), content=content, title=content[:50], kind=kind, created=created, last_accessed=created)
    mem.save(n)
    return n


class FakeLLM:
    """Stands in for the memory model: folds Helm deploys into one fact; finds the moved-city conflict."""
    mode = "api"

    def __init__(self):
        self.calls = []

    async def _structured(self, prompt, schema, model):
        self.calls.append(schema.__name__)
        if schema is FoldOut:
            eps = prompt.split("Episodes:")[1].split("Already known:")[0]
            ids = re.findall(r"\[(n-[\w-]+)\]", eps)
            return FoldOut(facts=[FoldFact(title="Deploys with Helm", content="The user deploys the shop API with Helm to staging.",
                                           sources=ids[:3], tags=["deploy"])]), None
        if schema is ConflictOut:
            pairs = re.split(r"Pair (\d+):", prompt)[1:]
            out = []
            for i in range(0, len(pairs), 2):
                body = pairs[i + 1]
                if "Lisbon" in body and "Porto" in body:
                    out.append(Verdict(pair=int(pairs[i]), contradicts=True, why="moved city"))
            return ConflictOut(verdicts=out), None
        raise AssertionError(schema)


def test_deep_sleep_folds_episodes_and_retires_contradicted_facts(mem):
    eps = [add(mem, f"On day {d} the user deployed the shop API with Helm to the staging cluster.", "episodic", f"2026-12-0{d}T10:00:00+00:00")
           for d in (1, 2, 3, 4)]
    old = add(mem, "The user lives in Lisbon, in Portugal, near the river.", "semantic", "2026-01-01T10:00:00+00:00")
    new = add(mem, "The user lives in Porto, in Portugal, near the river.", "semantic", "2026-11-01T10:00:00+00:00")

    llm = FakeLLM()
    r = asyncio.run(DeepSleep(mem).run(llm, "m"))
    assert len(r["folded"]) == 1, r
    fact = mem.store.get_note(r["folded"][0]["id"])
    assert fact.kind == "semantic" and mem.source_of(fact) == "Drawn during sleep"
    assert len(fact.links) >= 2 and all(mem.store.get_note(l.id).kind == "episodic" for l in fact.links)
    assert all(any(h["what"] == "folded during sleep" for h in mem.store.get_note(e.id).history) for e in eps)

    assert [(c["old"], c["new"]) for c in r["contradictions"]] == [(old.id, new.id)]
    o = mem.store.get_note(old.id)
    assert o.superseded_by == new.id and o.valid_until == new.created and mem.replaced_on(o) == new.created
    assert not mem.store.get_note(new.id).superseded_by

    # a second sleep reads nothing again: episodes are folded, the pair is checked
    llm2 = FakeLLM()
    r2 = asyncio.run(DeepSleep(mem).run(llm2, "m"))
    assert r2["folded"] == [] and r2["contradictions"] == [] and "FoldOut" not in llm2.calls


def test_deep_sleep_needs_a_model(mem):
    from brain.llm import DemoLLM
    r = asyncio.run(DeepSleep(mem).run(DemoLLM(0), "m"))
    assert r["skipped"] and r["calls"] == 0


def test_auto_sleep_waits_for_idle_and_runs_once_a_day(mem):
    busy = {"v": False}
    a = AutoSleep(mem, lambda: busy["v"], lambda: FakeLLM())
    now = time.time()
    a.last_activity = now - 10
    assert not a.due(now)                                # the user was just here
    a.last_activity = now - 31 * 60
    busy["v"] = True
    assert not a.due(now)                                # an import or answer is running
    busy["v"] = False
    assert a.due(now)
    asyncio.run(a.sleep_now(deep=False, auto=True))
    assert a.state()["auto"] is True and not a.due(time.time())
    assert a.due(time.time() + 25 * 3600)
