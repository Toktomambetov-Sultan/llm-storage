"""What the hook adds over a whole session: nothing twice, not too much, in time, and marked when unchecked."""
import json
import time

import pytest

from brain import notes as N
from tests.test_bridge import FakeReranker, client  # noqa: F401

Q = "which chart deploys the shop with helm?"


@pytest.fixture
def shop(client):  # noqa: F811
    m = client.server.S.memory
    m.reranker = FakeReranker()
    for i in range(12):
        m.save(N.Note(id=N.new_id(), title=f"Helm chart {i}", content=f"The shop deploys helm chart number {i}. " + f"detail{i} " * 60,
                      origin={"app": "claude-code", "project": "shop"}, review="pending" if i % 2 else ""))
    yield client
    m.reranker = None


def ask(c, name="live.jsonl", hook=True, q=Q):
    path = c.root / "C--work-shop" / name
    return c.post("/api/agent/recall", json={"query": q, "cwd": "C:/work/shop", "hook": hook, "transcript": str(path)}).json()


def ids(r):
    return {n["id"] for n in r["notes"]}


def test_a_session_never_gets_the_same_note_twice(shop):
    first, second = ask(shop), ask(shop)          # the transcript file does not exist yet on the first prompt
    assert ids(first) and ids(second) and not ids(first) & ids(second)
    assert ids(ask(shop, "other.jsonl")) == ids(first), "another session starts fresh"
    assert ids(ask(shop, hook=False)) & ids(first), "a question asked on purpose gets the best notes again"


def test_a_compact_starts_over_but_talk_about_one_does_not(shop):
    f = shop.root / "C--work-shop" / "live.jsonl"
    f.write_text('{"type":"user"}\n', encoding="utf-8")
    first = ids(ask(shop))
    with f.open("a", encoding="utf-8") as h:
        h.write(json.dumps({"type": "user", "message": '"subtype":"compact_boundary"'}, separators=(",", ":")) + "\n")
    assert not ids(ask(shop)) & first
    with f.open("a", encoding="utf-8") as h:
        h.write('{"type":"system","subtype":"compact_boundary"}\n')
    assert ids(ask(shop)) == first


def test_a_changed_note_is_given_again_and_the_list_survives_a_restart(shop):
    first = ids(ask(shop))
    from brain.bridge import Given
    shop.server.S.bridge.given = Given()
    assert not ids(ask(shop)) & first
    n = shop.server.S.store.get_note(sorted(first)[0])
    n.content = "The shop stopped using helm chart zero."
    shop.server.S.memory.save(n)
    seen = set()
    for _ in range(4):
        seen |= ids(ask(shop))
    assert n.id in seen


def test_the_added_text_has_a_limit_and_marks_unreviewed_notes(shop):
    r = ask(shop)
    assert 1 <= len(r["notes"]) < 5 and len(r["context"]) < 2300
    lines = {x.split("**")[1]: x for x in r["context"].splitlines()[1:]}
    for n in r["notes"]:
        assert (", not reviewed)" in lines[n["title"]]) is (not n["reviewed"])
    assert {n["reviewed"] for n in r["notes"]} == {True, False}


def test_a_slow_reranker_gives_way_to_the_similarity(shop, monkeypatch):
    from brain import bridge
    from brain.rerank import Reranker

    class Slow:
        def rerank(self, q, texts):
            time.sleep(1.5)
            return [9.0] * len(texts)

    rr = Reranker(load=False)
    rr._m = Slow()
    shop.server.S.memory.reranker = rr
    monkeypatch.setattr(bridge, "RERANK_BUDGET", 0.1)
    monkeypatch.setattr(type(shop.server.S.embedder), "hook_threshold", property(lambda self: 0.0))
    t0 = time.time()
    assert ask(shop)["notes"] and time.time() - t0 < 1.2
