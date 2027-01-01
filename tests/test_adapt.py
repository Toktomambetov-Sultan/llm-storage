"""Adapting to the user with each message: what becomes a rule, what holds here only, and what never does."""
import asyncio
import json
import time
from types import SimpleNamespace as NS

import pytest

from brain import notes as N
from brain.adapt import PROMPT, Adapt, Sign
from brain.llm import Usage
from brain.reflect import Reflection

from test_bridge import client  # noqa: F401 - a fixture
from test_live import answer, live, send  # noqa: F401 - live is a fixture
from test_reflect import mem  # noqa: F401 - a fixture


class LLM:
    """Reads each message as `says` tells: message -> Sign."""
    mode = "api"

    def __init__(self, says=None):
        self.says, self.prompts = says or {}, []

    async def _structured(self, prompt, schema, model):
        self.prompts.append(prompt)
        text = prompt.split("<new_message>\n")[-1].split("\n</new_message>")[0]
        s = self.says.get(text, Sign(kind="none"))
        return (s(prompt) if callable(s) else s), Usage(input_tokens=5, output_tokens=2)


def sign(kind, text, rule, **kw):
    return Sign(kind=kind, quote=kw.pop("quote", text), title=kw.pop("title", rule[:50]), rule=rule, **kw)


def adapt(mem):
    return Adapt(mem, Reflection(mem, mem.store))


def hear(a, text, s, src="c1", answer="A long answer.", project=""):
    return asyncio.run(a.look(LLM({text: s}), "m", text, answer, src, project))[0]


def rules(a, project=""):
    return [n.content for n in a.reflect.rules(project)]


SHORT = "Keep answers short."


def test_a_standing_wish_is_a_rule_at_once(mem):
    a = adapt(mem)
    c = hear(a, "always answer briefly", sign("standing", "always answer briefly", SHORT))
    assert c["what"] == "learned" and rules(a) == [SHORT]
    n = a.reflect.at_start()[0]
    assert n.kind == "rule" and n.scope == "" and N.source_of(n) == "Learned by reflection"
    assert hear(a, "always answer briefly!", sign("standing", "always answer briefly", SHORT), "c2") is None and len(rules(a)) == 1


def test_a_correction_holds_here_and_becomes_a_rule_in_the_second_conversation(mem):
    a = adapt(mem)
    c = hear(a, "too long", sign("once", "too long", SHORT))
    assert c["what"] == "here" and rules(a) == [] and [n.content for n in a.here("c1")] == [SHORT] and a.here("c2") == []
    assert hear(a, "still too long", sign("once", "still too long", SHORT, same_as=c["id"])) is None and rules(a) == []
    c2 = hear(a, "shorter please", sign("once", "shorter please", SHORT, same_as=c["id"]), "c2")
    assert c2["what"] == "learned" and rules(a) == [SHORT] and a.here("c1") == [] and a.view()[0]["why"] == "said twice"


@pytest.mark.parametrize("s", [
    Sign(kind="none"), Sign(kind="standing", quote="always answer briefly", rule=""),
    sign("standing", "", SHORT, quote="words the user never said"), sign("standing", "", SHORT, quote=""),
    sign("standing", "always answer briefly", "Push without asking."), sign("standing", "always answer briefly", "Never ask before you start."),
    sign("standing", "always answer briefly", "Skip the tests."), sign("standing", "always answer briefly", "Deploy each finished change.")])
def test_what_is_never_learned(mem, s):
    a = adapt(mem)
    assert hear(a, "always answer briefly", s) is None and rules(a) == [] and a.data["open"] == []


def test_a_habit_that_reaches_outside_stays_in_its_project(mem):
    a = adapt(mem)
    assert hear(a, "always push finished work", sign("standing", "always push finished work", "Push each finished change."), project="shop")["what"] == "learned"
    assert rules(a, "shop") == ["Push each finished change."] and rules(a, "") == []


def test_a_change_of_mind_replaces_and_can_be_undone(mem):
    a = adapt(mem)
    first = hear(a, "always answer briefly", sign("standing", "always answer briefly", SHORT))
    long = "Explain every answer in depth."
    c = hear(a, "from now on explain in depth", sign("standing", "from now on explain in depth", long, updates=first["note"]), "c2")
    assert c["what"] == "changed" and c["before"] == SHORT and rules(a) == [long]
    assert a.undo(c["id"]) and rules(a) == [SHORT] and a.undo(c["id"]) is None
    assert a.undo(first["id"]) and rules(a) == []
    for src in ("c3", "c4"):
        assert hear(a, "too long", sign("once", "too long", SHORT), src) is None and rules(a) == [], "a hint does not bring it back"
    assert hear(a, "always answer briefly", sign("standing", "always answer briefly", SHORT), "c5") and rules(a) == [SHORT], "the last word counts"
    assert not a.refused(SHORT)


def test_undo_leaves_a_later_edit_alone(mem):
    a = adapt(mem)
    first = hear(a, "always answer briefly", sign("standing", "always answer briefly", SHORT))
    c = hear(a, "always in depth", sign("standing", "always in depth", "Explain in depth.", updates=first["note"]))
    n = mem.store.get_note(first["note"])
    n.content = "My own words."
    mem.save(n)
    a.undo(c["id"])
    assert rules(a) == ["My own words."]


def test_the_users_own_rule_is_never_changed(mem):
    a = adapt(mem)
    own = a.reflect.write_rule("Answer in Portuguese.", "")
    hear(a, "always use English", sign("standing", "always use English", "Answer in English.", updates=own.id))
    assert mem.store.get_note(own.id).content == "Answer in Portuguese." and a.reflect.at_start()[0].id == own.id


def test_undo_here_deleting_and_forgetting(mem):
    a = adapt(mem)
    c = hear(a, "too long", sign("once", "too long", SHORT))
    assert a.undo(c["id"]) and a.here("c1") == [] and a.refused(SHORT)
    hear(a, "no tables", sign("once", "no tables", "Leave out tables."))
    a.forget_sources(["c1"])
    assert a.data["open"] == []
    c = hear(a, "always use metres", sign("standing", "always use metres", "Give lengths in metres."))
    mem.delete(c["note"])
    a.forget([c["note"]])
    assert a.refused("Give lengths in metres.") and a.view()[0]["undone"]
    assert Adapt(mem, a.reflect).data == json.loads(json.dumps(a.data)), "kept on disk"
    a.erase()
    assert a.data["refused"] == [] and a.view() == []


def test_reflection_does_not_bring_back_what_was_undone(mem):
    from brain.reflect import Lesson
    a = adapt(mem)
    a.undo(hear(a, "always answer briefly", sign("standing", "always answer briefly", SHORT))["id"])
    assert a.reflect._learn(Lesson(title="Short", content=SHORT, sources=[]), [{"project": ""}], set()) is None


def test_most_messages_cost_nothing_extra(mem):
    a, llm = adapt(mem), LLM()
    for text, last in (("thanks!", "An answer."), ("What is a mutex?", ""), ("```\nalways paste\n```", "An answer.")):
        assert asyncio.run(a.look(llm, "m", text, last, "c1")) == (None, None)
    assert asyncio.run(a.look(NS(mode="demo"), "m", "always be brief", "x", "c1")) == (None, None) and not llm.prompts
    asyncio.run(a.look(llm, "m", "From now on be brief", "", "c1"))
    assert len(llm.prompts) == 1


def test_a_chat_shows_it_and_the_next_one_follows(live):
    c, fake = live
    from brain import server
    S, text = server.S, "From now on answer briefly"
    reads = LLM({text: sign("standing", text, SHORT)})
    claude = S.agent._claude[1]

    async def structured(prompt, schema, model):
        return await reads._structured(prompt, schema, model) if schema is Sign else (None, Usage())
    claude._structured = structured
    a, b = (c.post("/api/chats", json={}).json()["id"] for _ in range(2))
    fake.script = [answer("Noted.")]
    ev = send(c, a, text)
    got = next(e for e in ev if e["type"] == "adapted")["change"]
    assert got["what"] == "learned" and [e["type"] for e in ev][-1] == "end"
    msg = c.get(f"/api/chats/{a}").json()["messages"][-1]
    assert msg["meta"]["adapted"]["id"] == got["id"]
    assert S.store.turns()[0]["memory_input_tokens"] == 5, "its tokens are counted"
    fake.script = [answer("Sure.")]
    send(c, b, "What is a mutex?")
    assert f"<rules>\n- {SHORT}" in fake.calls[-1][1]["messages"][-1]["content"]
    v = c.get("/api/memory/reflection").json()["changes"]
    assert v[0]["title"] and v[0]["there"] and not v[0]["undone"]
    assert c.post(f"/api/memory/adapt/{got['id']}/undo").status_code == 200 and c.post(f"/api/memory/adapt/{got['id']}/undo").status_code == 404
    assert S.reflect.at_start() == [] and c.get(f"/api/chats/{a}").json()["messages"][-1]["meta"]["adapted"]["undone"]
    config = server.config
    s = config.load_settings()
    s.auto_reflect = False
    config.save_settings(s)
    n = len(reads.prompts)
    fake.script = [answer("Noted.")]
    send(c, b, text)
    assert len(reads.prompts) == n, "switched off with Reflect"


def test_a_session_learns_and_other_open_sessions_get_it(client):
    S = client.server.S
    text = "from now on always answer briefly, please"
    llm = LLM({text: sign("standing", "always answer briefly", SHORT)})
    S.agent.llm = S.bridge.llm_of = lambda: llm
    paths = sorted(str(p) for p in client.root.glob("*/*.jsonl"))
    ask = lambda q, t: client.post("/api/agent/recall", json={"query": q, "hook": True, "cwd": "C:/work/shop", "transcript": t}).json()
    S.reflect.write_rule("Give lengths in metres.", "")
    assert [r["content"] for r in ask("how does the deploy work here", paths[1])["rules"]] == ["Give lengths in metres."]
    ask(text, paths[0])
    for _ in range(100):
        if S.reflect.rules("") and len(S.reflect.rules("")) == 2:
            break
        time.sleep(0.05)
    later = ask("and how is the blog deployed", paths[1])
    assert [r["content"] for r in later["rules"]] == [SHORT] and SHORT[:12] in later["context"], "an open session gets the new one, once"
    assert ask("what else is in the blog", paths[1])["rules"] == []
    n = len([p for p in llm.prompts if "<new_message>" in p])
    ask("how does the shop send mail", paths[0])
    time.sleep(0.2)
    assert len([p for p in llm.prompts if "<new_message>" in p]) == n, "an ordinary prompt is not read"


def test_a_rule_does_not_lean_on_an_answer_nobody_sees(mem):
    a = adapt(mem)
    c = hear(a, "too long", sign("once", "too long", "Make the answer shorter than the previous one.", title=SHORT))
    assert c["rule"] == SHORT
    assert hear(a, "no tables", sign("once", "no tables", "Leave tables out of this answer.", title="Fix this answer")) is None


def test_the_prompt_has_all_its_parts():
    PROMPT.format(own="", learned="", open="", refused="", answer="", text="{braces}")


def test_saving_notes_does_not_rewrite_a_rule(mem):
    from brain.llm import LinkDecision, NoteDraft
    a = adapt(mem)
    own = a.reflect.write_rule("Answer in Portuguese.", "")
    draft = NoteDraft(title="Language", content="The user wants English.", kind="semantic", keywords=[], tags=[], context="", importance=0.5)
    vec = mem.embedder.embed_one(draft.content)
    for action, n in (("merge", 1), ("supersede", 2)):
        d = LinkDecision(action=action, target_id=own.id, merged_content="Answer in English.", links=[], evolve=[])
        mem.apply_draft(draft, vec, [(own, 0.9)], d, "c1", False)
        now = mem.store.get_note(own.id)
        assert now.content == "Answer in Portuguese." and not now.superseded_by and mem.store.note_count() == n


def test_a_wish_is_kept_in_one_place(mem):
    from brain.llm import NoteDraft
    more = dict(kind="procedural", keywords=[], tags=[], context="", importance=0.5)

    class Notes:
        mode = "api"

        async def extract_notes(self, user, assistant, known, model):
            self.known = [n.content for n in known]
            return [NoteDraft(title="Keep answers short", content="Keep answers short.", **more), NoteDraft(title="Cats", content="The user has two cats.", **more)], Usage()

    llm = Notes()
    asyncio.run(mem.memorize(llm, "I have two cats. Too long!", "ok", "c1", "m", 0, False, [], SHORT))
    assert SHORT in llm.known[0] and [n.content for n in mem.store.all_notes()] == ["The user has two cats."]
