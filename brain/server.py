"""HTTP API and the web app.

  uv run python -m brain.server            # http://127.0.0.1:4800
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import time
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import config, intuition
from . import notes as N
from . import rerank
from .adapt import Adapt
from .evals import Evals, calls_estimate
from .importer import UPLOAD_MAX, Importer
from .agent import Agent
from .backup import Backup
from .bridge import Bridge
from .embed import Embedder
from .llm import LLMError
from .memory import MemorySystem
from .embed import ENGLISH_MODEL
from .check import Checker
from .playbook import Playbooks
from .practice import Practice
from .reflect import Reflection
from .repos import RepoIndex, parse_name
from .search import rpc as search_rpc
from .sleep import AutoSleep
from .store import Store

WEB = config.WEB_DIR
MAX_MESSAGE = 32000
STARTED = time.time()


class State:
    store: Store
    embedder: Embedder
    memory: MemorySystem
    agent: Agent


S = State()


def init_state(load_model: bool = True) -> None:
    config.ensure_dirs()
    S.store = Store(config.DB_PATH)
    S.embedder = Embedder(load_model=load_model)
    S.memory = MemorySystem(S.store, S.embedder, config.NOTES_DIR)
    if load_model:
        S.memory.reranker = rerank.Reranker()       # loads in the background; recall works without it meanwhile
    S.agent = Agent(S.store, S.memory)
    S.evals = Evals(S.embedder, S.agent.llm)
    S.importer = Importer(S.memory, S.store, S.agent.llm)
    S.bridge = Bridge(S.memory, S.importer)
    S.reflect = S.bridge.reflect = S.agent.reflect = Reflection(S.memory, S.store, S.importer)
    S.adapt = S.bridge.adapt = S.agent.adapt = Adapt(S.memory, S.reflect)
    S.practice = S.bridge.practice = Practice(S.memory, S.importer)
    S.practice.checker = Checker(S.memory, S.importer, S.practice.data.setdefault("checked", {}))
    S.bridge.llm_of = S.agent.llm
    # repositories keep the small English models: they are written in English, they hold many times more text,
    # and a change of model means reading and embedding all of them again
    code_ranker = rerank.Reranker(model=rerank.ENGLISH_MODEL) if load_model else None
    S.repos = RepoIndex(Embedder(load_model=load_model, model=ENGLISH_MODEL), lambda: code_ranker)
    S.agent.repos = S.repos
    S.backup = Backup(config.NOTES_DIR)
    S.playbooks = Playbooks(S.memory)
    S.sleep = AutoSleep(S.memory, lambda: S.importer.running() or bool(S.agent.running_chats()), S.agent.llm, S.backup, S.reflect, S.practice, S.playbooks)
    S.memory.sync()
    # once the real embedding model is ready, re-embed every note with it
    S.embedder.on_ready(lambda: S.memory.reembed_missing())


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not hasattr(S, "store"):
        init_state(load_model=os.environ.get("BRAIN_NO_MODEL") != "1")
    S.bridge.start()
    S.sleep.start()
    S.repos.start_loop()
    yield
    S.bridge.stop()
    S.sleep.stop()
    S.repos.stop()
    for cid in list(S.agent.turns):
        S.agent.stop(cid)
    S.evals.stop()
    S.importer.stop()


app = FastAPI(title="Brain memory", lifespan=lifespan)


def foreign(request: Request) -> str:
    """Why a request must be refused, or "". Any page open in the browser can send requests to this port, so
    only this app's own pages and local programs (which send no Origin) are served. The Host check stops a
    website that points its own name at 127.0.0.1. $BRAIN_ALLOWED_HOSTS adds host names, comma separated."""
    host = request.headers.get("host", "").lower()
    name = host.rsplit(":", 1)[0] if re.search(r":\d+$", host) else host
    extra = {h.strip().lower() for h in os.environ.get("BRAIN_ALLOWED_HOSTS", "").split(",") if h.strip()}
    if name not in {"127.0.0.1", "localhost", "[::1]"} | extra:
        return "Unknown host."
    origin = request.headers.get("origin")
    if origin is not None and origin.lower() not in (f"http://{host}", f"https://{host}"):
        return "Requests from other websites are not allowed."
    if request.url.path.startswith("/api") and request.headers.get("sec-fetch-site", "none") not in ("same-origin", "none"):
        return "Requests from other websites are not allowed."
    return ""


@app.middleware("http")
async def guard(request: Request, call_next):
    if why := foreign(request):
        return JSONResponse({"detail": why}, status_code=403)
    if request.method != "GET" and request.url.path.startswith("/api/") and not request.url.path.startswith("/api/agent"):
        sl = getattr(S, "sleep", None)
        if sl:
            sl.touch()                       # the user is doing something: don't sleep under them
    resp = await call_next(request)
    if request.url.path.startswith(("/api", "/ui")) or request.url.path in ("/", "/how"):
        resp.headers["Cache-Control"] = "no-store"
    return resp


def chat_or_404(cid: str) -> dict:
    c = S.store.get_chat(cid)
    if not c:
        raise HTTPException(404, "Chat not found")
    return c


def note_or_404(nid: str):
    if not N.ID_RE.match(nid):
        raise HTTPException(404, "Note not found")
    n = S.store.get_note(nid)
    if not n:
        raise HTTPException(404, "Note not found")
    return n


# ---------------- status & settings ----------------
@app.get("/api/status")
def status():
    s = config.load_settings()
    return {
        "mode": S.agent.mode(), "has_key": bool(config.api_key()), "key_source": config.key_source(),
        "backend": s.backend, "subscription": S.agent.sub.refresh().to_dict(),
        "force_demo": s.force_demo, "embedder": S.embedder.name, "embedder_status": S.embedder.status,
        "reranker": getattr(S.memory.reranker, "status", "off"),
        "notes": S.store.note_count(), "chats": len(S.store.list_chats()), "running": S.agent.running_chats(),
        "answer_model": s.answer_model, "memory_model": s.memory_model, "notes_dir": str(config.NOTES_DIR),
        "uptime": int(time.time() - STARTED),
    }


@app.get("/api/settings")
def get_settings():
    s = config.load_settings()
    return {"settings": asdict(s), "has_key": bool(config.api_key()), "key_source": config.key_source(),
            "mode": S.agent.mode(), "subscription": S.agent.sub.refresh().to_dict(), "backends": config.BACKENDS,
            "answer_models": config.ANSWER_MODELS, "memory_models": config.MEMORY_MODELS, "efforts": config.EFFORTS}


class SettingsIn(BaseModel):
    settings: dict | None = None
    api_key: str | None = None        # "" removes the saved key


@app.put("/api/settings")
def put_settings(body: SettingsIn):
    s = config.load_settings()
    if body.settings is not None:
        merged = {**asdict(s), **body.settings}
        s = config.save_settings(config.Settings.from_dict(merged))
    if body.api_key is not None:
        k = body.api_key.strip()
        if k and (not k.startswith("sk-ant-") or len(k) < 20 or any(c.isspace() for c in k)):
            raise HTTPException(400, "That doesn't look like an Anthropic API key (it starts with sk-ant-).")
        config.save_api_key(k)
    return get_settings()


# ---------------- chats ----------------
class ChatIn(BaseModel):
    title: str | None = None
    memory_on: bool | None = None
    pinned: bool | None = None
    model: str | None = None


@app.get("/api/chats")
def list_chats():
    running = S.agent.running_chats()
    out = S.store.list_chats()
    for c in out:
        c["running"] = running.get(c["id"], "")
    return out


@app.post("/api/chats")
def create_chat(body: ChatIn | None = None):
    body = body or ChatIn()
    title = (body.title or "New chat").strip()[:120] or "New chat"
    if body.model and body.model not in {m["id"] for m in config.ANSWER_MODELS}:
        raise HTTPException(400, "Unknown model.")
    c = S.store.create_chat(title, True if body.memory_on is None else body.memory_on)
    extra = {k: v for k, v in (("model", body.model), ("pinned", body.pinned)) if v}
    return S.store.update_chat(c["id"], **extra) if extra else c


@app.get("/api/chats/{cid}")
def get_chat(cid: str):
    c = chat_or_404(cid)
    c["running"] = S.agent.running_chats().get(cid, "")
    return {"chat": c, "messages": S.store.messages(cid)}


@app.patch("/api/chats/{cid}")
def patch_chat(cid: str, body: ChatIn):
    chat_or_404(cid)
    kw = body.model_dump(exclude_none=True)
    if "title" in kw:
        kw["title"] = kw["title"].strip()[:120]
        if not kw["title"]:
            raise HTTPException(400, "The title can't be empty.")
    if "model" in kw and kw["model"] and kw["model"] not in {m["id"] for m in config.ANSWER_MODELS}:
        raise HTTPException(400, "Unknown model.")
    return S.store.update_chat(cid, **kw)


@app.delete("/api/chats/{cid}")
def delete_chat(cid: str):
    chat_or_404(cid)
    S.agent.forget_chat(cid)
    S.store.delete_chat(cid)
    S.reflect.forget_sources([cid])
    S.adapt.forget_sources([cid])
    S.practice.forget_sources([cid])
    return {"ok": True}


@app.get("/api/chats/{cid}/export")
def export_chat(cid: str):
    c = chat_or_404(cid)
    lines = [f"# {c['title']}", ""]
    for m in S.store.messages(cid):
        who = "You" if m["role"] == "user" else "Assistant"
        lines += [f"**{who}** · {time.strftime('%Y-%m-%d %H:%M', time.localtime(m['created']))}", "", m["content"], ""]
    return PlainTextResponse("\n".join(lines), media_type="text/markdown; charset=utf-8")


class SendIn(BaseModel):
    text: str = ""
    edit_of: str | None = None       # resend from this user message, with new text
    regenerate: bool = False         # answer the last user message again


def sse(ev: dict) -> str:
    return f"data: {json.dumps(ev, default=str)}\n\n"


async def stream_queue(request: Request, cid: str, q: asyncio.Queue):
    try:
        yield sse({"type": "hello", "chat_id": cid})
        while True:
            try:
                ev = await asyncio.wait_for(q.get(), timeout=15)
            except asyncio.TimeoutError:
                if await request.is_disconnected():
                    break
                yield ": ping\n\n"
                continue
            if ev is None:
                break
            yield sse(ev)
            if ev.get("type") == "end":
                break
    finally:
        S.agent.unsubscribe(cid, q)


@app.post("/api/chats/{cid}/send")
async def send(cid: str, body: SendIn, request: Request):
    chat_or_404(cid)
    if S.agent.busy(cid):
        raise HTTPException(409, "This chat is still answering. Stop it or wait.")
    text = body.text
    msgs = S.store.messages(cid)
    if body.regenerate:
        users = [m for m in msgs if m["role"] == "user"]
        if not users:
            raise HTTPException(400, "Nothing to regenerate.")
        last = users[-1]
        text = last["content"]
        S.store.delete_messages_from(cid, last["id"])
    elif body.edit_of:
        m = S.store.get_message(body.edit_of)
        if not m or m["chat_id"] != cid or m["role"] != "user":
            raise HTTPException(404, "Message not found")
        S.store.delete_messages_from(cid, m["id"])
    if not text.strip():
        raise HTTPException(400, "The message is empty.")
    if len(text) > MAX_MESSAGE:
        raise HTTPException(413, f"The message is too long ({len(text):,} characters; the limit is {MAX_MESSAGE:,}).")
    try:
        if at := request.scope.get("server"):
            S.agent.base = f"http://127.0.0.1:{at[1]}"
        S.agent.start(cid, text)
    except RuntimeError:
        raise HTTPException(409, "This chat is still answering. Stop it or wait.")
    q = S.agent.subscribe(cid)
    return StreamingResponse(stream_queue(request, cid, q), media_type="text/event-stream",
                             headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})


@app.get("/api/chats/{cid}/stream")
async def resubscribe(cid: str, request: Request):
    chat_or_404(cid)
    q = S.agent.subscribe(cid)
    if q is None:
        q = asyncio.Queue()
        q.put_nowait({"type": "end", "chat_id": cid, "idle": True})
    return StreamingResponse(stream_queue(request, cid, q), media_type="text/event-stream",
                             headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})


@app.post("/api/chats/{cid}/stop")
def stop(cid: str):
    chat_or_404(cid)
    return {"stopped": S.agent.stop(cid)}


@app.delete("/api/chats/{cid}/messages/{mid}")
def delete_message(cid: str, mid: str):
    chat_or_404(cid)
    if S.agent.busy(cid):
        raise HTTPException(409, "Wait for the answer to finish.")
    n = S.store.delete_messages_from(cid, mid)
    if not n:
        raise HTTPException(404, "Message not found")
    return {"deleted": n}


# ---------------- memory ----------------
@app.get("/api/memory/notes")
def list_notes(q: str = "", kind: str = "", sort: str = "recent", include_superseded: bool = True, limit: int = 60, offset: int = 0):
    """One page of notes. total: all there are; matched: how many fit the search and filters."""
    hl = config.load_settings().half_life_days
    notes, matched = S.memory.list_notes(hl, q[:500], kind, sort, include_superseded, min(max(limit, 1), 500), max(offset, 0))
    return {"notes": [S.memory.note_view(n, hl) for n in notes], "matched": matched, "total": S.store.note_count()}


@app.get("/api/memory/notes/{nid}")
def get_note(nid: str):
    s = config.load_settings()
    n = note_or_404(nid)
    v = S.memory.note_view(n, s.half_life_days)
    back = S.store.q("SELECT src, why FROM links WHERE dst=?", (nid,))
    titles = S.store.titles({l["id"] for l in v["links"]} | {r["src"] for r in back})
    v["links"] = [{**l, "title": titles.get(l["id"], "(deleted)")} for l in v["links"]]
    mine = {l["id"] for l in v["links"]}
    v["backlinks"] = [{"id": r["src"], "why": r["why"], "title": titles.get(r["src"], "")} for r in back if r["src"] not in mine]
    try:
        v["markdown"] = N.note_path(config.NOTES_DIR, nid).read_text(encoding="utf-8")
    except FileNotFoundError:
        v["markdown"] = N.to_markdown(n)
    return v


class NoteIn(BaseModel):
    content: str | None = None
    title: str | None = None
    kind: str | None = None
    tags: list[str] | None = None
    keywords: list[str] | None = None
    context: str | None = None
    cwd: str | None = None             # saved by an agent (MCP): the folder it works in names the project
    cues: list[str] | None = None      # situations in which it matters
    scope: str | None = None           # rules: the project it holds in, "" everywhere
    outcome: str | None = None         # decisions: how it turned out


@app.post("/api/memory/notes")
async def add_note(body: NoteIn):
    text = (body.content or "").strip()
    if not text:
        raise HTTPException(400, "The note is empty.")
    if len(text) > 8000:
        raise HTTPException(413, "A note can be at most 8,000 characters.")
    if body.kind == "rule":
        raise HTTPException(400, "Only the user makes rules, on the Memory page or with `brain rule`.")
    s = config.load_settings()
    try:
        origin = None
        if body.cwd:
            from .importer import project_name
            origin = {"app": "claude-code", "project": project_name(body.cwd), "via": "mcp", "date": N.now_iso()}
        events, _ = await S.memory.add_manual(S.agent.llm(), text, s.memory_model, s.link_k, s.evolution, body.kind, origin)
    except LLMError as e:
        raise HTTPException(502, str(e))
    return {"events": events}


class RuleIn(BaseModel):
    content: str
    project: str = ""                  # "": everywhere


@app.post("/api/memory/rules")
def add_rule(body: RuleIn):
    """A rule in the user's own words: kept as written, no model reads it."""
    text = " ".join(body.content.split())
    if not text:
        raise HTTPException(400, "The rule is empty.")
    if len(text) > 1000:
        raise HTTPException(413, "A rule can be at most 1,000 characters.")
    return get_note(S.reflect.write_rule(text, body.project.strip()[:120]).id)


@app.patch("/api/memory/notes/{nid}")
def edit_note(nid: str, body: NoteIn):
    n = note_or_404(nid)
    if body.content is not None:
        if not body.content.strip():
            raise HTTPException(400, "The note can't be empty.")
        n.history.append({"at": N.now_iso(), "what": "edited by hand", "before": n.content})
        n.content, n.doubt = body.content.strip()[:8000], ""
    if body.title is not None:
        n.title = body.title.strip()[:120] or n.title
    if body.kind is not None:
        if body.kind not in N.KINDS:
            raise HTTPException(400, "Unknown kind.")
        n.kind = body.kind
    if body.tags is not None:
        n.tags = [t.strip()[:40] for t in body.tags if t.strip()][:8]
    if body.keywords is not None:
        n.keywords = [t.strip()[:40] for t in body.keywords if t.strip()][:12]
    if body.context is not None:
        n.context = body.context.strip()[:500]
    if body.cues is not None:
        n.cues = N.clean_cues(body.cues)
    if body.scope is not None:
        n.scope = body.scope.strip()[:120]
    if n.kind != "rule":
        n.scope = ""
    if body.outcome is not None:
        n.outcome = body.outcome.strip()[:200]
    S.memory.save(n)
    return get_note(nid)


@app.delete("/api/memory/notes/{nid}")
def delete_note(nid: str):
    note_or_404(nid)
    S.memory.delete(nid)
    return {"ok": True, **forget_backup([nid])}


def forget_backup(ids: list[str]) -> dict:
    """The user deleted these notes: take them out of the backup's history as well, and say so if that failed."""
    S.reflect.forget(ids)
    S.adapt.forget(ids)
    S.practice.forget(ids)
    try:
        S.backup.forget(ids)
        return {}
    except Exception as e:  # noqa: BLE001 - the notes themselves are gone already
        return {"warning": f"Deleted, but the backup still has it: {str(e)[:200]}"}


@app.get("/api/memory/backup")
def backup_status():
    return S.backup.status()


@app.post("/api/memory/backup")
def backup_now():
    r = S.backup.save("Saved by hand")
    if r.get("error"):
        raise HTTPException(500, f"The backup failed: {r['error']}")
    return {**r, **S.backup.status()}


class RestoreIn(BaseModel):
    id: str
    commit: str = ""


@app.post("/api/memory/backup/restore")
def backup_restore(body: RestoreIn):
    try:
        commit = S.backup.restore(body.id, body.commit)
    except ValueError as e:
        raise HTTPException(400, str(e))
    S.memory.save(N.read_note(config.NOTES_DIR, body.id))
    return {"commit": commit, "note": get_note(body.id)}


@app.get("/api/memory/sleep")
def sleep_state():
    return S.sleep.state()


@app.get("/api/memory/graph")
def graph(limit: int = 1500, source: str = "", around: str = ""):
    if around:
        note_or_404(around)
    return S.memory.graph(config.load_settings().half_life_days, min(max(limit, 1), 5000), source, around)


class SearchIn(BaseModel):
    q: str


@app.post("/api/memory/search")
def search(body: SearchIn):
    s = config.load_settings()
    t0 = time.perf_counter()
    res = S.memory.recall(body.q[:2000], s.recall_k, s.hops, s.half_life_days, reinforce=False)
    res += S.memory.fitting(intuition.parts(body.q[:2000]), "", {r.note.id for r in res})
    return {"items": [r.to_dict() for r in res], "ms": int((time.perf_counter() - t0) * 1000)}


class SleepIn(BaseModel):
    deep: bool = False                 # also fold episodes into facts and catch contradictions (model calls)


@app.post("/api/memory/consolidate")
async def consolidate(body: SleepIn | None = None):
    try:
        return await S.sleep.sleep_now(deep=bool(body and body.deep))
    except LLMError as e:
        raise HTTPException(502, str(e))
    except OSError as e:
        raise HTTPException(503, f"Sleep stopped: a note file couldn't be written ({e.strerror or e}). "
                                 "Something may have it open; try again in a moment.") from None


@app.get("/api/memory/reflection")
def reflection():
    """What Brain learned from looking back: rules, questions it could not answer, and the journal."""
    return {**S.reflect.view(), "changes": S.adapt.view()}


@app.post("/api/memory/adapt/{cid}/undo")
def undo_adapt(cid: str):
    """Take back something Brain learned from a message. It comes back only if the user asks for it."""
    r = S.adapt.undo(cid)
    if not r:
        raise HTTPException(404, "There is nothing to undo here.")
    for m in S.store.q("SELECT id, meta FROM messages WHERE meta LIKE ?", (f'%"id": "{cid}"%',)):     # the reply it was shown under
        if (a := json.loads(m["meta"]).get("adapted")) and a["id"] == cid:
            S.store.update_message(m["id"], meta={"adapted": {**a, "undone": True}})
    return r


@app.post("/api/memory/reflect")
async def reflect_now():
    if S.reflect.running:
        raise HTTPException(409, "A reflection is running already.")
    r = await S.reflect.run(S.agent.llm(), config.load_settings().memory_model)
    if r.get("error") and not r["read"]:
        raise HTTPException(502, r["error"])
    return r


@app.get("/api/memory/practice")
def practice():
    """How practice went, today's model calls, and the notes the code speaks against."""
    return S.practice.view()


@app.post("/api/memory/practice")
async def practise_now():
    if S.practice.running:
        raise HTTPException(409, "Practice is running already.")
    r = await S.practice.run(S.agent.llm(), config.load_settings().memory_model)
    if r.get("error") and not (r["read"] or r["checked"] or r["learned"]):
        raise HTTPException(502, r["error"])
    return r


@app.get("/api/memory/playbooks")
def playbooks():
    """How we build things: the notes, and when they were last written."""
    return S.playbooks.view()


@app.post("/api/memory/playbooks")
async def write_playbooks():
    if S.playbooks.running:
        raise HTTPException(409, "This is running already.")
    try:
        return await S.playbooks.run(S.agent.llm(), config.load_settings().memory_model)
    except LLMError as e:
        raise HTTPException(502, str(e))


@app.post("/api/memory/notes/{nid}/confirm")
def confirm_note(nid: str):
    """The user says a doubted note is still true."""
    note_or_404(nid)
    S.practice.checker.confirm(nid)
    S.practice._save()
    return get_note(nid)


@app.delete("/api/memory/reflection/gaps/{gid}")
def drop_gap(gid: str):
    if not S.reflect.drop_gap(gid):
        raise HTTPException(404, "That question is gone already.")
    return {"ok": True}


@app.post("/api/memory/reindex")
def reindex():
    return S.memory.reindex()


@app.post("/api/memory/reset")
def reset_memory():
    if S.agent.running_chats():
        raise HTTPException(409, "A chat is still running. Wait for it to finish.")
    if S.importer.running():
        raise HTTPException(409, "An import is running. Stop it first.")
    S.memory.reset()
    S.backup.erase()
    S.reflect.erase()
    S.adapt.erase()
    S.practice.erase()
    S.importer.state = {"conversations": {}}      # nothing imported is left, so all of it can come back
    S.importer._save_state()
    return {"ok": True}


# ---------------- import past conversations ----------------
class ImportIn(BaseModel):
    keys: list[str] | None = None       # conversations to import; None = everything not yet imported


@app.get("/api/import")
async def import_status():
    src = await asyncio.to_thread(S.importer.sources)
    return {"sources": src, "job": S.importer.status(), "running": S.importer.running(), "mode": S.agent.mode()}


@app.post("/api/import/estimate")
async def import_estimate(body: ImportIn):
    plan = await asyncio.to_thread(S.importer.plan, body.keys)
    return S.importer.estimate(plan)


@app.post("/api/import/start")
async def import_start(body: ImportIn):
    if S.importer.running():
        raise HTTPException(409, "An import is already running.")
    await asyncio.to_thread(S.importer.scan)      # warm the cache off the event loop
    return S.importer.start(body.keys)


@app.post("/api/import/stop")
def import_stop():
    return {"stopped": S.importer.stop()}


@app.post("/api/import/forget")
def import_forget(body: ImportIn):
    try:
        keys = body.keys if body.keys is not None else list(S.importer.state["conversations"])
        r = S.importer.forget(body.keys)
        S.reflect.forget_sources(keys)
        S.adapt.forget_sources(keys)
        S.practice.forget_sources(keys)
        return {**r, **forget_backup(r.pop("ids"))}
    except RuntimeError:
        raise HTTPException(409, "Stop the import first.") from None


@app.post("/api/import/upload")
async def import_upload(request: Request, name: str = "export.zip"):
    S.importer.dir.mkdir(parents=True, exist_ok=True)
    tmp = S.importer.dir / f"upload-{os.getpid()}-{time.time_ns()}.part"
    size = 0
    try:
        with tmp.open("wb") as f:
            async for chunk in request.stream():
                size += len(chunk)
                if size > UPLOAD_MAX:
                    raise HTTPException(413, "That file is too big (over 512 MB).")
                f.write(chunk)
        if size == 0:
            raise HTTPException(400, "The file is empty.")
        try:
            return await asyncio.to_thread(S.importer.add_upload, name, tmp)
        except ValueError as e:
            raise HTTPException(400, str(e)) from None
    finally:
        tmp.unlink(missing_ok=True)


@app.delete("/api/import/uploads/{name}")
def import_remove_upload(name: str):
    if not S.importer.remove_upload(name):
        raise HTTPException(404, "No such upload.")
    return {"ok": True}


# ---------------- metrics ----------------
# ---------------- benchmark ----------------
# ---------------- other agents (the Claude Code hook, the brain CLI) ----------------
class RecallIn(BaseModel):
    query: str
    cwd: str = ""
    k: int = 5
    min_score: float | None = None
    hook: bool = False                 # from the hook: honours the "agent_recall" switch
    transcript: str = ""               # the hook's session transcript: lets Brain check later whether the notes were used


@app.get("/api/agent")
def agent_status():
    return {"ok": True, "notes": S.store.note_count(), "mode": S.agent.mode(), **S.bridge.status()}


@app.post("/api/agent/recall")
def agent_recall(body: RecallIn):
    if body.hook and not config.load_settings().agent_recall:
        return {"project": "", "notes": [], "context": "", "off": True}
    t0 = time.perf_counter()
    kw = {} if body.min_score is None else {"min_score": body.min_score}
    tr = ""
    if body.hook and body.transcript:
        try:
            tr = str(S.bridge.transcript(body.transcript, must_exist=False))     # the first prompt comes before the file
        except ValueError:
            tr = ""
    out = S.bridge.recall(body.query, body.cwd, body.k, strict=body.hook, transcript=tr, **kw)
    out["ms"] = int((time.perf_counter() - t0) * 1000)
    return out


@app.api_route("/api/agent/tools/{token}", methods=["GET", "POST", "DELETE"])
async def agent_tools(token: str, request: Request):
    """The search tool of a running answer, as an MCP server for the Claude Code process that writes it (search.py)."""
    search = S.agent.searches.get(token)
    if not search:
        raise HTTPException(404, "No such answer.")
    if request.method != "POST":
        return Response(status_code=405)                # no stream of its own, and no session to end
    try:
        msg = await request.json()
    except ValueError:
        raise HTTPException(400, "Not JSON.") from None
    out = await search_rpc(search, msg)
    return JSONResponse(out) if out else Response(status_code=202)


class ActIn(BaseModel):
    tool: str
    path: str = ""
    command: str = ""
    cwd: str = ""
    transcript: str = ""
    agent: str = ""                    # a subagent has a context of its own


@app.post("/api/agent/act")
def agent_act(body: ActIn):
    """The hook: a session started some kind of work. The notes that matter in it, once per kind and session."""
    if not config.load_settings().agent_recall:
        return {"notes": [], "context": "", "off": True}
    try:
        tr = str(S.bridge.transcript(body.transcript, must_exist=False))
    except ValueError:
        return {"notes": [], "context": ""}
    return S.bridge.act(body.tool, body.path, body.command, body.cwd, tr, body.agent[:80])


class LearnIn(BaseModel):
    transcript: str
    final: bool = False                # the session ended: learn it without waiting
    session: str = ""


@app.post("/api/agent/learn")
def agent_learn(body: LearnIn):
    try:
        return S.bridge.queue(body.transcript, body.final, body.session)
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.post("/api/agent/learn/run")
async def agent_learn_run():
    """Learn every queued session that is due now (the background loop does this every 30 s)."""
    job = S.bridge.tick()
    return {"started": bool(job), "job": job, **S.bridge.status()}


@app.post("/api/agent/trouble/sync")
async def agent_trouble_sync():
    """Read the approved troubleshooting cases into notes now (the loop does it every 10 minutes)."""
    return await asyncio.to_thread(S.bridge.sync_trouble)


# ---------------- GitHub repositories ----------------
class RepoIn(BaseModel):
    repo: str = ""                     # a GitHub link or owner/name; empty on sync: every repository


class RepoSearchIn(BaseModel):
    query: str
    repo: str = ""
    kind: str = ""                     # code, branch-code, branch, pr, issue, commit, release, wiki (comma separated); empty: all
    k: int = 8


@app.get("/api/repos")
def list_repos():
    return {"repos": S.repos.list(), "running": S.repos.running(), "job": S.repos.job}


@app.post("/api/repos")
async def add_repo(body: RepoIn):
    """Start reading a repository (or read what changed in one that is here)."""
    try:
        name = parse_name(body.repo)
    except ValueError as e:
        raise HTTPException(400, str(e))
    if S.repos.running():
        raise HTTPException(409, "A repository is being read already. Wait for it to finish.")
    return {"job": S.repos.start([name])}


@app.post("/api/repos/sync")
async def sync_repos():
    if S.repos.running():
        raise HTTPException(409, "A repository is being read already. Wait for it to finish.")
    names = [r["name"] for r in S.repos.list()]
    if not names:
        raise HTTPException(400, "No repositories yet.")
    return {"job": S.repos.start(names)}


@app.post("/api/repos/search")
def search_repos(body: RepoSearchIn):
    t0 = time.perf_counter()
    hits = S.repos.search(body.query, body.repo, body.kind, max(1, min(body.k, 20)))
    return {"hits": hits, "ms": int((time.perf_counter() - t0) * 1000)}


@app.get("/api/repos/read")
def read_repo(ref: str, repo: str = "", offset: int = 0, limit: int = 30_000):
    try:
        return S.repos.read(ref, repo, offset, limit)
    except ValueError as e:
        raise HTTPException(404, str(e))


@app.delete("/api/repos/{owner}/{name}")
def remove_repo(owner: str, name: str):
    if S.repos.running():
        raise HTTPException(409, "A repository is being read. Wait for it to finish.")
    if not S.repos.remove(f"{owner}/{name}"):
        raise HTTPException(404, "That repository is not here.")
    return {"ok": True}


@app.get("/api/evals")
def list_evals():
    from .evals import SUITES
    from . import benchmarks
    return {"runs": S.evals.list(), "running": S.evals.running(), "estimate": calls_estimate(), "mode": S.agent.mode(),
            "notes": S.store.note_count(), "estimates": {k: calls_estimate(k) for k in SUITES},
            "own_questions": len(benchmarks.own_questions())}


class EvalIn(BaseModel):
    background: bool = False      # run among a copy of the user's real memories
    suite: str = "builtin"        # builtin | longmemeval | own


@app.post("/api/evals")
async def start_eval(body: EvalIn | None = None):
    if S.evals.running():
        raise HTTPException(409, "A benchmark is already running.")
    try:
        return S.evals.start(background=bool(body and body.background), suite=(body.suite if body else "builtin"))
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.post("/api/evals/stop")
def stop_eval():
    return {"ok": S.evals.stop()}


@app.get("/api/evals/{rid}")
def get_eval(rid: str):
    d = S.evals.get(rid)
    if not d:
        raise HTTPException(404, "No such benchmark run.")
    return d


@app.delete("/api/evals/{rid}")
def delete_eval(rid: str):
    if S.evals.get(rid) is None:
        raise HTTPException(404, "No such benchmark run.")
    if not S.evals.delete(rid):
        raise HTTPException(409, "Stop the run before deleting it.")
    return {"ok": True}


@app.get("/api/metrics")
def metrics():
    turns = S.store.turns(1000)

    def agg(rows):
        n = len(rows)
        if not n:
            return {"turns": 0}
        avg = lambda k: sum((r[k] or 0) for r in rows) / n  # noqa: E731
        firsts = [r["first_token_ms"] for r in rows if r["first_token_ms"]]
        return {"turns": n, "avg_latency_ms": avg("latency_ms"),
                "avg_first_token_ms": sum(firsts) / len(firsts) if firsts else None,
                "avg_context_tokens": avg("context_tokens"), "avg_full_history_tokens": avg("full_history_tokens"),
                "avg_input_tokens": avg("input_tokens"), "avg_output_tokens": avg("output_tokens"),
                "avg_cache_read_tokens": avg("cache_read_tokens"), "avg_cache_write_tokens": avg("cache_write_tokens"),
                "avg_recalled": avg("recalled"), "notes_written": sum(r["notes_written"] or 0 for r in rows),
                "memory_tokens": sum((r["memory_input_tokens"] or 0) + (r["memory_output_tokens"] or 0) for r in rows),
                "cost": sum(r["cost"] or 0 for r in rows), "errors": sum(1 for r in rows if r["error"]),
                "stopped": sum(r["stopped"] or 0 for r in rows), "avg_recall_ms": avg("recall_ms"),
                "avg_memorize_ms": avg("memorize_ms")}

    return {"all": agg(turns), "memory_on": agg([t for t in turns if t["memory_on"]]),
            "memory_off": agg([t for t in turns if not t["memory_on"]]), "turns": turns[:200],
            "notes": S.store.note_count(), "links": S.store.q("SELECT count(*) n FROM links")[0]["n"] // 2}


@app.delete("/api/metrics")
def clear_metrics():
    S.store.clear_turns()
    return {"ok": True}


# ---------------- web ----------------
@app.get("/")
def index():
    return FileResponse(WEB / "index.html")


@app.get("/how")
def how():
    return FileResponse(WEB / "how.html")


app.mount("/ui", StaticFiles(directory=WEB), name="ui")


@app.exception_handler(404)
async def not_found(request: Request, exc):
    detail = getattr(exc, "detail", "Not found")
    return JSONResponse({"detail": detail}, status_code=404)


def main():
    import uvicorn

    port = int(os.environ.get("BRAIN_PORT", "4800"))
    uvicorn.run("brain.server:app", host="127.0.0.1", port=port, log_level="info")


if __name__ == "__main__":
    main()
