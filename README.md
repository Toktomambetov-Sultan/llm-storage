# Brain: a chat with human-like memory

An experiment in giving a chat agent **short-term** and **long-term** memory, following the
[A-MEM](https://arxiv.org/abs/2502.12110) approach. Brain does not keep the whole conversation
in context. It keeps the last few messages, recalls related notes from long-term memory, and
answers from those.

- **Long-term memory is plain files.** Every memory is a markdown note with YAML frontmatter
  and `[[wikilinks]]` to related notes, in `data/memory/notes/`. A SQLite index
  (`data/brain.db`) adds full-text search, embeddings and the link graph. It can be rebuilt
  from the files at any time.
- **Writing (A-MEM):** after each exchange the memory model extracts atomic notes (keywords,
  tags, context, kind). It compares each one with its nearest neighbours and decides: add,
  merge, supersede (the fact changed) or skip. It also chooses links, and can *evolve* linked
  notes by updating their context and tags.
- **Recall:** search by meaning (embeddings) and by exact words (FTS5), fuse the rankings,
  spread activation along links (like one thought leading to another), and weight by strength.
- **Forgetting and sleep:** strength fades with a forgetting curve and grows each time a note
  is recalled. "Sleep" merges duplicates, links close notes and lists faded ones.
- **Metrics:** every turn records the tokens sent, the size the whole conversation would have
  been, latency, cost, and what was recalled and written. Compare memory-on chats with
  memory-off chats (the baseline) on the Metrics page.

## Run it

Requires Python 3.13 and [uv](https://docs.astral.sh/uv/).

```sh
uv sync
uv run python -m brain.server        # http://127.0.0.1:4800
```

Open http://127.0.0.1:4800 for the app and http://127.0.0.1:4800/how for the animated
explainer of how the memory works.

**Connecting Claude.** The app can reach Claude in two ways, chosen in **Settings → Use Claude through**
(Automatic picks the first one that is available, in this order):

1. **API key**: add an Anthropic API key in Settings (saved locally in `data/secrets.json`) or set
   `ANTHROPIC_API_KEY`. Billed per token; the Metrics page shows the cost.
2. **Your Claude subscription**: if [Claude Code](https://code.claude.com) is installed and signed in
   with a Claude account (`claude`, then log in), the app runs it headless (`claude -p`) for every
   reply and memory operation. There is no per-token bill; replies count against your plan's usage
   limits. Each run is isolated: no tools, no settings, hooks, plugins or MCP servers, no saved
   session, and an empty working folder.

With neither, the app runs in **demo mode**: an offline rule-based engine stands in for the language
model, so you can try the whole interface for free.

Models (changeable in Settings): answers use `claude-opus-5-6`, and memory operations use
`claude-haiku-5-5`. Embeddings run locally (`all-MiniLM-L6-v2` via fastembed, downloaded on
first start; a hashing embedder is used until it is ready).

Environment variables:

| Variable | Default | Meaning |
|---|---|---|
| `BRAIN_PORT` | `4800` | Port to listen on (always `127.0.0.1`) |
| `BRAIN_DATA` | `./data` | Folder for notes, index, chats, settings and the saved key |
| `ANTHROPIC_API_KEY` | | API key (takes precedence over the saved one) |
| `BRAIN_NO_MODEL` | | `1` skips loading the embedding model (hashing embedder only) |
| `BRAIN_DEMO_DELAY` | `0.012` | Seconds per word when demo mode streams a reply |
| `BRAIN_CLAUDE_BIN` | | Path to the Claude Code executable (default: found on `PATH`; on Windows the `claude.exe` behind the npm shim) |
| `BRAIN_CLAUDE_PROJECTS` | `~/.claude/projects` | Where the Import page looks for Claude Code sessions |

## The app

- **Chat**: streamed replies with a thought-process summary, stop (button or Esc), edit and
  resend, regenerate, per-chat model, memory on/off switch, markdown export, pin, rename and
  drafts. Turns keep running on the server: switch chats or reload and the reply re-attaches.
- **Memory inspector** (beside the chat): what was recalled and why (by meaning, by words or
  through links), what stayed in short-term memory, the context saved, and the notes written.
- **Memory**: browse, search, filter and sort notes; open, edit or delete one (its backlinks
  are cleaned up); add a memory by hand; test recall; run sleep; reindex from files; erase.
- **Knowledge graph**: force-directed graph of notes and links. The notes recalled last are
  highlighted.
- **Metrics**: memory on vs off, context vs whole chat, latency, cost, and per-turn details,
  with a chart and a table view.
- **Benchmark** (on the Metrics page): a scripted user states 16 things over 4 sessions, then
  13 questions (single-hop, multi-hop, an updated fact, a preference, and one never told) are
  asked *with memory* (each question in a new chat, so only recall can answer) and *with the
  whole conversation* sent instead. Answers are scored by keyword rules, and the run also
  reports whether the needed note was recalled, so retrieval and answering can be told apart.
  It uses a separate, temporary memory. In demo mode it is instant and checks the pipeline; in
  live mode it makes about 60 answer calls and 70 memory calls (memory calls use the cheap memory model).

- **Import**: turns past conversations with Claude into memories (see below).

## Importing past conversations

The Import page reads two sources:

- **Claude Code**: the session transcripts in `~/.claude/projects`, grouped by git repository
  (numbered clones such as `3-shop-api` count as one project).
- **claude.ai**: the export from claude.ai: *Settings → Privacy → Export data*. The email links to
  several zips, which must be downloaded in a browser signed in to claude.ai (a bot check blocks
  scripts). Add them with the upload button, or put them in `data/imports/uploads/`. Three are read:
  `conversations-*` (chats), `memories-*` (the notes claude.ai's own memory keeps about you, imported as
  facts about you rather than as things you said) and `design_chats-*` (Claude Design chats). The rest
  (billing, login history, artifacts, time spent) are ignored.

Only what was said is read: messages you typed and Claude's text replies. Tool calls and their output,
thinking, injected instructions, skill text, subagent reports, background-task notices, compaction
summaries, scripted prompts, and the copies a forked session makes are all left out. So are sessions in
temporary folders. Passwords, API keys, tokens, private keys and credentials in URLs are replaced with
`[removed]` before a model sees the text. The model is also told not to keep secrets, and its notes are
checked again before they're saved.

Each conversation is cut into parts of about 24,000 characters, oldest first. Each part takes two calls
to the memory model:
1. Write up to 12 standalone notes, skipping what earlier parts of the same conversation already gave.
2. Decide, for all of the part's notes at once, which existing notes they link to, merge into or replace.
   Notes from the same part can also link to each other.

Up to three conversations are read at once, and linking runs one part at a time, so later notes see
earlier ones. Imported notes keep the date the conversation happened, so the forgetting curve treats
old conversations as old. Each note also records where it came from (app, project, conversation).

Progress is saved after every part (`data/imports/state.json`), so you can stop an import at any time
and resume it. If a usage limit is hit, the import pauses and nothing is lost. Importing again later
only reads what was said since. *Forget imported* deletes exactly the notes the importer created.
Erasing all memory resets the import state too.

## Layout

```
brain/      config, notes (markdown files), store (SQLite), embed, llm (Claude + demo),
            memory (A-MEM write path, recall, sleep), agent (turns), evals (benchmark),
            importer (past conversations), claude_code (subscription backend), server (FastAPI)
web/        index.html (app), how.html (explainer), css/, js/
tests/      pytest: memory engine, API, backends, benchmark and importer
e2e/        Playwright: edge.js (app edge cases), import.js (Import page), how-shots.js
data/       created at first run (git-ignored)
```

## Tests

```sh
uv run pytest
```

The tests never call a model: the API path runs against a fake SDK client and the subscription path
against a fake `claude` script. The subscription path has also been checked by hand with a real Claude
Code login; the API-key path has not been run against the real API.
