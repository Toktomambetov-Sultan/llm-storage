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
- **Large memories:** made for hundreds of thousands of notes (see [Size](#size)).
- **Recall:** search by meaning (embeddings) and by exact words (FTS5), fuse the rankings,
  spread activation along links (like one thought leading to another), and weight by strength.
- **Forgetting and sleep:** strength fades with a forgetting curve and grows each time a note
  is recalled. "Sleep" merges duplicates, links close notes and lists faded ones.
- **Knowing when a memory matters:** every note also has the situations it matters in, so "leave space
  between boxes" comes up for "make a dashboard". See [When a memory matters](#when-a-memory-matters).
- **Self-reflection:** with every deep sleep Brain looks back at how its notes did, weakens those that
  misled, and turns your corrections into rules that new sessions start with.
- **Adapts with each reply:** a wish like "always answer briefly" becomes a rule at once, is shown under the reply and can be
  undone. See [Adapting to you](#adapting-to-you).
- **Practice in idle time:** Brain rehearses with your past requests so that the right note comes to mind, and
  compares notes about a project with its code. See [Practice](#practice-and-checking-notes).
- **How we build things:** Brain writes one note for each kind of project on how you build it, and follows it when
  you start something similar. See [Your way of building](#your-way-of-building).
- **Search again:** in Brain's own chat, Claude searches memory in other words before it says it doesn't know.
- **Metrics:** every turn records the tokens sent, the size the whole conversation would have
  been, latency, cost, and what was recalled and written. Compare memory-on chats with
  memory-off chats (the baseline) on the Metrics page.

## Run it

Requires Python 3.13 and [uv](https://docs.astral.sh/uv/).

```sh
uv sync
uv run brain serve                   # http://127.0.0.1:4800
```

Or install the `brain` command for every folder (editable, so it keeps using this clone's `data/`):
`uv tool install -e .`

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
`claude-haiku-5-5`. Search runs locally with multilingual models (via fastembed), so a question in
Russian finds a note in English: `paraphrase-multilingual-MiniLM-L12-v2` for meaning and
`bge-reranker-v2-m3` to judge what was found. The first start downloads about 0.8 GB; until they are
ready a simple word-based search is used. Running, Brain takes about 2 GB of memory. For less, set
`BRAIN_EMBED_MODEL=all-MiniLM-L6-v2` and `BRAIN_RERANK_MODEL=Xenova/ms-marco-MiniLM-L-6-v2` (English only).

Environment variables:

| Variable | Default | Meaning |
|---|---|---|
| `BRAIN_PORT` | `4800` | Port to listen on (always `127.0.0.1`) |
| `BRAIN_ALLOWED_HOSTS` | | Extra host names Brain answers to, comma separated. By default only this computer's own (`127.0.0.1`, `localhost`); requests from other websites are refused |
| `BRAIN_DATA` | `./data` | Folder for notes, index, chats, settings and the saved key |
| `BRAIN_BACKUP` | `~/.brain-backup` | Folder for the notes' history (see Backup); `off` turns it off |
| `BRAIN_EMBED_MODEL`, `BRAIN_RERANK_MODEL` | multilingual | The local search models |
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
  Notes Brain learned on its own (from Claude Code sessions, or saved by an agent over MCP) are
  kept automatically, like any other note.
- **Sleep**: *light* sleep merges near-duplicates and links close notes, with no model. *Deep*
  sleep also asks the memory model to turn clusters of related events into lasting facts (linked
  to the events), and to retire facts a newer note contradicts (the old note is kept, marked as
  true until the newer one's date). Brain sleeps on its own once a day after 30 idle minutes
  (Settings → Memory).
- **Reflection** (with every deep sleep, or Memory page → Sleep → *Reflect*, or `brain reflect --now`): the
  memory model reads recent exchanges, from chats and from Claude Code sessions that got notes or where you
  corrected something, with what you said next. It acts on its own, nothing waits for approval:
  - a note that helped gets stronger, one that misled gets weaker (its history says why), and one that
    sessions get again and again without using it is offered less;
  - a note that should have come up but did not is given the situation, so that it does next time;
  - a correction made in two conversations, or one standing instruction ("always", "from now on"), becomes a
    *rule*, for one project or for everywhere. So does a way of working that notes from two or more
    conversations agree on. Only words you typed count, not text you pasted. A learned rule never grants
    permission: "without asking", or skipping a check, is dropped, and a habit such as pushing or deleting
    stays in the project you asked it for;
  - a decision that was followed again is marked with how it turned out;
  - what memory could not answer is listed as an open question until a later note answers it.

  The Memory page shows the rules, the open questions and a journal of every change. The first reflection
  also reads corrections from sessions learned earlier. One on its own reads at most 24 exchanges (up to 4
  model calls), one you start 48 (up to 7), plus one small call per 16 notes that have no situations yet. It is off in demo mode, and has a switch in Settings → Memory.
- **Rules** (Memory page → Rules, or `brain rule "text" [--project NAME]`): how you want things done, in
  your words or learned. Every session and chat starts with those that hold there: at most 10, yours first,
  then its project's. The page marks a rule that does not fit. An agent cannot add one.
- **Knowledge graph**: force-directed graph of notes and links. The ten most linked notes are always
  named, and notes can be colored by kind, project or topic (press a color to see only its notes).
  Dashed links were made only because two notes read alike; they count half in recall. The notes
  recalled last are highlighted. Of more than 1,500 notes the best linked and strongest are drawn; open
  one, or find one by name, to bring in the notes around it, or pick a source to see that one.
- **Metrics**: memory on vs off, context vs whole chat, latency, cost, and per-turn details,
  with a chart and a table view.
- **Benchmark** (on the Metrics page): a scripted user states 16 things over 4 sessions, then
  13 questions (single-hop, multi-hop, an updated fact, a preference, and one never told) are
  asked *with memory* (each question in a new chat, so only recall can answer) and *with the
  whole conversation* sent instead. With a model, the memory model grades each answer against the
  right one (the keyword rules remain as a second score, and the only one in demo mode); the run
  also reports whether the needed note was recalled, so retrieval and answering can be told apart.
  It uses a separate, temporary memory. In demo mode it is instant and checks the pipeline.
  Two more suites:
  - **LongMemEval sample**: 30 questions from [LongMemEval](https://github.com/xiaowu0162/LongMemEval)
    (the oracle version, 5 per question type, drawn once and kept). For each, Brain builds a fresh
    memory from the chats that hold the answer, through the importer, and answers in a new chat;
    the baseline gets those chats in context.
  - **Your history**: questions about your own notes (`python -m brain.retrieval_eval generate`
    writes them with the memory model), asked among a copy of your memory.

  `python -m brain.retrieval_eval harden` adds harder cases with the memory model: the same questions in
  Russian and in mixed languages, and prompts from your real sessions. `python -m brain.retrieval_eval run`
  then compares search models, re-ranking and thresholds on all of them without any model calls; its
  results set the defaults below.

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
`[removed]` before a model sees the text. The model is also told not to keep secrets, and every note is
checked again when it is saved, wherever it comes from.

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

## Backup

After every sleep, and with `brain backup now`, the notes are committed to a git repository of their own
in `~/.brain-backup`, outside the data folder. It has no remote: nothing leaves this computer.

```sh
brain backup                             # where it is and the last commits
brain backup restore n-20260101-abcdef [commit]     # bring a note back as it was
```

A note you delete is taken out of that history too, and erasing all memory deletes it. Notes that sleep
merged stay in it. When a note is edited or merged, its earlier text is also kept in the note's own history.

## Size

Measured on a laptop with made-up notes of a real size, without the re-ranker (it takes the same time at any size):

| | 10,000 notes | 100,000 | 1,000,000 |
|---|---|---|---|
| Recall | 0.01 s | 0.05 s | 0.15 s |
| Save a note | 2 ms | 3 ms | 2 ms |
| Strengthen 8 recalled notes | 9 ms | 21 ms | 10 ms |
| Memory page, first notes | 0.02 s | 0.01 s | 0.1 s |
| Memory page, search | 0.04 s | 0.5 s | 5 s |
| Knowledge graph | 0.04 s | 0.3 s | 4 s |
| Reading the vectors at a start | 0.04 s | 0.6 s | 9 s |
| Memory used by the program (without its models) | 0.2 GB | 0.35 GB | 0.8 GB |

- Up to 200,000 vectors a search compares the question with all of them. Above that, vectors are kept in a
  smaller form (0.4 GB for a million) that finds candidates, which are then put in order more precisely.
- A question's most common words are left out of the keyword search only when they match more than 50,000 entries.
- Sleep compares only notes that are new or changed since the last sleep. A start reads only changed files.
- Above 20,000 notes the notes folder is split into subfolders. Links between notes still work, also in Obsidian.
- What stays slow is making notes: each new one needs the memory model, and its vector takes about 30 ms.

## When a memory matters

A search finds what is alike. "Leave space between boxes" is not like "make a dashboard", so a search
misses it. Brain has four more ways:

1. **Rules** are always given (see above).
2. **Situations.** When a note is written, the memory model also names up to 6 situations in which it
   matters. A prompt is compared with those, whole and sentence by sentence. Only standing preferences, and
   decisions made in the same project, come up this way, at most 3 and 2 per prompt.
3. **The moment of action.** When a session opens a page, looks at a test, runs `git status` and so on, the
   hook brings up what matters for that kind of work, once per session. It arrives with the result of that
   step, so it helps the next one.
4. **A second thought.** While Claude starts on a prompt, the memory model reads the list of your preferences and
   the project's nearest notes, and thinks through which ones matter for the whole job. What it finds (at most 4
   notes) arrives with the next tool call, about 5 seconds later. It needs the hook: Brain's own chat does not
   wait for it, and a session that answers without using a tool does not get it.

Text that speaks of acting without asking never comes up this way, and all of it is marked as preference,
not permission. Older decisions come with their reason and outcome; where two disagree, Claude is told to ask.

Measured on a copy of a real memory of 900 notes. Did the one note that should shape the request arrive?

| | at the prompt, before practice | at the prompt, after one round of practice | with the second thought |
|---|---|---|---|
| 30 short general requests, written by hand | 6 | 6 | 23 |
| 30 new requests about preferences, written by a model | 18 | 25 | 28 |
| 15 new requests about earlier decisions, written by a model | 12 | 11 | 14 |
| 18 real prompts that were corrected afterwards | 1 | 1 | 2 |

Of 25 off-topic prompts, 5 got something. Five of the seven missed requests in the first row want a note about
pushing without asking. Such notes are held back on purpose, unless you made it a rule for the project. The last
row stays low: most of those "corrections" turned out to be a new wish, which no older note could have told.

## Finding what you didn't spell out

A long note with ten facts has one vector, an average of all ten, so "where do I live?" could miss the one sentence
about the city. Each sentence of a fact note is therefore searched by itself as well. In Brain's chat, Claude also has a
search tool: when the recalled notes don't answer the message, it searches in other words, up to 4 times, before
it says it doesn't know. The memory inspector shows each search. A message that needs no search is not slower; one
that does takes roughly 4 to 12 seconds longer. That Brain could not find something is never saved as a memory.

## Adapting to you

After each reply the memory model reads your message and the answer before it, and says whether the message is about
how you want to be helped. What follows is fixed in code ([adapt.py](brain/adapt.py)):

| You say | What happens |
|---|---|
| "always", "from now on", "I prefer" | a rule at once, in every chat and Claude Code session |
| a correction of one answer ("too long") | holds for the rest of that conversation; a rule once a second conversation shows it |
| anything else, or "just this once" | nothing |

At most one rule changes per message. The model has to quote your words, or nothing is learned. Permissions ("without
asking", "skip the tests") are never learned, and a habit like pushing stays in its project. Rules you wrote are never
changed. Every change is shown under the reply and in Memory page → Rules → *Recent changes*, with *Undo*; what you undid comes
back only if you ask for it with a clear "always". A new session starts with the rules, and open ones get a new rule with their next prompt.

In chats this is one small model call per reply, after the answer, so nothing waits for it. In Claude Code only prompts with words
like "always", "don't" or "I prefer" are read, within the daily limit of model calls. On 26 made-up messages that the
wording was not tuned on, read three times each, all 78 readings were as expected; on the 34 it was tuned on, 99 of 102.

## Your way of building

During deep sleep (also Memory page → *How we build things*, or `brain style --now`) Brain sorts its notes on finished
work into at most 8 kinds of projects, such as web apps or slide decks, and writes one note for each: tools,
structure, look, steps, and what you corrected before.

- Every line names the notes it comes from, and is dropped when they are gone. Nothing that sounds like a permission
  gets in.
- It comes up when you ask for something new of that kind. In Claude Code a clear request gets it with the prompt;
  for an unclear one, the second thought picks it a few seconds later. In Brain's chat, Claude looks it up.
- It is written again after 8 new or changed notes. One that you edited stays as you wrote it, and one that you
  deleted does not come back.
- With Haiku as the memory model, Sonnet writes these notes (one call for each kind), because Haiku left out too much.

## Practice and checking notes

Once a day, after its automatic deep sleep, Brain uses the idle time (also Memory page → Sleep → *Practise*, or
`brain practice --now`):

- **Practice.** It reads up to 60 past requests of yours that it has not read, and asks the memory model which
  preferences matter for each. Where the right note does not come up by itself, the note learns that request. For
  each preference it also imagines requests, once. One conversation in four is put aside as a test and never
  practised. If a round makes the test worse, what it learned is taken back.
- **Are notes still true?** For projects you worked on in Claude Code, it looks up the files and names a note
  mentions with git's read commands. Only if something is gone or changed does the memory model read the note and
  the findings, and a note must fail twice, the second time with the model on its side. It is then marked "may be
  out of date" with what the code says now, for you and for every session that gets it. Its text is never changed.
  *Still true* on the Memory page takes the mark away for good, unless you edit the note.

Second thoughts, practice and checks together make at most 30 small model calls a day (Settings → Memory; 0 turns
all three off). A third of them is kept for practice and checks, so on a busy day later prompts get no second
thought. What is sent to the memory model: your prompt and the titles of notes; for practice, past requests and
preferences; for checks, the note and a few matching lines of code. Files that hold secrets by name are left out,
and values that look like keys are removed. In the measurement above, one round made 19 calls in about 3 minutes,
and the right note came up for 8 of the 20 requests put aside (before: 5).

## GitHub repositories

**Import → GitHub repositories**, or:

```sh
brain repo add https://github.com/owner/name     # private ones too: it reads with your gh login
brain repo search "why are files stored in one table?" --kind pr,issue
brain repo read "PR 200" | "issue 12" | "diff 200" | path/to/file.py
brain repo read "branch fix/x" | "diff fix/x" | path/to/file.py@fix/x
brain repo list | sync | remove owner/name
```

Brain reads the code on every branch, every pull request (description, comments, reviews, review
threads, changed files), every issue, commit and release, and the wiki if there is one. They are kept
as they are, in an index beside the notes (`data/repos`), not as notes: thousands of files would bury
what you told Brain. Nothing is sent to a model to build it; embedding and re-ranking run locally.
What changed is read again every 6 hours. Brain only ever reads from GitHub.

- **Chat**: when a question is about a repository, the best excerpts go to the answer model with their
  links, and the memory inspector lists them. "PR 200" or "#200" in a message brings that one.
- **Claude Code**: the MCP tools `search_repo` and `read_repo`. The hook does not add repository text
  to prompts by itself.
- **Exact links**: a file lists the pull requests, commits and branches that changed it, an issue what
  closes or mentions it. They come from GitHub's own data and the commits, not from guessing.
- **Left out**: files that hold secrets by name (env files, keys, credentials), lock files, binaries and
  files over 400 KB. Values that look like keys, tokens or passwords are removed from the rest.

Branches are mostly copies of each other, so each distinct piece of code is kept once: everything on the
default branch, then, from the newest branch to the oldest, only pieces with a line that is not there yet.
The heads of pull requests are read too, so work from deleted branches is there. Results say which branch
or pull request they are from, and every branch has an overview with its commits and changed files.

## Memory for every Claude Code session

Brain can serve as long-term memory for all your Claude Code sessions: the terminal, VS Code,
Agent SDK apps, and agent platforms built on Claude Code hooks. A small hook does this:

- **Recall.** With each prompt, Brain adds the few notes that are close to it in meaning to the
  session's context, with notes from the same repository first (numbered slot clones count as their
  repository). The prompt is cleaned first (pasted code, logs and injected tags are dropped), and a
  local cross-encoder re-ranks the candidates: only notes it judges relevant (≥ 0.15) are added. On
  40 questions about real notes this found the right note for 98% in English, 92% in Russian and 95%
  in mixed wording, and added nothing to 25 off-topic prompts. Real prompts are harder: of 38 that an
  existing note would have helped, 34% got it, and 9% of 34 that needed none got one anyway. If the
  re-ranker is not ready or takes too long, a similarity gate stands in.
  Notes another note replaced are left out, a note is given once per session (again after the session
  is compacted), and the whole addition stays under about 1,600
  characters. If nothing fits, nothing is added. Rules, and notes that fit the situation, come on top.
- **At the moment of action.** After a `Read`, `Edit`, `Write`, `Bash` or `PowerShell` call the hook sends the
  tool's name, file path and command to Brain on this computer (never file contents or output). Installed
  Brain's hook before this existed? Run `brain hook install` once more.
- **Was it used?** When a session is learned, Brain checks whether each reply repeated the notes it
  was given; Metrics shows the share (a rough, free precision signal for the hook). Notes that replies
  drew on get stronger; notes that were not used are not weakened.
- **Learning.** When a turn ends, the hook names the session's transcript. Once the session has been
  quiet for 10 minutes (or it ends), the importer reads only its new turns.

```sh
uv tool install -e .     # the brain command
brain serve              # keep it running: the hook needs it
brain hook install       # adds the hook to ~/.claude/settings.json (keeps your other hooks, saves a backup)
brain hook status | brain hook uninstall
brain autostart on       # Windows: start Brain hidden at login
```

The hook never blocks a session. If Brain isn't running, or anything fails, it adds nothing and
exits within its timeout. To switch it off, set `BRAIN_HOOK_OFF=1` or create an empty `~/.brain-off`.
Brain's own `claude -p` calls load no user settings, so they never trigger the hook.
**Settings → Claude Code sessions** turns recall and learning on or off and sets the quiet time.

From scripts, skills or other agents:

```sh
brain recall "how do we deploy the api?" [--cwd DIR] [-k 5] [--json]
brain rule "Answer in plain words" [--project NAME]
brain remember "Staging DB moved to db-2 on 2026-12-20"
brain learn ~/.claude/projects/<folder>/<session>.jsonl [--now]
brain status
```

All of these go through the HTTP API (`BRAIN_URL`, default http://127.0.0.1:4800):
`GET /api/agent`, `POST /api/agent/recall {query, cwd, k, hook}`,
`POST /api/agent/learn {transcript, final}` and `POST /api/agent/learn/run`.

### As tools (MCP)

`brain mcp install` registers Brain as an MCP server for Claude Code (user scope), so a session can
call it on purpose instead of only getting what the hook adds: `recall`, `remember` (saved for the
project the session works in), `get_note`, `forget`, and `search_repo` and
`read_repo` for GitHub repositories.
`brain mcp uninstall` removes it; `brain mcp` runs the server on stdio.

### Troubleshooting cases

If the Agents platform's troubleshooting memory is on this computer (`~/.pipeline`, or
`BRAIN_TROUBLE_ROOT`), Brain reads its **approved** cases every 10 minutes: each becomes a procedural
note (the problem, its cause and the fix), tagged with its repository. It never writes there. A changed
case updates its note; a retired one removes it. `POST /api/agent/trouble/sync` reads them now.

## Layout

```
brain/      config, notes (markdown files), store (SQLite), embed, llm (Claude + demo),
            memory (A-MEM write path, recall, sleep), agent (turns), evals (benchmark),
            importer (past conversations), claude_code (subscription backend), server (FastAPI),
            bridge (recall and learning for other agents), cli (the brain command),
            hooks/brain-hook.js (the Claude Code hook), mcp_server (Brain as MCP tools),
            redact (secrets are removed on save), linking (links for many notes in one call),
            vectors (search by meaning in memory), backup (the notes' git history), rerank (local cross-encoder), sleep (deep and automatic sleep),
            reflect (looking back: verdicts, rules, open questions), practice (rehearsing with past requests),
            check (notes against the code), adapt (learning from each message how you want to be helped), playbook (how we build things), search (the chat's search tool), thought (what matters for a whole job), intuition (the situations a note
            matters in), actions (what a tool call says about the work), trouble (troubleshooting
            cases), repos (GitHub repositories), benchmarks (LongMemEval and own-history suites), retrieval_eval
web/        index.html (app), how.html (explainer), css/, js/
tests/      pytest: memory engine, API, backends, benchmark, importer, agent bridge, hook and CLI
e2e/        Playwright: edge.js (app edge cases), import.js (Import page), large.js (thousands of notes), how-shots.js
data/       created at first run (git-ignored)
```

## Tests

```sh
uv run pytest
```

The tests never call a model: the API path runs against a fake SDK client and the subscription path
against a fake `claude` script. The subscription path has also been checked by hand with a real Claude
Code login; the API-key path has not been run against the real API.
