#!/usr/bin/env node
// Claude Code hook that gives every session Brain's long-term memory. Install it with `brain hook install`.
//
//   UserPromptSubmit  ask Brain for notes about the prompt (this repo's first) and add them to the context
//   PostToolUse       tell Brain what kind of work just started (a page opened, `git status` run); it answers
//                     with the notes that matter in that work, once per kind of work and session
//   Stop              tell Brain the session's transcript has new turns; it learns them once the
//                     session has been quiet for a while (Brain's "agent_idle_min" setting)
//   SessionEnd        the same, learned without waiting
//
// Brain must be running (`brain serve`, http://127.0.0.1:4800, or $BRAIN_URL). When it is not, or
// anything fails, the hook does nothing: it never blocks or slows a session by more than its timeout,
// always exits 0 and prints nothing but the context it adds.
// Off: $BRAIN_HOOK_OFF=1, or an empty file ~/.brain-off (or ~/.pipeline/brain-off).
'use strict';
const fs = require('fs');
const os = require('os');
const path = require('path');

const URL_BASE = (process.env.BRAIN_URL || 'http://127.0.0.1:4800').replace(/\/+$/, '');
const RECALL_MS = Number(process.env.BRAIN_HOOK_TIMEOUT_MS || 2500);
const ACT_MS = 900;
const MIN_PROMPT = 12;

function off() {
  if (process.env.BRAIN_HOOK_OFF === '1') return true;
  const home = os.homedir();
  return [path.join(home, '.brain-off'), path.join(home, '.pipeline', 'brain-off')].some((f) => fs.existsSync(f));
}

async function post(route, body, ms) {
  const ctl = new AbortController();
  const timer = setTimeout(() => ctl.abort(), ms);
  try {
    const r = await fetch(URL_BASE + route, {
      method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body), signal: ctl.signal,
    });
    return r.ok ? await r.json() : null;
  } finally {
    clearTimeout(timer);
  }
}

function readStdin() {
  return new Promise((resolve) => {
    let data = '';
    process.stdin.setEncoding('utf8');
    process.stdin.on('data', (c) => { data += c; });
    process.stdin.on('end', () => resolve(data));
    process.stdin.on('error', () => resolve(''));
  });
}

async function main() {
  if (off()) return;
  let ev;
  try { ev = JSON.parse(await readStdin()); } catch { return; }
  const name = ev.hook_event_name;

  if (name === 'UserPromptSubmit') {
    const prompt = String(ev.prompt || '').trim();
    if (prompt.length < MIN_PROMPT || prompt.startsWith('/')) return;
    const r = await post('/api/agent/recall', { query: prompt, cwd: ev.cwd || '', k: 5, hook: true, transcript: ev.transcript_path || '' }, RECALL_MS);
    if (r && r.context) {
      process.stdout.write(JSON.stringify({ hookSpecificOutput: { hookEventName: 'UserPromptSubmit', additionalContext: r.context } }));
    }
    return;
  }
  if (name === 'PostToolUse') {
    const i = ev.tool_input || {};
    const r = await post('/api/agent/act', {
      tool: ev.tool_name || '', path: String(i.file_path || i.notebook_path || ''), command: String(i.command || '').slice(0, 2000),
      cwd: ev.cwd || '', transcript: ev.transcript_path || '', agent: ev.agent_id || '',
    }, ACT_MS);
    if (r && r.context) {
      process.stdout.write(JSON.stringify({ hookSpecificOutput: { hookEventName: 'PostToolUse', additionalContext: r.context } }));
    }
    return;
  }
  if ((name === 'Stop' || name === 'SessionEnd') && ev.transcript_path) {
    await post('/api/agent/learn', { transcript: ev.transcript_path, final: name === 'SessionEnd', session: ev.session_id || '' }, 1500);
  }
}

main().catch(() => {}).finally(() => process.exit(0));
