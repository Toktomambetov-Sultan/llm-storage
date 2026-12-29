// Metrics: is memory worth it? Tiles for the headline numbers, a per-turn chart of the context
// actually sent vs what sending the whole chat would cost, memory on vs off, and every turn.
const MetricsPage = {
  mount(el) {
    this.el = el;
    el.insertAdjacentHTML('beforeend', `<div class="page-scroll"><div class="page-in">
      <div class="page-head">
        <div class="grow"><h1>Metrics</h1><p>Every turn is measured. Compare chats with memory on against memory-off chats (the baseline that sends the whole conversation).</p></div>
        <div class="row"><button id="mx-refresh" data-busy="icon">${icon('refresh')} Refresh</button><button id="mx-clear" class="danger">${icon('trash')} Clear</button></div>
      </div>
      <div id="mx">${App.skeleton('tiles', 5)}</div>
    </div></div>`);
    $('#mx-refresh').onclick = () => App.busy($('#mx-refresh'), () => this.refresh());
    $('#mx-clear').onclick = async () => {
      if (!await App.ask({ title: 'Clear all metrics?', text: 'Turn measurements are deleted. Chats and memories stay.', okText: 'Clear', danger: true })) return;
      try { await App.busy($('#mx-clear'), () => App.api('DELETE', '/api/metrics')); this.refresh(); } catch (e) { App.flash(e.message, { bad: true }); }
    };
    this._theme = () => this.data && this.render();
    addEventListener('themechange', this._theme);
    this._resize = () => { clearTimeout(this._rt); this._rt = setTimeout(() => this.data && this.renderChart(), 150); };
    addEventListener('resize', this._resize);
    this.refresh();
  },
  unmount() { removeEventListener('themechange', this._theme); removeEventListener('resize', this._resize); clearTimeout(this._evt); this._evt = null; this.el = null; },
  update() { this.refresh(); },

  async refresh() {
    try {
      [this.data, this.ev, this.agent] = await Promise.all([App.api('GET', '/api/metrics'), App.api('GET', '/api/evals'),
        App.api('GET', '/api/agent', undefined, { quiet: true }).catch(() => null)]);
    } catch (e) { const mx = $('#mx'); if (mx) mx.innerHTML = `<div class="msg-err">${icon('alert')}<span class="grow">${esc(e.message)}</span></div>`; return; }
    if (!this.el || !$('#mx')) return;                       // left the page while it loaded
    const ofSuite = this.suite ? this.ev.runs.filter(r => (r.suite || 'builtin') === this.suite) : this.ev.runs;
    if (!this.evSel || !ofSuite.find(r => r.id === this.evSel)) this.evSel = ofSuite[0]?.id || null;
    this.evRun = null;
    if (this.evSel) { try { this.evRun = await App.api('GET', `/api/evals/${this.evSel}`); } catch {} }
    if (this.evRun && !this.suite) this.suite = this.evRun.suite || 'builtin';
    if (!this.el || !$('#mx')) return;
    this.render();
    if (this.ev.running) this.pollEval();
  },

  // the hook: how many notes it gave Claude Code sessions, and how many the replies drew on
  usageTile(tile) {
    const u = this.agent?.usage;
    if (!u || !(u.injected || u.waiting)) return '';
    const pct = u.precision == null ? '–' : `${Math.round(u.precision * 100)}% used`;
    return tile('Notes given to Claude Code', u.injected ? pct : 'checking…',
      u.injected ? `${App.num(u.used)} of ${App.num(u.injected)} notes showed up in the reply · ${App.num(u.sessions)} session${u.sessions === 1 ? '' : 's'} checked` : `${u.waiting} session${u.waiting === 1 ? '' : 's'} to check once learned`);
  },

  render() {
    const d = this.data, a = d.all;
    const box = $('#mx');
    if (!a.turns) {
      box.innerHTML = `<div class="card" id="bench"></div><div class="empty-state">${icon('chart')}<h3>No chat turns measured yet</h3><p>Chat a little, ideally in two chats: one with memory on and one with memory off. The comparison appears here.</p><a href="#/chat"><button class="primary">Go to chat</button></a></div>`;
      this.renderBench();
      return;
    }
    const on = d.memory_on, off = d.memory_off;
    const saved = on.turns && on.avg_full_history_tokens ? 1 - on.avg_context_tokens / on.avg_full_history_tokens : null;
    const tile = (lbl, val, sub = '') => `<div class="tile"><span class="lbl">${lbl}</span><span class="val">${val}</span><span class="sub">${sub}</span></div>`;
    box.innerHTML = `
      <div class="tiles">
        ${tile('Turns', App.num(a.turns), `${on.turns || 0} with memory · ${off.turns || 0} without`)}
        ${tile('Context vs whole chat', saved == null ? '–' : saved >= 0 ? `${Math.round(saved * 100)}% less` : `${Math.round(-saved * 100)}% more`, on.turns ? (saved >= 0 ? `avg ${App.num(on.avg_context_tokens)} sent instead of ${App.num(on.avg_full_history_tokens)}` : 'short chats: recalled notes add context; savings start once a chat outgrows short-term memory') : 'needs memory-on turns')}
        ${tile('Memories', App.num(d.notes), `${App.num(d.links)} links · ${App.num(a.notes_written)} written`)}
        ${tile('Avg reply time', App.ms(a.avg_latency_ms), `first token ${App.ms(a.avg_first_token_ms)}`)}
        ${tile('Total cost', App.money(a.cost), `${App.num(a.memory_tokens)} memory-operation tokens`)}
        ${this.usageTile(tile)}
      </div>
      <div class="card" id="bench"></div>
      <div class="card">
        <h3>Context per turn</h3>
        <p>Tokens actually sent to the model with memory on, against what sending the whole conversation would take. The gap is what memory saves; it grows as chats get longer.</p>
        <div class="vlegend"><span><span class="sw" style="background:var(--series-1)"></span>Context sent</span><span><span class="sw" style="background:var(--series-2)"></span>Whole conversation</span></div>
        <div class="viz" id="viz"></div>
        <details class="tview"><summary>Show as a table</summary><div class="tbl-wrap" id="viz-table"></div></details>
      </div>
      <div class="card">
        <h3>Memory on vs off</h3>
        <p>Averages per turn. For a fair test, ask the same questions in a memory-on chat and a memory-off chat.</p>
        <div class="tbl-wrap">${this.compareTable(on, off)}</div>
      </div>
      <div class="card">
        <h3>Recent turns</h3>
        <div class="tbl-wrap">${this.turnsTable(d.turns)}</div>
      </div>`;
    this.renderBench();
    this.renderChart();
  },

  // ---------------- benchmark ----------------
  renderBench() {
    const host = $('#bench');
    if (!host) return;
    const ev = this.ev || { runs: [], estimate: {}, running: false };
    const run = this.evRun;
    const suite = this.suite || 'builtin';
    const est = (ev.estimates || {})[suite] || ev.estimate || {};
    const SUITE_NAME = { builtin: 'Scripted user', longmemeval: 'LongMemEval sample', own: 'Your history' };
    const runs = ev.runs.filter(r => (r.suite || 'builtin') === suite);
    const about = {
      builtin: `A scripted user tells Brain ${est.messages || 16} things over 4 sessions. Then ${est.questions || 13} questions about them are asked twice: <b>with memory</b> (each question in a new chat, so the answer must come from long-term memory) and <b>without</b> (the whole conversation is sent with every question).`,
      longmemeval: `${est.questions || 30} questions from <a href="https://github.com/xiaowu0162/LongMemEval" target="_blank" rel="noopener">LongMemEval</a>, a public benchmark of chat-assistant memory, spread over its six question types. For each, Brain builds a fresh memory from the chats that hold the answer, then answers in a new chat; the baseline gets those whole chats in its context.`,
      own: `${est.questions || 0} questions about your own notes, written by the memory model from a spread of them, asked among a copy of your memories. There is no baseline: no context holds your whole history.`,
    }[suite];
    const live = ev.mode === 'live', real = ev.mode && ev.mode !== 'demo';
    const running = run && run.status === 'running';
    const head = `<div class="bench-head">
        <div class="grow"><h3>Benchmark: does memory help?</h3>
          <p>${about} ${real ? 'The memory model grades each answer against the right one.' : 'Answers are scored by keyword rules.'} It runs in a separate memory: your notes and chats are not touched.</p></div>
        <div class="row">
          ${runs.length > 1 ? `<select id="bench-sel" aria-label="Benchmark run">${runs.map(r => `<option value="${r.id}"${r.id === this.evSel ? ' selected' : ''}>${esc(App.when(r.created))} · ${SUITE_NAME[r.suite || 'builtin']} · ${r.mode !== 'demo' ? esc((r.answer_model || '').replace('claude-', '')) + (r.mode === 'subscription' ? ' (subscription)' : '') : 'demo'}${r.background ? ` · among ${r.background_notes || 'your'} memories` : ''}${r.status !== 'done' ? ' · ' + r.status : ''}</option>`).join('')}</select>` : ''}
          ${!running ? `<select id="bench-suite" aria-label="Benchmark">${Object.entries(SUITE_NAME).filter(([k]) => k !== 'own' || ev.own_questions).map(([k, l]) => `<option value="${k}"${k === suite ? ' selected' : ''}>${l}</option>`).join('')}</select>` : ''}
          ${!running && ev.notes && suite === 'builtin' ? `<label class="bench-bg" title="Copies your memories into the benchmark's own memory first, so recall has to find the scripted facts among them. Your real memory is not changed."><input type="checkbox" id="bench-bgcb"${this.bg ? ' checked' : ''}> Among my ${App.num(ev.notes)} memories</label>` : ''}
          ${running ? `<button id="bench-stop">${icon('stop')} Stop</button>` : `<button class="primary" id="bench-run">${icon('play')} Run benchmark</button>`}
        </div></div>`;
    let body = '';
    if (!run) {
      body = `<div class="insp-empty">No runs yet. ${live ? `A run makes about ${est.answer_calls} answer calls and ${est.memory_calls} memory calls with your models, so it costs real money (usually well under a dollar).` : real ? `A run makes about ${est.answer_calls} answer calls and ${est.memory_calls} memory calls through your Claude subscription. It costs nothing extra but uses part of your usage limits and takes several minutes.` : 'In demo mode it runs instantly and for free, but it tests the plumbing, not a language model.'}</div>`;
    } else {
      const p = run.progress || {};
      const pct = p.total ? Math.round(p.done / p.total * 100) : 0;
      if (running) body += `<div class="bench-prog"><div class="bar"><i style="width:${pct}%"></i></div><span>${esc(p.step || '')} · ${pct}%</span></div>`;
      if (run.background) {
        const n = run.background_notes ? `a copy of your ${App.num(run.background_notes)} memories` : 'a copy of your memories';
        body += `<div class="chip accent bench-note">${running ? `Running among ${n}: recall has to find the scripted user's facts among them. Your memory is not changed.` : `Ran among ${n}: recall had to find the scripted user's facts among them. Your memory was not changed.`}</div>`;
      }
      if (run.mode === 'demo') body += `<div class="chip warn bench-note">Demo engine: these scores check that recall and the pipeline work. Use your Claude subscription or an API key for a real model comparison.</div>`;
      if (run.status === 'error') body += `<div class="msg-err">${icon('alert')}<span class="grow">The run failed: ${esc(run.error || '')}</span></div>`;
      if (run.status === 'stopped') body += `<div class="msg-note">Stopped early: results cover the questions answered so far.</div>`;
      const s = run.summary;
      if (s && s.n) body += this.benchResults(run, s);
    }
    host.innerHTML = head + body;
    const ss = $('#bench-suite', host);
    if (ss) ss.onchange = async () => {
      // show this benchmark's latest run, if it has one
      this.suite = ss.value;
      const r = (this.ev?.runs || []).find(x => (x.suite || 'builtin') === this.suite);
      this.evSel = r?.id || null;
      this.evRun = null;
      if (r) { try { this.evRun = await App.api('GET', `/api/evals/${r.id}`); } catch {} }
      this.renderBench();
    };
    const bgcb = $('#bench-bgcb', host);
    if (bgcb) bgcb.onchange = () => { this.bg = bgcb.checked; };
    const rb = $('#bench-run', host);
    if (rb) rb.onclick = () => this.startEval();
    const sb = $('#bench-stop', host);
    if (sb) sb.onclick = async () => { try { await App.busy(sb, () => App.api('POST', '/api/evals/stop')); } catch (e) { App.flash(e.message, { bad: true }); } };
    const sel = $('#bench-sel', host);
    if (sel) sel.onchange = async () => { this.evSel = sel.value; const b = $('#bench'); b?.classList.add('refreshing'); try { this.evRun = await App.api('GET', `/api/evals/${sel.value}`).finally(() => b?.classList.remove('refreshing')); } catch (e) { App.flash(e.message, { bad: true }); } this.renderBench(); };
    const del = $('#bench-del', host);
    if (del) del.onclick = async () => {
      if (!await App.ask({ title: 'Delete this benchmark run?', okText: 'Delete', danger: true })) return;
      try { await App.api('DELETE', `/api/evals/${run.id}`); this.evSel = null; this.refresh(); } catch (e) { App.flash(e.message, { bad: true }); }
    };
  },

  benchResults(run, s) {
    const m = s.by_condition.memory || {}, b = s.by_condition.baseline || {};
    const pct = v => Math.round((v || 0) * 100) + '%';
    const scoreRow = (name, r, cls) => `<div class="bench-row"><span class="nm">${name}</span><span class="track"><i class="${cls}" style="width:${Math.max(1, (r.accuracy || 0) * 100)}%"></i></span><span class="v"><b>${r.correct ?? 0}/${s.n}</b> · ${pct(r.accuracy)}</span></div>`;
    const cats = Object.entries(s.by_category);
    const live = run.mode === 'live', real = run.mode !== 'demo';
    const qs = run.questions || [];
    const mark = ok => ok ? `<span class="ok" title="Correct">${icon('check')}</span>` : `<span class="no" title="Wrong">${icon('x')}</span>`;
    return `
      <div class="bench-scores" role="img" aria-label="Questions answered correctly: with memory ${m.correct ?? 0} of ${s.n}, without memory ${b.correct ?? 0} of ${s.n}">
        ${scoreRow('With memory', m, 'b1')}${s.by_condition.baseline ? scoreRow('Whole conversation', b, 'b2') : ''}
      </div>
      ${m.recall_questions ? `<p class="meta bench-recall">Retrieval on its own: the note with the answer was among the recalled memories for <b>${m.recall_hits} of ${m.recall_questions}</b> answerable questions.</p>` : ''}
      <div class="bench-grid">
        <div class="tbl-wrap"><table class="tbl"><thead><tr><th>Question type</th><th class="num">Questions</th><th class="num">With memory</th><th class="num">Whole conversation</th></tr></thead><tbody>
          ${cats.map(([c, v]) => `<tr><td>${esc(c)}</td><td class="num">${v.n}</td><td class="num">${v.memory ?? '–'}</td><td class="num">${v.baseline ?? '–'}</td></tr>`).join('')}
        </tbody></table></div>
        <div class="tbl-wrap"><table class="tbl"><thead><tr><th>Per question</th><th class="num">With memory</th><th class="num">Whole conversation</th></tr></thead><tbody>
          <tr><td>Context sent (tokens, estimated)</td><td class="num">${App.num(m.avg_context_tokens)}</td><td class="num">${App.num(b.avg_context_tokens)}</td></tr>
          ${real ? `<tr><td>Input tokens (not cached)</td><td class="num">${App.num(m.avg_input_tokens)}</td><td class="num">${App.num(b.avg_input_tokens)}</td></tr>${m.avg_cached_tokens == null ? '' : `<tr><td>Input tokens read from or written to the cache</td><td class="num">${App.num(m.avg_cached_tokens)}</td><td class="num">${App.num(b.avg_cached_tokens)}</td></tr>`}` : ''}
          <tr><td>Reply time</td><td class="num">${App.ms(m.avg_latency_ms)}</td><td class="num">${App.ms(b.avg_latency_ms)}</td></tr>
          ${live ? `<tr><td>Answer cost (all questions)</td><td class="num">${App.money(m.answer_cost)}</td><td class="num">${App.money(b.answer_cost)}</td></tr>` : ''}
        </tbody></table></div>
      </div>
      <p class="meta bench-foot">${run.grader === 'judge' ? `Graded by ${esc(run.memory_model)} against the right answers · ` : 'Scored by keyword rules · '}${real ? `${esc(run.answer_model)} answers, ${esc(run.memory_model)} memory${run.mode === 'subscription' ? ', through your subscription' : ''} · ` : ''}short-term memory ${run.settings?.short_term_messages ?? '–'} messages, ${run.settings?.recall_k ?? '–'} recalled, ${run.settings?.hops ?? '–'} hops${s.notes != null ? ` · ${s.notes} notes built` : ''}${live && s.total_cost != null ? ` · whole run ${App.money(s.total_cost)}` : ''} · <a href="#" id="bench-del">Delete run</a></p>
      <details class="tview"><summary>Show every answer</summary><div class="bench-qs">
        ${qs.map((q, i) => `<div class="bench-q"><div class="qq"><b>${i + 1}. ${esc(q.q)}</b><span class="chip">${esc(q.cat)}</span></div>${q.gold ? `<div class="meta qgold">Right answer: ${esc(q.gold)}</div>` : ''}
          ${['memory', 'baseline'].filter(c => q[c]).map(c => `<div class="qa">${mark(q[c].correct)}<span class="who">${c === 'memory' ? 'With memory' : 'Whole conversation'}</span><span class="ans"><span class="txt">${esc(q[c].answer || '(no answer)')}</span>${q[c].judge === false && q[c].judge_why ? `<span class="rec">Judge: ${esc(q[c].judge_why)}</span>` : ''}${c === 'memory' && q[c].recalled?.length ? `<span class="rec">Recalled: ${q[c].recalled.map(esc).join(' · ')}${q[c].recall_hit === false ? ' <b class="miss">(the needed note was not recalled)</b>' : ''}</span>` : ''}</span></div>`).join('')}
        </div>`).join('')}
      </div></details>`;
  },

  async startEval() {
    const ev = this.ev || {};
    if (ev.mode === 'live' || ev.mode === 'subscription') {
      const e = (ev.estimates || {})[this.suite || 'builtin'] || ev.estimate || {};
      const what = ev.mode === 'live' ? 'It costs real money (usually well under a dollar)' : 'It costs nothing extra but uses part of your subscription\'s usage limits';
      const ok = await App.ask({ title: 'Run the benchmark?', text: `This makes about ${e.answer_calls} answer calls and ${e.memory_calls} memory calls with your current models. ${what} and takes several minutes.${this.bg ? ` It runs among a copy of your ${App.num(ev.notes)} memories; your memory is not changed.` : ''}`, okText: 'Run it' });
      if (!ok) return;
    }
    try {
      const run = await App.busy($('#bench-run'), () => App.api('POST', '/api/evals', { background: (this.suite || 'builtin') === 'builtin' && !!this.bg && !!ev.notes, suite: this.suite || 'builtin' }));
      this.evSel = run.id; this.evRun = run;
      this.ev.runs = [run, ...this.ev.runs]; this.ev.running = true;
      this.renderBench();
      this.pollEval();
    } catch (e) { App.flash(e.message, { bad: true }); }
  },

  pollEval() {
    clearTimeout(this._evt);
    this._evt = setTimeout(async () => {
      if (!this.el || !document.contains(this.el)) return;
      try {
        const id = this.evRun?.status === 'running' ? this.evRun.id : (await App.api('GET', '/api/evals', undefined, { quiet: true })).runs.find(r => r.status === 'running')?.id;
        if (!id) return this.refresh();
        const r = await App.api('GET', `/api/evals/${id}`, undefined, { quiet: true });
        if (this.evSel === id) this.evRun = r;
        if (r.status === 'running') { this.renderBench(); this.pollEval(); }
        else { App.flash(r.status === 'done' ? 'Benchmark finished' : `Benchmark ${r.status}`, { bad: r.status === 'error' }); this.refresh(); }
      } catch { this.pollEval(); }
    }, 900);
  },

  compareTable(on, off) {
    const rows = [
      ['Turns', r => App.num(r.turns)],
      ['Context sent (tokens)', r => App.num(r.avg_context_tokens)],
      ['Whole conversation (tokens)', r => App.num(r.avg_full_history_tokens)],
      ['Input tokens (not cached)', r => App.num(r.avg_input_tokens)],
      ['Input tokens read from cache', r => App.num(r.avg_cache_read_tokens)],
      ['Input tokens written to cache', r => App.num(r.avg_cache_write_tokens)],
      ['Output tokens', r => App.num(r.avg_output_tokens)],
      ['Memories recalled', r => App.num(r.avg_recalled, 1)],
      ['Reply time', r => App.ms(r.avg_latency_ms)],
      ['First token', r => App.ms(r.avg_first_token_ms)],
      ['Recall time', r => App.ms(r.avg_recall_ms)],
      ['Memory writing time', r => App.ms(r.avg_memorize_ms)],
      ['Cost (total)', r => App.money(r.cost)],
      ['Errors', r => App.num(r.errors)],
    ];
    const cell = (r, f) => r.turns ? f(r) : '–';
    return `<table class="tbl"><thead><tr><th>Per turn</th><th class="num">Memory on</th><th class="num">Memory off</th></tr></thead><tbody>
      ${rows.map(([l, f]) => `<tr><td>${l}</td><td class="num">${cell(on, f)}</td><td class="num">${cell(off, f)}</td></tr>`).join('')}</tbody></table>`;
  },

  turnsTable(turns) {
    return `<table class="tbl"><thead><tr><th>When</th><th>Memory</th><th>Model</th><th class="num">Context</th><th class="num">Whole chat</th><th class="num">Recalled</th><th class="num">Written</th><th class="num">Time</th><th class="num">Cost</th><th></th></tr></thead><tbody>
      ${turns.slice(0, 60).map(t => `<tr>
        <td>${App.when(t.created)}</td><td>${t.memory_on ? '<span class="chip accent">on</span>' : '<span class="chip">off</span>'}</td>
        <td class="mono">${esc((t.model || '').replace('claude-', ''))}</td>
        <td class="num">${App.num(t.context_tokens)}</td><td class="num">${App.num(t.full_history_tokens)}</td>
        <td class="num">${t.recalled}</td><td class="num">${t.notes_written}</td><td class="num">${App.ms(t.latency_ms)}</td><td class="num">${App.money(t.cost)}</td>
        <td>${t.error ? `<span class="chip bad" title="${esc(t.error)}">${icon('alert')} error</span>` : t.stopped ? '<span class="chip warn">stopped</span>' : ''}</td></tr>`).join('')}
      </tbody></table>`;
  },

  renderChart() {
    const host = $('#viz');
    if (!host) return;
    const turns = this.data.turns.filter(t => t.memory_on).slice(0, 30).reverse();
    if (!turns.length) { host.innerHTML = '<div class="meta">No memory-on turns yet.</div>'; $('#viz-table').innerHTML = ''; return; }
    const W = host.clientWidth || 600, H = 240, m = { l: 48, r: 8, t: 10, b: 26 };
    const iw = W - m.l - m.r, ih = H - m.t - m.b;
    const max = Math.max(...turns.map(t => Math.max(t.full_history_tokens || 0, t.context_tokens || 0)), 10);
    const nice = (() => { const p = Math.pow(10, Math.floor(Math.log10(max))); const s = [1, 2, 2.5, 5, 10].find(s => s * p >= max / 4) * p; return { step: s, top: Math.ceil(max / s) * s }; })();
    const y = v => m.t + ih - (v / nice.top) * ih;
    const band = iw / turns.length;
    const bw = Math.max(2, Math.min(18, (band - 6) / 2 - 1));
    const ticks = []; for (let v = 0; v <= nice.top + 1e-9; v += nice.step) ticks.push(v);
    const r = 4;
    const bar = (x, v, cls) => {
      const top = y(v), h = m.t + ih - top;
      if (h <= 0) return '';
      const rr = Math.min(r, h, bw / 2);
      return `<path class="${cls}" d="M${x},${m.t + ih} V${top + rr} Q${x},${top} ${x + rr},${top} H${x + bw - rr} Q${x + bw},${top} ${x + bw},${top + rr} V${m.t + ih} Z"/>`;
    };
    const every = Math.ceil(turns.length / Math.max(1, Math.floor(iw / 44)));
    host.innerHTML = `<svg viewBox="0 0 ${W} ${H}" height="${H}" role="img" aria-label="Context sent versus whole conversation, per turn">
      <g class="grid">${ticks.map(v => `<line x1="${m.l}" x2="${W - m.r}" y1="${y(v)}" y2="${y(v)}"/>`).join('')}</g>
      <g class="axis">${ticks.map(v => `<text x="${m.l - 8}" y="${y(v) + 4}" text-anchor="end">${v >= 1000 ? (v / 1000) + 'k' : v}</text>`).join('')}
        ${turns.map((t, i) => i % every === 0 ? `<text x="${m.l + band * i + band / 2}" y="${H - 8}" text-anchor="middle">${i + 1}</text>` : '').join('')}</g>
      ${turns.map((t, i) => {
        const cx = m.l + band * i + band / 2;
        return `<g data-i="${i}">${bar(cx - bw - 1, t.context_tokens || 0, 'b1')}${bar(cx + 1, t.full_history_tokens || 0, 'b2')}<rect class="hit" x="${m.l + band * i}" y="${m.t}" width="${band}" height="${ih}"/></g>`;
      }).join('')}
    </svg><div class="vtip" id="vtip" hidden></div>`;
    const tip = $('#vtip', host);
    $$('g[data-i]', host).forEach(g => {
      const t = turns[+g.dataset.i];
      const show = () => {
        tip.hidden = false;
        tip.innerHTML = `<b>Turn ${+g.dataset.i + 1}</b> · ${App.when(t.created)}<br><span class="sw" style="background:var(--series-1)"></span>Context sent ${App.num(t.context_tokens)}<br><span class="sw" style="background:var(--series-2)"></span>Whole conversation ${App.num(t.full_history_tokens)}<br><span class="meta">${t.recalled} recalled · ${t.notes_written} written</span>`;
        const i = +g.dataset.i, sx = host.clientWidth / W;
        const right = (m.l + band * (i + 1)) * sx + 8, left = (m.l + band * i) * sx - 8;
        const tw = tip.offsetWidth || 190;
        tip.style.left = (right + tw < host.clientWidth ? right : Math.max(0, left - tw)) + 'px';
        tip.style.top = m.t + 'px';
        $$('g[data-i] path', host).forEach(p => p.style.opacity = p.parentNode === g ? 1 : 0.45);
      };
      const hide = () => { tip.hidden = true; $$('g[data-i] path', host).forEach(p => p.style.opacity = 1); };
      g.addEventListener('pointerenter', show);
      g.addEventListener('pointerleave', hide);
    });
    $('#viz-table').innerHTML = `<table class="tbl"><thead><tr><th>Turn</th><th>When</th><th class="num">Context sent</th><th class="num">Whole conversation</th><th class="num">Saved</th></tr></thead><tbody>
      ${turns.map((t, i) => `<tr><td>${i + 1}</td><td>${App.when(t.created)}</td><td class="num">${App.num(t.context_tokens)}</td><td class="num">${App.num(t.full_history_tokens)}</td><td class="num">${t.full_history_tokens ? Math.round((1 - t.context_tokens / t.full_history_tokens) * 100) + '%' : '–'}</td></tr>`).join('')}</tbody></table>`;
  },
};

App.pages.metrics = MetricsPage;
