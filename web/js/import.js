// Import: read past conversations with Claude (Claude Code transcripts on this computer, and a
// claude.ai export) into long-term memory. Pick what to import, watch it run, stop and resume,
// or forget what was imported.
const APP_NAME = { 'claude-code': 'Claude Code', 'claude.ai': 'claude.ai' };

const ImportPage = {
  mount(el) {
    this.el = el;
    this.sel = this.sel || new Set();
    this.seen = this.seen || new Set();
    this.open = this.open || new Set();
    this.known = this.known || new Set();
    el.insertAdjacentHTML('beforeend', `<div class="page-scroll"><div class="page-in">
      <div class="page-head">
        <div class="grow"><h1>Import</h1><p>Turn what you've told Claude before into memories, and add your GitHub repositories. From conversations, only what was said is read: your messages and Claude's replies, not tool output or file contents. Anything that looks like a password, key or token is removed before a model sees it.</p></div>
        <div class="row"><button id="im-refresh" data-busy="icon">${icon('refresh')} Refresh</button></div>
      </div>
      <div id="im-repos">${App.skeleton('rows', 1)}</div>
      <div id="im">${App.skeleton('rows', 3)}</div>
    </div></div>`);
    $('#im-refresh').onclick = () => App.busy($('#im-refresh'), () => Promise.all([this.refresh(), RepoCard.refresh()]));
    RepoCard.mount($('#im-repos'));
    this.refresh();
  },
  unmount() { RepoCard.unmount(); clearTimeout(this._t); this._t = null; this.el = null; },
  update() { this.refresh(); },

  async refresh(quiet = false) {
    try { this.d = await App.api('GET', '/api/import', undefined, { quiet }); }
    catch (e) { const b = $('#im'); if (b) b.innerHTML = `<div class="msg-err">${icon('alert')}<span class="grow">${esc(e.message)}</span></div>`; return; }
    if (!this.el) return;
    // new conversations with something to import start selected; the user's choices are kept
    for (const g of this.d.sources.groups) for (const c of g.conversations) {
      if (!this.seen.has(c.key)) { this.seen.add(c.key); if (c.new > 0) this.sel.add(c.key); }
      if (c.new === 0) this.sel.delete(c.key);
    }
    this.render();
    if (this.d.running) this.poll();
  },

  poll() {
    clearTimeout(this._t);
    this._t = setTimeout(async () => {
      if (!this.el || !document.contains(this.el)) return;
      const was = this.d?.running;
      await this.refresh(true);
      if (was && !this.d?.running) {
        const j = this.d.job || {};
        App.flash(j.status === 'done' ? `Import finished: ${j.notes.created} new memories` : j.status === 'paused' ? 'Import paused: usage limit reached' : `Import ${j.status}`, { bad: j.status === 'error' });
        App.poll();
      }
    }, 2000);
  },

  convs(app) { return this.d.sources.groups.filter(g => !app || g.app === app).flatMap(g => g.conversations); },

  estimate() {
    let convs = 0, parts = 0;
    for (const c of this.convs()) if (this.sel.has(c.key) && c.new > 0) { convs++; parts += c.parts; }
    return { convs, parts, calls: parts * 2, minutes: Math.max(1, Math.round(parts * 20 / 60)) };
  },

  render() {
    const box = $('#im');
    if (!box) return;
    const keepOpen = new Set($$('details.im-g[open]', box).map(d => d.dataset.g));
    if (keepOpen.size || $$('details.im-g', box).length) this.open = keepOpen;
    const d = this.d, src = d.sources, running = d.running;
    box.innerHTML = `${this.jobCard()}
      <div class="card">
        <div class="bench-head"><div class="grow"><h3>${icon('monitor')} Claude Code</h3>
          <p>${src.claude_code_found ? `Sessions saved on this computer in <span class="mono">${esc(src.claude_code_root)}</span>. Test runs in temporary folders and subagent transcripts are left out.` : `No Claude Code sessions were found in <span class="mono">${esc(src.claude_code_root)}</span>.`}</p></div></div>
        ${this.groups('claude-code')}
      </div>
      <div class="card">
        <div class="bench-head"><div class="grow"><h3>${icon('chat')} claude.ai</h3>
          <p>Your web and app chats live on Anthropic's servers. To bring them here: in claude.ai open <b>Settings → Privacy → Export data</b>. You get an email with download links: download <b>conversations-000.zip</b> (and any further conversations parts) while signed in, then add the files here.</p></div>
          <div class="row"><label class="btn-like" id="im-up-lbl"><input type="file" id="im-file" accept=".zip,.json,application/zip,application/json" multiple hidden>${icon('download')} Add export file</label></div></div>
        <div id="im-drop" class="im-drop">Drop the export zip here, or put it in <span class="mono">data/imports/uploads</span></div>
        ${src.uploads.length ? `<div class="im-ups">${src.uploads.map(u => `<div class="im-up">${icon('folder')}<span class="grow"><b>${esc(u.name)}</b> <span class="meta">${(u.size / 1048576).toFixed(1)} MB · ${u.conversations ? `${App.num(u.conversations)} conversation${u.conversations === 1 ? '' : 's'}` : 'no conversations in this file'}</span></span><button class="icon-btn" data-rmup="${esc(u.name)}" title="Remove file" aria-label="Remove ${esc(u.name)}"${running ? ' disabled' : ''}>${icon('trash')}</button></div>`).join('')}</div>` : ''}
        ${this.groups('claude.ai')}
      </div>
      ${this.actionBar()}`;
    this.wire(box);
  },

  jobCard() {
    const j = this.d.job;
    if (!j) return '';
    const p = j.parts, pct = p.total ? Math.round(p.done / p.total * 100) : 100;
    const chip = { running: ['accent', 'Importing'], done: ['good', 'Finished'], stopped: ['', 'Stopped'], paused: ['warn', 'Paused'], error: ['bad', 'Failed'] }[j.status] || ['', j.status];
    const n = j.notes;
    const tile = (lbl, val, sub = '') => `<div class="tile"><span class="lbl">${lbl}</span><span class="val">${val}</span><span class="sub">${sub}</span></div>`;
    const left = this.convs().filter(c => c.new > 0 && this.sel.has(c.key)).length;
    const logIcon = { created: 'plusnote', merged: 'merge', superseded: 'replace', failed: 'alert' };
    const log = [...j.log].reverse().slice(0, 14);
    return `<div class="card im-job">
      <div class="bench-head"><div class="grow"><h3>Import <span class="chip ${chip[0]}">${chip[1]}</span></h3>
        <p>${j.mode === 'demo' ? 'Demo engine (offline rules)' : `${esc(j.model)}${j.mode === 'subscription' ? ' through your Claude subscription' : ' with your API key'}`} · started ${App.when(j.started)}${j.finished ? ` · took ${App.ms((j.finished - j.started) * 1000)}` : ''}</p></div>
        <div class="row">${this.d.running ? `<button id="im-stop">${icon('stop')} Stop</button>` : left && j.status !== 'done' ? `<button class="primary" id="im-resume">${icon('play')} Resume</button>` : ''}</div></div>
      ${j.error ? `<div class="msg-err" style="margin-bottom:12px">${icon('alert')}<span class="grow">${esc(j.error)}${j.status === 'paused' ? ' Everything imported so far is kept. Resume once your limit resets.' : ''}</span></div>` : ''}
      <div class="bench-prog"><div class="bar"><i style="width:${pct}%"></i></div><span>${p.done} of ${p.total} part${p.total === 1 ? "" : "s"} · ${j.conversations.done} of ${j.conversations.total} conversation${j.conversations.total === 1 ? "" : "s"}${p.failed ? ` · ${p.failed} failed` : ''}</span></div>
      ${j.current.length ? `<div class="im-cur">${j.current.map(c => `<div><span class="dot run"></span><span class="grow"><b>${esc(c.title)}</b> <span class="meta">${esc(APP_NAME[c.app])} · ${esc(c.project)} · part ${c.part} of ${c.parts} · ${esc(c.step || '')}</span></span></div>`).join('')}</div>` : ''}
      <div class="tiles">
        ${tile('New memories', App.num(n.created), `${App.num(n.links)} links made`)}
        ${tile('Merged', App.num(n.merged), 'added to a note that said the same')}
        ${tile('Replaced', App.num(n.superseded), 'older facts marked outdated')}
        ${tile('Skipped', App.num(n.skipped), 'nothing new')}
        ${j.mode !== 'demo' ? tile('Tokens', App.num(j.tokens.input + j.tokens.output), `${App.num(j.tokens.input)} in · ${App.num(j.tokens.output)} out`) : ''}
      </div>
      ${log.length ? `<div class="im-log">${log.map(l => `<div class="im-ev ${l.type}">${icon(logIcon[l.type] || 'info')}<span class="grow">${l.id ? `<a href="#" data-note="${esc(l.id)}">${esc(l.title || '')}</a>` : `<b>${esc(l.conversation)}</b>, part ${l.part}: ${esc(l.error || '')}`}${l.id ? ` <span class="meta">${l.type === 'merged' ? 'merged · ' : l.type === 'superseded' ? 'outdated by a newer note · ' : l.links ? `${l.links} link${l.links === 1 ? '' : 's'} · ` : ''}${esc(l.conversation || '')}</span>` : ''}</span></div>`).join('')}</div>` : ''}
    </div>`;
  },

  groups(app) {
    const gs = this.d.sources.groups.filter(g => g.app === app);
    if (!gs.length) return app === 'claude.ai' ? '' : '<div class="insp-empty">Nothing to import.</div>';
    const running = this.d.running;
    return `<div class="im-groups">${gs.map(g => {
      const id = `${g.app}:${g.project}`;
      const cs = g.conversations, fresh = cs.filter(c => c.new > 0);
      const on = fresh.filter(c => this.sel.has(c.key)).length;
      const turns = cs.reduce((a, c) => a + c.turns, 0), newTurns = fresh.reduce((a, c) => a + c.new, 0);
      const notes = cs.reduce((a, c) => a + c.notes, 0);
      const state = !fresh.length ? `<span class="chip good">${icon('check')} Imported</span>` : notes ? `<span class="chip warn">${newTurns} new message${newTurns === 1 ? '' : 's'}</span>` : '';
      if (!this.known.has(id)) { this.known.add(id); if (gs.length === 1) this.open.add(id); }   // a source's only project starts open
      return `<details class="im-g" data-g="${esc(id)}"${this.open.has(id) ? ' open' : ''}>
        <summary><input type="checkbox" data-group="${esc(id)}" aria-label="Import ${esc(g.project)}" ${on && on === fresh.length ? 'checked' : ''} ${!fresh.length || running ? 'disabled' : ''}>
          <span class="grow"><b>${esc(g.project)}</b> <span class="meta">${cs.length} conversation${cs.length === 1 ? '' : 's'} · ${App.num(turns)} message${turns === 1 ? '' : 's'} from you${notes ? ` · ${App.num(notes)} memories` : ''}</span></span>${state}${icon('down', 'chev')}</summary>
        <div class="im-cs">${cs.map(c => `<label class="im-c${c.new ? '' : ' done'}"><input type="checkbox" data-key="${esc(c.key)}" ${this.sel.has(c.key) ? 'checked' : ''} ${!c.new || running ? 'disabled' : ''}>
          <span class="grow">${esc(c.title)}</span><span class="meta">${App.when(c.started)}</span><span class="meta num">${c.new ? (c.done ? `${c.new} new of ${c.turns}` : `${c.turns} msg`) : `${c.notes} memor${c.notes === 1 ? 'y' : 'ies'}`}</span></label>`).join('')}</div>
      </details>`;
    }).join('')}</div>`;
  },

  actionBar() {
    const e = this.estimate(), d = this.d, imported = d.sources.imported_notes;
    const mode = d.mode;
    const what = mode === 'demo' ? 'Demo mode: notes are built by simple offline rules, so they are rough. Connect Claude in Settings for real notes.'
      : mode === 'subscription' ? `About ${App.num(e.calls)} calls to your memory model through your Claude subscription, roughly ${e.minutes} min. Costs nothing extra, but uses part of your usage limits.`
      : `About ${App.num(e.calls)} calls to your memory model with your API key, roughly ${e.minutes} min. This is billed to your API account.`;
    return `<div class="card im-bar">
      <div class="grow"><b>${e.convs ? `${App.num(e.convs)} conversation${e.convs === 1 ? '' : 's'} selected · ${App.num(e.parts)} part${e.parts === 1 ? '' : 's'}` : 'Nothing selected'}</b>
        <div class="meta">${e.convs ? what : 'Tick conversations above that have something new to import.'}</div></div>
      <div class="row">
        ${imported ? `<button class="danger" id="im-forget"${d.running ? ' disabled' : ''}>${icon('trash')} Forget imported (${App.num(imported)})</button>` : ''}
        <button class="primary" id="im-start" ${!e.convs || d.running ? 'disabled' : ''}>${icon('play')} Import</button>
      </div></div>`;
  },

  wire(box) {
    hydrateIcons(box);
    $$('input[data-key]', box).forEach(cb => cb.onchange = () => { cb.checked ? this.sel.add(cb.dataset.key) : this.sel.delete(cb.dataset.key); this.render(); });
    $$('input[data-group]', box).forEach(cb => {
      const g = this.d.sources.groups.find(x => `${x.app}:${x.project}` === cb.dataset.group);
      const fresh = g.conversations.filter(c => c.new > 0);
      const on = fresh.filter(c => this.sel.has(c.key)).length;
      cb.indeterminate = on > 0 && on < fresh.length;
      cb.onclick = ev => ev.stopPropagation();                       // don't open/close the group
      cb.onchange = () => { for (const c of fresh) cb.checked ? this.sel.add(c.key) : this.sel.delete(c.key); this.render(); };
    });
    $$('[data-note]', box).forEach(a => a.onclick = ev => { ev.preventDefault(); NoteView.open(a.dataset.note); });
    $$('[data-rmup]', box).forEach(b => b.onclick = async () => {
      if (!await App.ask({ title: 'Remove this export file?', text: 'Memories already imported from it stay.', okText: 'Remove', danger: true })) return;
      try { await App.busy(b, () => App.api('DELETE', `/api/import/uploads/${encodeURIComponent(b.dataset.rmup)}`)); this.refresh(); } catch (e) { App.flash(e.message, { bad: true }); }
    });
    const start = $('#im-start', box);
    if (start) start.onclick = () => this.start([...this.sel]);
    const resume = $('#im-resume', box);
    if (resume) resume.onclick = () => this.start([...this.sel], true);
    const stop = $('#im-stop', box);
    if (stop) stop.onclick = async () => { try { await App.busy(stop, () => App.api('POST', '/api/import/stop')); this.refresh(); } catch (e) { App.flash(e.message, { bad: true }); } };
    const forget = $('#im-forget', box);
    if (forget) forget.onclick = async () => {
      if (!await App.ask({ title: 'Forget everything imported?', text: `${App.num(this.d.sources.imported_notes)} memories created by imports are deleted. Memories from your chats here stay. You can import again afterwards.`, okText: 'Forget', danger: true })) return;
      try { const r = await App.busy(forget, () => App.api('POST', '/api/import/forget', { keys: null })); App.flash(`Forgot ${r.notes} memories`); App.poll(); this.refresh(); } catch (e) { App.flash(e.message, { bad: true }); }
    };
    const file = $('#im-file', box);
    file.onchange = () => { this.upload([...file.files]); file.value = ''; };
    const drop = $('#im-drop', box);
    drop.ondragover = ev => { ev.preventDefault(); drop.classList.add('over'); };
    drop.ondragleave = () => drop.classList.remove('over');
    drop.ondrop = ev => { ev.preventDefault(); drop.classList.remove('over'); this.upload([...ev.dataTransfer.files]); };
  },

  async upload(files) {
    for (const f of files) {
      if (!/\.(zip|json)$/i.test(f.name)) { App.flash(`${f.name}: expected the .zip from the claude.ai export`, { bad: true }); continue; }
      const drop = $('#im-drop');
      if (drop) { drop.classList.add('reading'); drop.innerHTML = `<span class="spinner"></span> Reading ${esc(f.name)}…`; }
      try {
        const r = await fetch(`/api/import/upload?name=${encodeURIComponent(f.name)}`, { method: 'POST', body: f, headers: { 'Content-Type': 'application/octet-stream' } });
        const j = await r.json().catch(() => ({}));
        if (!r.ok) throw new Error(j.detail || `${r.status} ${r.statusText}`);
        App.flash(`${j.name}: ${j.conversations} conversation${j.conversations === 1 ? '' : 's'} found`);
      } catch (e) { App.flash(e.message === 'Failed to fetch' ? "Can't reach the server." : e.message, { bad: true }); }
    }
    this.refresh();
  },

  async start(keys, resume = false) {
    const e = this.estimate();
    if (!resume && this.d.mode !== 'demo') {
      const ok = await App.ask({ title: `Import ${e.convs} conversation${e.convs === 1 ? '' : 's'}?`, text: `This makes about ${e.calls} calls to your memory model and takes roughly ${e.minutes} min. ${this.d.mode === 'subscription' ? 'It uses part of your subscription\'s usage limits.' : 'It is billed to your API account.'} You can keep chatting meanwhile, and stop at any time: what's imported stays.`, okText: 'Import' });
      if (!ok) return;
    }
    try {
      await App.busy($(resume ? '#im-resume' : '#im-start'), () => App.api('POST', '/api/import/start', { keys }));
      this.refresh();
    } catch (err) { App.flash(err.message, { bad: true }); }
  },
};
App.pages.import = ImportPage;
