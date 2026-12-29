// Long-term memory: the note viewer (side drawer, used everywhere) and the Memory page
// (browse, search, test recall, add by hand, sleep/consolidate, reindex, reset).
const KIND_HELP = {
  episodic: 'An event that happened at a time',
  semantic: 'A lasting fact',
  procedural: 'How something is done, or how the user wants things done',
};

const PAGE_SIZE = 60;                 // notes fetched and drawn per page of the list

const NoteView = {
  async open(id) {
    // the drawer opens at once with a placeholder, and fills in when the note arrives
    const key = 'note:' + id;
    App.openViewer({ title: 'Loading…', key, html: App.skeleton('doc') });
    let n;
    try { n = await App.api('GET', `/api/memory/notes/${encodeURIComponent(id)}`); }
    catch (e) {
      if (App.viewerStack.at(-1)?.key === key) App.viewerBack();
      return App.flash(e.status === 404 ? 'That memory no longer exists (it was deleted or merged).' : e.message, { bad: true });
    }
    if (App.viewerStack.at(-1)?.key !== key) return;          // closed, or another note opened meanwhile
    const strength = Math.min(1, n.effective_strength / 2);
    const linkBtn = l => `<button class="nv-link" data-note="${l.id}">${icon('link')}<span style="flex:1;color:var(--ink)"><b>${esc(l.title || l.id)}</b>${l.why ? `<br><span>${esc(l.why)}</span>` : ''}</span></button>`;
    const html = `
      <div class="row"><span class="kind ${n.kind}" title="${KIND_HELP[n.kind]}">${n.kind}</span>${n.tags.map(t => `<span class="chip">${esc(t)}</span>`).join('')}${n.superseded_by ? `<button class="chip warn" data-note="${n.superseded_by}">Outdated${n.replaced_on ? ` since ${App.when(n.replaced_on)}` : ''}: replaced by a newer note →</button>` : ''}</div>
      <div class="nv-content" id="nv-content">${esc(n.content)}</div>
      ${n.context ? `<div class="meta" style="font-size:13px">${icon('info')} ${esc(n.context)}</div>` : ''}
      <div class="nv-sec"><h4>Strength</h4>
        <div class="bar s" title="${n.effective_strength}"><i style="width:${Math.max(2, strength * 100)}%"></i></div>
        <div class="meta" style="margin-top:6px">${n.effective_strength < 0.1 ? 'Faded: rarely recalled unless strongly cued.' : n.effective_strength > 1.2 ? 'Strong: recalled often.' : 'Normal.'} Recalled ${n.access_count} time${n.access_count === 1 ? '' : 's'}, last ${App.when(n.last_accessed)}. Importance ${Math.round(n.importance * 100)}%.</div>
      </div>
      <div class="nv-sec"><h4>Links (${n.links.length})</h4>${n.links.length ? `<div class="nv-links">${n.links.map(linkBtn).join('')}</div>` : '<div class="meta">No links yet. Related notes link here as they are written.</div>'}</div>
      ${n.backlinks.length ? `<div class="nv-sec"><h4>Linked from (${n.backlinks.length})</h4><div class="nv-links">${n.backlinks.map(linkBtn).join('')}</div></div>` : ''}
      <div class="nv-sec"><h4>Details</h4><dl class="nv-grid">
        <dt>Keywords</dt><dd>${n.keywords.map(esc).join(', ') || '–'}</dd>
        <dt>Created</dt><dd>${App.when(n.created)}</dd>
        <dt>Updated</dt><dd>${App.when(n.updated)}</dd>
        <dt>From</dt><dd>${n.origin?.via === 'mcp' ? `Saved by an agent${n.origin.project ? ` in ${esc(n.origin.project)}` : ''}${n.origin.date ? `, ${App.when(n.origin.date)}` : ''}` : n.origin?.via === 'sleep' ? `Drawn during sleep from ${(n.origin.from || []).length} events` : n.origin?.via === 'reflection' ? `Learned by reflection${n.origin.project ? `, for ${esc(n.origin.project)}` : ''}${n.origin.date ? `, ${App.when(n.origin.date)}` : ''}` : n.origin?.via === 'troubleshooting' ? `Troubleshooting case ${esc(n.origin.case || '')}${n.origin.project ? ` · ${esc(n.origin.project)}` : ''}` : n.origin?.app ? `${n.origin.app === 'claude-code' ? 'Claude Code' : 'claude.ai'}${n.origin.project && n.origin.project !== 'claude.ai' ? ` · ${esc(n.origin.project)}` : ''} · “${esc(n.origin.conversation || '')}”${n.origin.date ? `, ${App.when(n.origin.date)}` : ''} <a href="#/import">(imported)</a>` : n.source_chat === 'manual' ? 'Added by hand' : n.source_chat ? `<a href="#/chat/${n.source_chat}">a chat</a>` : '–'}</dd>
        <dt>File</dt><dd class="mono">${esc(n.path)}</dd>
      </dl></div>
      ${n.history.length ? `<div class="nv-sec"><h4>History</h4><div class="hist">${n.history.map(h => `<div><span class="meta">${App.when(h.at)}</span> · ${esc(h.what)}${h.before ? `<details><summary>Text before</summary><p>${esc(h.before)}</p></details>` : ''}</div>`).join('')}</div></div>` : ''}
      <div class="nv-sec"><details><summary class="meta" style="cursor:pointer">The markdown file</summary><pre class="raw">${esc(n.markdown)}</pre></details></div>`;
    App.openViewer({
      title: n.title || n.id, key: 'note:' + n.id, html,
      actions: `<button class="icon-btn" id="nv-copy" title="Copy id" aria-label="Copy note id">${icon('copy')}</button><button class="icon-btn" id="nv-edit" title="Edit" aria-label="Edit note">${icon('edit')}</button><button class="icon-btn" id="nv-del" title="Delete" aria-label="Delete note">${icon('trash')}</button>`,
      onMount: (root, acts) => {
        $$('[data-note]', root).forEach(b => b.onclick = () => NoteView.open(b.dataset.note));
        $('#nv-copy', acts).onclick = () => App.copy(n.id);
        $('#nv-del', acts).onclick = async () => {
          if (!await App.ask({ title: 'Delete this memory?', text: `“${n.title}” will be deleted, and links to it removed from other notes.`, okText: 'Delete', danger: true })) return;
          try {
            await App.busy($('#nv-del', acts), () => App.api('DELETE', `/api/memory/notes/${n.id}`));
            App.flash('Memory deleted');
            App.viewerStack.pop();
            App.viewerStack.length ? App._renderViewer() : App.closeViewer();
            App.poll();
            App.page?.refresh?.();
          } catch (e) { App.flash(e.message, { bad: true }); }
        };
        $('#nv-edit', acts).onclick = () => NoteView.edit(n, root);
      },
    });
  },

  edit(n, root) {
    root.innerHTML = `
      <label class="field"><span>Title</span><input id="ne-title" value="${esc(n.title)}" maxlength="120"></label>
      <label class="field"><span>Content</span><textarea id="ne-content" rows="6">${esc(n.content)}</textarea></label>
      <div class="field-row">
        <label class="field"><span>Kind</span><select id="ne-kind">${['episodic', 'semantic', 'procedural'].map(k => `<option${k === n.kind ? ' selected' : ''}>${k}</option>`).join('')}</select></label>
        <label class="field"><span>Tags</span><input id="ne-tags" value="${esc(n.tags.join(', '))}" placeholder="comma separated"></label>
      </div>
      <label class="field"><span>Context</span><input id="ne-context" value="${esc(n.context)}"></label>
      <div class="row end"><button id="ne-cancel">Cancel</button><button class="primary" id="ne-save">Save</button></div>`;
    $('#ne-content', root).focus();
    $('#ne-cancel', root).onclick = () => NoteView.open(n.id);
    $('#ne-save', root).onclick = async () => {
      const content = $('#ne-content', root).value.trim();
      if (!content) return App.flash("The note can't be empty.", { bad: true });
      try {
        await App.busy($('#ne-save', root), () => App.api('PATCH', `/api/memory/notes/${n.id}`, {
          title: $('#ne-title', root).value, content, kind: $('#ne-kind', root).value,
          tags: $('#ne-tags', root).value.split(',').map(s => s.trim()).filter(Boolean), context: $('#ne-context', root).value,
        }));
        App.flash('Saved');
        NoteView.open(n.id);
        App.page?.refresh?.();
      } catch (e) { App.flash(e.message, { bad: true }); }
    };
  },
};

const MemoryPage = {
  q: '', kind: '', sort: 'recent',
  mount(el, param) {
    this.el = el;
    if (param) setTimeout(() => NoteView.open(param));
    el.insertAdjacentHTML('beforeend', `<div class="page-scroll"><div class="page-in">
      <div class="page-head">
        <div class="grow"><h1>Long-term memory</h1><p>Every note is a markdown file that links to related notes. The agent writes, links and updates them after each exchange.</p></div>
        <div class="row">
          <button id="m-add">${icon('plusnote')} Add memory</button>
          <span class="menu-host"><button id="m-sleep" aria-haspopup="menu" aria-expanded="false" title="Consolidate memory">${icon('sleep')} Sleep ${icon('down')}</button></span>
          <span class="menu-host"><button class="icon-btn" id="m-more" aria-label="More memory actions" aria-haspopup="menu" aria-expanded="false">${icon('more')}</button></span>
        </div>
      </div>
      <div class="tester">
        <div class="row"><b style="font-size:14px">Test recall</b><span class="meta">What would the agent remember for this message? (Doesn't change strengths.)</span></div>
        <div class="row"><input type="search" id="m-test" placeholder="e.g. What do you know about my family?" aria-label="Recall test query"><button id="m-test-go" class="primary">Recall</button></div>
        <div id="m-test-out"></div>
      </div>
      <details class="reflect" id="m-reflect"${this.reflectOpen ? ' open' : ''}>
        <summary>${icon('evolve')}<b>Reflection</b><span class="meta grow" id="m-reflect-line">Looking…</span>${icon('down', 'fold')}</summary>
        <div id="m-reflect-body"></div>
      </details>
      <div class="toolbar">
        <div class="search">${icon('search')}<input type="search" id="m-q" placeholder="Search notes" aria-label="Search notes" value="${esc(this.q)}"></div>
        <div class="seg" role="group" aria-label="Kind">${[['', 'All'], ['episodic', 'Episodic'], ['semantic', 'Semantic'], ['procedural', 'Procedural']].map(([k, l]) => `<button type="button" data-k="${k}" aria-pressed="${this.kind === k}" title="${KIND_HELP[k] || 'Every kind'}">${l}</button>`).join('')}</div>
        <select id="m-sort" aria-label="Sort">${[['recent', 'Newest'], ['strength', 'Strongest'], ['accessed', 'Recently recalled'], ['links', 'Most linked'], ['title', 'Title']].map(([v, l]) => `<option value="${v}"${v === this.sort ? ' selected' : ''}>${l}</option>`).join('')}</select>
      </div>
      <div id="m-count" class="meta" style="margin-bottom:10px"></div>
      <div id="m-list">${App.skeleton('cards', 9)}</div>
    </div></div>`);
    $('#m-q').oninput = () => { clearTimeout(this._t); this._t = setTimeout(() => { this.q = $('#m-q').value; this.refresh(); }, 200); };
    $$('.seg button', el).forEach(b => b.onclick = () => { this.kind = b.dataset.k; $$('.seg button', el).forEach(x => x.setAttribute('aria-pressed', x === b)); this.refresh(); });
    $('#m-sort').onchange = e => { this.sort = e.target.value; this.refresh(); };
    $('#m-add').onclick = () => this.add();
    $('#m-sleep').onclick = e => App.menu(e.currentTarget, [
      { label: 'Light sleep', sub: 'Merge duplicates, link close notes. No model.', icon: 'sleep', run: () => this.sleep(false) },
      { label: 'Deep sleep', sub: 'Also reflect, turn events into lasting facts and retire contradicted ones. A few memory-model calls.', icon: 'spark', run: () => this.sleep(true) },
      { label: 'Reflect', sub: 'Look back at recent answers: which notes helped or misled, and what your corrections teach. Part of deep sleep too.', icon: 'evolve', run: () => this.reflect() },
    ]);
    $('#m-more').onclick = e => App.menu(e.currentTarget, [
      { label: 'Rebuild index from files', sub: 'After editing the markdown files by hand', icon: 'refresh', run: () => this.reindex() },
      { label: 'Copy notes folder path', icon: 'folder', run: () => App.copy(App.status?.notes_dir || '') },
      { sep: true },
      { label: 'Erase all memory…', icon: 'trash', danger: true, run: () => this.reset() },
    ]);
    const test = () => this.test();
    $('#m-test-go').onclick = test;
    $('#m-test').onkeydown = e => { if (e.key === 'Enter') { e.preventDefault(); test(); } };
    $('#m-reflect').ontoggle = e => { this.reflectOpen = e.target.open; };
    this.refresh();
    this.loadReflection();
  },

  // ---- reflection: what Brain learned from looking back at how it did ----
  async loadReflection() {
    const line = $('#m-reflect-line');
    if (!line) return;
    let v;
    try { v = await App.api('GET', '/api/memory/reflection'); }
    catch (e) { line.textContent = e.message; return; }
    if (!document.contains(line)) return;
    const s = (n, one, many = one + 's') => `${n.toLocaleString('en-US')} ${n === 1 ? one : many}`;
    const last = v.journal[0];
    line.textContent = last ? `${s(v.lessons.length, 'lesson')}, ${s(v.gaps.length, 'open question')}. Last looked back ${App.when(last.at)}.`
      : v.lessons.length ? s(v.lessons.length, 'lesson') : 'Brain looks back once a day at how its notes did and learns from your corrections. Nothing yet.';
    const noteBtn = x => `<button class="rf-note" data-note="${x.id}">${esc(x.title)}</button>`;
    const entry = e => {
      const bits = [];
      if (e.helped) bits.push(`${s(e.helped, 'note')} helped`);
      if (e.misled) bits.push(`${s(e.misled, 'note')} misled`);
      if (e.gaps.length) bits.push(`${s(e.gaps.length, 'question')} without an answer`);
      const rows = [...e.lessons.map(x => `<li>${x.updated ? 'Sharpened' : 'Learned'} ${noteBtn(x)}</li>`),
        ...e.weakened.map(x => `<li>Weakened ${noteBtn(x)}${x.why ? `: ${esc(x.why)}` : ''}</li>`),
        ...e.answered.map(x => `<li>“${esc(x.question)}” is now answered by ${noteBtn(x)}</li>`)];
      return `<div class="rf-entry"><div><b>${App.when(e.at)}</b> <span class="meta">${s(e.read, 'exchange')} read${bits.length ? ': ' + bits.join(', ') : ''}</span></div>
        ${e.summary ? `<p>${esc(e.summary)}</p>` : ''}${rows.length ? `<ul>${rows.join('')}</ul>` : ''}${e.error ? `<p class="meta">Stopped early: ${esc(e.error)}. The rest is read next time.</p>` : ''}</div>`;
    };
    const body = $('#m-reflect-body');
    body.innerHTML = `
      <section><h4>Lessons</h4>${v.lessons.length ? `<p class="meta">Every new session and chat starts with the strongest of these that apply to it.</p><div class="rf-list">${v.lessons.map(x => `<button class="rf-lesson" data-note="${x.id}"><b>${esc(x.title)}</b><span>${esc(x.content)}</span><span class="chip">${esc(x.project || 'everywhere')}</span></button>`).join('')}</div>` : '<p class="meta">None yet. When you correct the same thing twice, or say “always” or “from now on”, it becomes a lesson.</p>'}</section>
      ${v.gaps.length ? `<section><h4>What I couldn’t answer</h4><div class="rf-list">${v.gaps.map(g => `<div class="rf-gap"><span class="grow">${esc(g.question)}</span><button data-answer="${g.id}">Answer</button><button class="icon-btn" data-drop="${g.id}" title="Not important" aria-label="Remove this question">${icon('x')}</button></div>`).join('')}</div></section>` : ''}
      ${v.journal.length ? `<section><h4>Journal</h4>${v.journal.map(entry).join('')}</section>` : ''}
      <div class="row"><button id="m-reflect-now"${v.running ? ' disabled' : ''}>${v.running ? '<span class="spinner"></span> Reflecting…' : `${icon('evolve')} Reflect now`}</button><span class="meta">${v.waiting ? `${s(v.waiting, 'exchange')} waiting to be read` : 'Everything so far has been read'}</span></div>`;
    $$('[data-note]', body).forEach(b => b.onclick = () => NoteView.open(b.dataset.note));
    $('#m-reflect-now').onclick = () => this.reflect();
    $$('[data-drop]', body).forEach(b => b.onclick = () => this.dropGap(b.dataset.drop));
    $$('[data-answer]', body).forEach(b => b.onclick = () => this.answerGap(v.gaps.find(g => g.id === b.dataset.answer)));
  },

  async dropGap(id) {
    try { await App.api('DELETE', `/api/memory/reflection/gaps/${id}`); }
    catch (e) { if (e.status !== 404) App.flash(e.message, { bad: true }); }
    this.loadReflection();
  },

  async answerGap(g) {
    const text = await App.ask({ title: g.question, text: 'Your answer becomes a note.', input: true, textarea: true, okText: 'Save' });
    if (text === null) return;
    if (!text.trim()) return App.flash('The answer is empty.', { bad: true });
    try {
      await App.api('POST', '/api/memory/notes', { content: `Answer to the question “${g.question.replace(/[?\s]+$/, '')}”: ${text.trim()}` });
      App.flash('Remembered');
      App.poll(); this.refresh();
    } catch (e) { return App.flash(e.message, { bad: true }); }
    this.dropGap(g.id);
  },

  async reflect() {
    const box = $('#m-reflect'), b = $('#m-reflect-now');
    box.open = true;
    if (b) { b.disabled = true; b.innerHTML = '<span class="spinner"></span> Reflecting…'; }
    $('#m-reflect-line').textContent = 'Looking back at recent answers…';
    try {
      const r = await App.api('POST', '/api/memory/reflect');
      const n = r.lessons?.length || 0;
      App.flash(r.skipped || (!r.read ? 'Nothing new to look back at' : `Read ${r.read} exchange${r.read === 1 ? '' : 's'}: ${n} lesson${n === 1 ? '' : 's'}, ${r.misled} note${r.misled === 1 ? '' : 's'} misled`));
      App.poll(); this.refresh();
    } catch (e) { App.flash(e.message, { bad: true }); }
    this.loadReflection();
  },

  unmount() { this._io?.disconnect(); },
  update(param) { this.refresh(); if (param) NoteView.open(param); },
  onStatus(s) { if (this._lastCount !== undefined && s.notes !== this._lastCount) this.refresh(); },

  async refresh() {
    const list = $('#m-list');
    if (!list) return;
    let data;
    const seq = this._seq = (this._seq || 0) + 1;              // typing fast: only the last answer counts
    if (!list.querySelector('.skel-wrap')) list.classList.add('refreshing');
    const page = offset => App.api('GET', `/api/memory/notes?q=${encodeURIComponent(this.q)}&kind=${this.kind}&sort=${this.sort}&limit=${PAGE_SIZE}&offset=${offset}`);
    try { data = await page(0); }
    catch (e) { if (seq === this._seq) { list.classList.remove('refreshing'); list.innerHTML = `<div class="msg-err">${icon('alert')}<span class="grow">${esc(e.message)}</span></div>`; } return; }
    if (seq !== this._seq || !document.contains(list)) return;
    list.classList.remove('refreshing');
    this._lastCount = data.total;
    const num = n => n.toLocaleString('en-US');
    $('#m-count').textContent = data.total ? (data.matched === data.total ? `${num(data.total)} note${data.total === 1 ? '' : 's'}` : `${num(data.matched)} of ${num(data.total)} notes`) : '';
    if (!data.total) {
      list.innerHTML = `<div class="empty-state">${icon('brain')}<h3>No memories yet</h3><p>Chat with the agent and tell it about yourself, or add a memory by hand. Notes appear here as they are written.</p><div class="row"><a href="#/chat"><button class="primary">Start chatting</button></a><button id="m-add2">Add memory</button></div></div>`;
      $('#m-add2').onclick = () => this.add();
      return;
    }
    if (!data.notes.length) { list.innerHTML = `<div class="empty-state">${icon('search')}<h3>No notes match</h3><p>Try other words or another kind.</p></div>`; return; }
    // One page of notes now, and the next when the end of the list scrolls into view.
    list.innerHTML = '<div class="notes-grid"></div><div class="more-sentinel"></div>';
    const grid = list.firstChild, sentinel = list.lastChild;
    const have = new Set();
    let offset = 0;
    const draw = batch => {
      offset += batch.length;
      const fresh = batch.filter(n => !have.has(n.id));        // a note saved meanwhile shifts the pages by one
      fresh.forEach(n => have.add(n.id));
      grid.insertAdjacentHTML('beforeend', fresh.map((n, j) => this.cardHTML(n, j)).join(''));
      $$('[data-note]:not([data-wired])', grid).forEach(b => { b.dataset.wired = '1'; b.onclick = () => NoteView.open(b.dataset.note); });
    };
    this._io?.disconnect();
    draw(data.notes);
    if (offset >= data.matched) return sentinel.remove();
    const next = async () => {
      this._io.disconnect();                                    // one page at a time
      sentinel.innerHTML = '<span class="spinner"></span>';
      let d;
      try { d = await page(offset); }
      catch (e) {
        if (seq !== this._seq) return;
        sentinel.innerHTML = `<div class="msg-err">${icon('alert')}<span class="grow">${esc(e.message)}</span><button type="button">Try again</button></div>`;
        $('button', sentinel).onclick = next;
        return;
      }
      if (seq !== this._seq || !document.contains(list)) return;
      sentinel.innerHTML = '';
      draw(d.notes);
      if (!d.notes.length || offset >= d.matched) sentinel.remove();
      else this._io.observe(sentinel);
    };
    this._io = new IntersectionObserver(es => { if (es.some(e => e.isIntersecting)) next(); }, { rootMargin: '600px' });
    this._io.observe(sentinel);
  },

  cardHTML(n, i) {
    return `
      <button class="ncard${n.superseded_by ? ' superseded' : ''}" data-note="${n.id}" style="animation-delay:${Math.min(i % PAGE_SIZE, 20) * 20}ms">
        <span class="nc-top"><span class="kind ${n.kind}">${n.kind}</span>${n.superseded_by ? '<span class="chip warn">outdated</span>' : ''}<span class="when">${App.ago(n.created)}</span></span>
        <h3>${esc(n.title || n.content.slice(0, 60))}</h3>
        <p>${esc(n.content)}</p>
        ${n.tags.length ? `<span class="tags">${n.tags.slice(0, 4).map(t => `<span class="chip">${esc(t)}</span>`).join('')}</span>` : ''}
        <span class="nc-foot"><span title="Strength">${icon('brain')}</span><span class="bar s"><i style="width:${Math.max(2, Math.min(1, n.effective_strength / 2) * 100)}%"></i></span><span>${icon('link')} ${n.links.length}</span></span>
      </button>`;
  },

  async test() {
    const q = $('#m-test').value.trim();
    const out = $('#m-test-out');
    if (!q) { out.innerHTML = '<div class="meta">Type a message to test.</div>'; return; }
    out.innerHTML = '<div class="meta" style="display:flex;align-items:center;gap:8px"><span class="dot run"></span><span class="shimmer">Recalling: cues, then links…</span></div>';
    try {
      const r = await App.busy($('#m-test-go'), () => App.api('POST', '/api/memory/search', { q }));
      out.innerHTML = r.items.length ? `<div class="meta" style="margin-bottom:8px">${r.items.length} recalled in ${App.ms(r.ms)}</div><div class="rc-list">${r.items.map((x, i) => ChatPage.rcardHTML(x, i)).join('')}</div>` : '<div class="meta">Nothing would be recalled for that.</div>';
      $$('[data-note]', out).forEach(b => b.onclick = () => NoteView.open(b.dataset.note));
    } catch (e) { out.innerHTML = `<div class="msg-err">${esc(e.message)}</div>`; }
  },

  async add() {
    const body = `<div class="seg" id="add-kind" role="group" aria-label="Kind" style="margin-bottom:12px">${[['', 'Auto'], ['episodic', 'Episodic'], ['semantic', 'Semantic'], ['procedural', 'Procedural']].map(([k, l]) => `<button type="button" data-k="${k}" aria-pressed="${k === ''}">${l}</button>`).join('')}</div>`;
    const p = App.ask({ title: 'Add a memory', text: 'Write it as you would tell the agent. It is turned into notes and linked like any other memory.', input: true, textarea: true, placeholder: 'e.g. My daughter Mia starts school on 3 September.', okText: 'Add', body });
    let kind = '';
    $$('#add-kind button').forEach(b => b.onclick = () => { kind = b.dataset.k; $$('#add-kind button').forEach(x => x.setAttribute('aria-pressed', x === b)); });
    const text = await p;
    if (text === null) return;
    if (!text.trim()) return App.flash('The memory is empty.', { bad: true });
    try {
      const b = $('#m-add');
      if (b) { b.disabled = true; b.innerHTML = `<span class="spinner"></span> Writing notes…`; }
      const r = await App.api('POST', '/api/memory/notes', { content: text, kind: kind || null })
        .finally(() => { const x = $('#m-add'); if (x) { x.disabled = false; x.innerHTML = `${icon('plusnote')} Add memory`; } });
      const c = r.events.filter(e => e.type === 'created').length;
      const m = r.events.filter(e => e.type === 'merged').length;
      App.flash(c ? `${c} note${c === 1 ? '' : 's'} added` : m ? 'Already known: merged into an existing note' : 'Nothing new to add');
      App.poll(); this.refresh();
    } catch (e) { App.flash(e.message, { bad: true }); }
  },

  async sleep(deep = false) {
    const b = $('#m-sleep');
    b.disabled = true;
    b.innerHTML = `<span class="spinner"></span> ${deep ? 'Deep sleep…' : 'Sleeping…'}`;
    try {
      const r = await App.api('POST', '/api/memory/consolidate', { deep });
      const parts = [];
      if (r.folded?.length) parts.push(`${r.folded.length} lasting fact${r.folded.length === 1 ? '' : 's'} drawn from events`);
      if (r.contradictions?.length) parts.push(`${r.contradictions.length} contradicted fact${r.contradictions.length === 1 ? '' : 's'} retired`);
      const c = r.counts;
      if (c.merged) parts.push(`merged ${c.merged} duplicate${c.merged === 1 ? '' : 's'}`);
      if (c.linked) parts.push(`found ${c.linked} new link${c.linked === 1 ? '' : 's'}`);
      if (c.faded) parts.push(`${c.faded} faded note${c.faded === 1 ? '' : 's'}`);
      if (r.reflection?.lessons) parts.push(`${r.reflection.lessons} lesson${r.reflection.lessons === 1 ? '' : 's'} learned`);
      if (r.reflection) this.loadReflection();
      App.flash((parts.length ? 'Sleep: ' + parts.join(', ') : 'Sleep: memory is already tidy') + (r.skipped ? ` (${r.skipped})` : ''));
      App.poll(); this.refresh();
    } catch (e) { App.flash(e.message, { bad: true }); }
    finally { b.disabled = false; b.innerHTML = `${icon('sleep')} Sleep ${icon('down')}`; }
  },

  async reindex() {
    try { const r = await App.api('POST', '/api/memory/reindex'); App.flash(`Indexed ${r.notes} note${r.notes === 1 ? '' : 's'}${r.errors.length ? `; ${r.errors.length} file(s) couldn't be read: ${r.errors.map(e => e[0]).join(', ')}` : ''}`, { bad: !!r.errors.length }); this.refresh(); App.poll(); }
    catch (e) { App.flash(e.message, { bad: true }); }
  },

  async reset() {
    const n = App.status?.notes || 0;
    const typed = await App.ask({ title: 'Erase all memory?', text: `All ${n} note${n === 1 ? '' : 's'} and their markdown files will be deleted, with their backup history. Chats stay. This can't be undone.\n\nType ERASE to confirm.`, input: true, placeholder: 'ERASE', okText: 'Erase everything', danger: true });
    if (typed === null) return;
    if (typed.trim() !== 'ERASE') return App.flash('Not erased: type ERASE to confirm.', { bad: true });
    try { await App.api('POST', '/api/memory/reset'); App.flash('Memory erased'); App.poll(); this.refresh(); }
    catch (e) { App.flash(e.message, { bad: true }); }
  },
};

App.pages.memory = MemoryPage;
