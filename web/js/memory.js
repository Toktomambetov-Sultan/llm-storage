// Long-term memory: the note viewer (side drawer, used everywhere) and the Memory page
// (browse, search, test recall, add by hand, sleep/consolidate, reindex, reset).
const KIND_HELP = {
  episodic: 'An event that happened at a time',
  semantic: 'A lasting fact',
  procedural: 'How something is done, or how the user wants things done',
};

const PAGE_SIZE = 60;                 // note cards drawn per page of the list

const NoteView = {
  async open(id, opts = {}) {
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
      <div class="row"><span class="kind ${n.kind}" title="${KIND_HELP[n.kind]}">${n.kind}</span>${n.tags.map(t => `<span class="chip">${esc(t)}</span>`).join('')}${n.review === 'pending' ? `<span class="chip new" title="Learned on its own from a Claude Code session or an agent; already used for recall">new · not reviewed</span>` : ''}${n.superseded_by ? `<button class="chip warn" data-note="${n.superseded_by}">Outdated${n.replaced_on ? ` since ${App.when(n.replaced_on)}` : ''}: replaced by a newer note →</button>` : ''}</div>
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
        <dt>From</dt><dd>${n.origin?.via === 'mcp' ? `Saved by an agent${n.origin.project ? ` in ${esc(n.origin.project)}` : ''}${n.origin.date ? `, ${App.when(n.origin.date)}` : ''}` : n.origin?.via === 'sleep' ? `Drawn during sleep from ${(n.origin.from || []).length} events` : n.origin?.via === 'troubleshooting' ? `Troubleshooting case ${esc(n.origin.case || '')}${n.origin.project ? ` · ${esc(n.origin.project)}` : ''}` : n.origin?.app ? `${n.origin.app === 'claude-code' ? 'Claude Code' : 'claude.ai'}${n.origin.project && n.origin.project !== 'claude.ai' ? ` · ${esc(n.origin.project)}` : ''} · “${esc(n.origin.conversation || '')}”${n.origin.date ? `, ${App.when(n.origin.date)}` : ''} <a href="#/import">(imported)</a>` : n.source_chat === 'manual' ? 'Added by hand' : n.source_chat ? `<a href="#/chat/${n.source_chat}">a chat</a>` : '–'}</dd>
        <dt>File</dt><dd class="mono">${esc(n.path)}</dd>
      </dl></div>
      ${n.history.length ? `<div class="nv-sec"><h4>History</h4><div class="hist">${n.history.map(h => `<div><span class="meta">${App.when(h.at)}</span> · ${esc(h.what)}${h.before ? `<details><summary>Text before</summary><p>${esc(h.before)}</p></details>` : ''}</div>`).join('')}</div></div>` : ''}
      <div class="nv-sec"><details><summary class="meta" style="cursor:pointer">The markdown file</summary><pre class="raw">${esc(n.markdown)}</pre></details></div>`;
    App.openViewer({
      title: n.title || n.id, key: 'note:' + n.id, html,
      actions: `${n.review === 'pending' ? `<button id="nv-keep" title="Keep: mark as reviewed">${icon('check')} Keep</button>` : ''}<button class="icon-btn" id="nv-copy" title="Copy id" aria-label="Copy note id">${icon('copy')}</button><button class="icon-btn" id="nv-edit" title="Edit" aria-label="Edit note">${icon('edit')}</button><button class="icon-btn" id="nv-del" title="Delete" aria-label="Delete note">${icon('trash')}</button>`,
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
        const keep = $('#nv-keep', acts);
        if (keep) keep.onclick = () => App.busy(keep, async () => {
          await App.api('POST', '/api/memory/review/approve', { ids: [n.id] });
          App.flash('Kept');
          NoteView.open(n.id);
          App.page?.refresh?.();
        });
        if (opts.edit) NoteView.edit(n, root);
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
      <div id="m-review" class="review-bar" hidden></div>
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
      { label: 'Deep sleep', sub: 'Also turn events into lasting facts and retire contradicted ones. A few memory-model calls.', icon: 'spark', run: () => this.sleep(true) },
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
    this.refresh();
  },

  // Notes learned on their own (Claude Code sessions in the background, agents over MCP) are used
  // right away and wait here until the user keeps, edits or deletes them.
  async refreshReview() {
    const bar = $('#m-review');
    if (!bar) return;
    let r;
    try { r = await App.api('GET', '/api/memory/review', undefined, { quiet: true }); } catch { return; }
    if (!document.contains(bar)) return;
    this._review = r;
    if (!r.count) { bar.hidden = true; if (this.reviewing) { this.reviewing = false; this.refresh(); } return; }
    bar.hidden = false;
    const one = r.count === 1;
    const what = `${one ? 'note' : 'notes'} Brain learned on ${one ? 'its' : 'their'} own since ${App.when(r.since)}`;
    bar.innerHTML = this.reviewing
      ? `<span class="grow"><span><b>To review:</b> ${r.count} ${what}. ${one ? 'It is' : 'They are'} already used for recall.</span></span>
         <button id="rv-all">${icon('check')} Keep ${one ? 'it' : 'all'}</button><button id="rv-close" class="ghost">Back to all notes</button>`
      : `<span class="grow">${icon('brain')}<span><b>${r.count} new</b> ${what}.</span></span><button id="rv-open" class="primary">Review</button>`;
    const open = $('#rv-open', bar), close = $('#rv-close', bar), all = $('#rv-all', bar);
    if (open) open.onclick = () => { this.reviewing = true; this.refresh(); };
    if (close) close.onclick = () => { this.reviewing = false; this.refresh(); };
    if (all) all.onclick = () => App.busy(all, async () => {
      const x = await App.api('POST', '/api/memory/review/approve', {});
      App.flash(`Kept ${x.approved} note${x.approved === 1 ? '' : 's'}`);
      this.reviewing = false; this.refresh();
    });
  },

  renderReview(list) {
    const notes = this._review?.notes || [];
    $('#m-count').textContent = '';
    if (!notes.length) { list.innerHTML = `<div class="empty-state">${icon('check')}<h3>Nothing to review</h3><p>Every note learned on its own has been looked at.</p></div>`; return; }
    list.innerHTML = `<div class="review-list">${notes.map((n, i) => `
      <div class="rv-item" data-id="${n.id}" style="animation-delay:${Math.min(i, 20) * 20}ms">
        <div class="rv-main" data-note="${n.id}" role="button" tabindex="0">
          <span class="nc-top"><span class="kind ${n.kind}">${n.kind}</span><span class="chip">${esc(n.source)}</span><span class="when">${App.ago(n.created)}</span></span>
          <h3>${esc(n.title || n.content.slice(0, 60))}</h3>
          <p>${esc(n.content)}</p>
        </div>
        <div class="rv-acts">
          <button data-keep="${n.id}">${icon('check')} Keep</button>
          <button data-edit="${n.id}" class="ghost">Edit</button>
          <button data-del="${n.id}" class="ghost danger">${icon('trash')} Delete</button>
        </div>
      </div>`).join('')}</div>`;
    const gone = id => {
      const el = list.querySelector(`.rv-item[data-id="${id}"]`);
      if (el) el.classList.add('out');
      setTimeout(() => { if (el) el.remove(); this.refreshReview(); }, 220);
    };
    $$('[data-note]', list).forEach(b => { b.onclick = () => NoteView.open(b.dataset.note); b.onkeydown = e => { if (e.key === 'Enter') NoteView.open(b.dataset.note); }; });
    $$('[data-keep]', list).forEach(b => b.onclick = () => App.busy(b, async () => { await App.api('POST', '/api/memory/review/approve', { ids: [b.dataset.keep] }); gone(b.dataset.keep); }));
    $$('[data-edit]', list).forEach(b => b.onclick = () => NoteView.open(b.dataset.edit, { edit: true }));
    $$('[data-del]', list).forEach(b => b.onclick = () => App.busy(b, async () => { await App.api('DELETE', `/api/memory/notes/${b.dataset.del}`); App.flash('Deleted'); gone(b.dataset.del); }));
  },
  unmount() { this._io?.disconnect(); },
  update(param) { this.refresh(); if (param) NoteView.open(param); },
  onStatus(s) { if (this._lastCount !== undefined && s.notes !== this._lastCount) this.refresh(); },

  async refresh() {
    const list = $('#m-list');
    if (!list) return;
    await this.refreshReview();
    $('.toolbar', this.el)?.toggleAttribute('hidden', !!this.reviewing);
    if (this.reviewing) { this._io?.disconnect(); return this.renderReview(list); }
    let data;
    const seq = this._seq = (this._seq || 0) + 1;              // typing fast: only the last answer counts
    if (!list.querySelector('.skel-wrap')) list.classList.add('refreshing');
    try { data = await App.api('GET', `/api/memory/notes?q=${encodeURIComponent(this.q)}&kind=${this.kind}&sort=${this.sort}`); }
    catch (e) { if (seq === this._seq) { list.classList.remove('refreshing'); list.innerHTML = `<div class="msg-err">${icon('alert')}<span class="grow">${esc(e.message)}</span></div>`; } return; }
    if (seq !== this._seq || !document.contains(list)) return;
    list.classList.remove('refreshing');
    this._lastCount = data.total;
    const notes = data.notes;
    $('#m-count').textContent = data.total ? (notes.length === data.total ? `${data.total} note${data.total === 1 ? '' : 's'}` : `${notes.length} of ${data.total} notes`) : '';
    if (!data.total) {
      list.innerHTML = `<div class="empty-state">${icon('brain')}<h3>No memories yet</h3><p>Chat with the agent and tell it about yourself, or add a memory by hand. Notes appear here as they are written.</p><div class="row"><a href="#/chat"><button class="primary">Start chatting</button></a><button id="m-add2">Add memory</button></div></div>`;
      $('#m-add2').onclick = () => this.add();
      return;
    }
    if (!notes.length) { list.innerHTML = `<div class="empty-state">${icon('search')}<h3>No notes match</h3><p>Try other words or another kind.</p></div>`; return; }
    // Hundreds of cards drawn at once block the page and delay its first paint: draw a page of
    // them, and the next page when the end of the list scrolls into view.
    list.innerHTML = '<div class="notes-grid"></div><div class="more-sentinel" aria-hidden="true"></div>';
    const grid = list.firstChild, sentinel = list.lastChild;
    let shown = 0;
    const more = () => {
      const batch = notes.slice(shown, shown + PAGE_SIZE);
      grid.insertAdjacentHTML('beforeend', batch.map((n, j) => this.cardHTML(n, shown + j)).join(''));
      $$('[data-note]:not([data-wired])', grid).forEach(b => { b.dataset.wired = '1'; b.onclick = () => NoteView.open(b.dataset.note); });
      shown += batch.length;
      if (shown >= notes.length) { this._io?.disconnect(); sentinel.remove(); }
    };
    this._io?.disconnect();
    more();
    if (shown < notes.length) {
      this._io = new IntersectionObserver(es => { if (es.some(e => e.isIntersecting)) more(); }, { rootMargin: '600px' });
      this._io.observe(sentinel);
    }
  },

  cardHTML(n, i) {
    return `
      <button class="ncard${n.superseded_by ? ' superseded' : ''}" data-note="${n.id}" style="animation-delay:${Math.min(i % PAGE_SIZE, 20) * 20}ms">
        <span class="nc-top"><span class="kind ${n.kind}">${n.kind}</span>${n.superseded_by ? '<span class="chip warn">outdated</span>' : ''}${n.review === 'pending' ? '<span class="chip new" title="Learned on its own; not reviewed yet">new</span>' : ''}<span class="when">${App.ago(n.created)}</span></span>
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
      if (r.merged.length) parts.push(`merged ${r.merged.length} duplicate${r.merged.length === 1 ? '' : 's'}`);
      if (r.linked.length) parts.push(`found ${r.linked.length} new link${r.linked.length === 1 ? '' : 's'}`);
      if (r.faded.length) parts.push(`${r.faded.length} faded note${r.faded.length === 1 ? '' : 's'}`);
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
