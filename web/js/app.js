// The app shell: router, sidebar (chats), API helper, toasts, dialogs, popup menus, the side
// viewer, settings, and status polling (mode, running chats, offline detection).
const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];

const App = {
  status: null,
  chats: [],
  online: true,
  page: null,
  pageName: '',
  pages: {},
  lastRecall: [],          // ids recalled in the latest turn (the graph highlights them)
  _menuClose: null,

  // ---------------- API ----------------
  async api(method, path, body, opts = {}) {
    if (opts.quiet) return App._api(method, path, body, opts);
    App.loadStart();
    try { return await App._api(method, path, body, opts); }
    finally { App.loadEnd(); }
  },
  async _api(method, path, body, opts = {}) {
    let r;
    try {
      r = await fetch(path, {
        method, signal: opts.signal,
        headers: body !== undefined ? { 'Content-Type': 'application/json' } : {},
        body: body !== undefined ? JSON.stringify(body) : undefined,
      });
    } catch (e) {
      if (e.name === 'AbortError') throw e;
      App.setOnline(false);
      throw new Error("Can't reach the server. Is it still running?");
    }
    App.setOnline(true);
    if (!r.ok) {
      let msg = `${r.status} ${r.statusText}`;
      try { const j = await r.json(); if (j.detail) msg = typeof j.detail === 'string' ? j.detail : JSON.stringify(j.detail); } catch {}
      const err = new Error(msg); err.status = r.status; throw err;
    }
    const ct = r.headers.get('content-type') || '';
    return ct.includes('json') ? r.json() : r.text();
  },

  // ---------------- loading feedback ----------------
  // The top bar shows for a request that takes more than a moment (polls pass {quiet: true}).
  _pending: 0, _barT: null,
  loadStart() {
    if (App._pending++ > 0) return;
    clearTimeout(App._barT);
    App._barT = setTimeout(() => {
      let b = $('#topbar');
      if (!b) { b = document.createElement('div'); b.id = 'topbar'; b.setAttribute('aria-hidden', 'true'); document.body.appendChild(b); }
      b.className = ''; void b.offsetWidth; b.className = 'on';
    }, 250);
  },
  loadEnd() {
    if (--App._pending > 0) return;
    App._pending = 0;
    clearTimeout(App._barT);
    const b = $('#topbar');
    if (b && b.classList.contains('on')) { b.className = 'done'; setTimeout(() => { if (b.className === 'done') b.className = ''; }, 500); }
  },
  // Run fn with btn showing a spinner and disabled; a second click while it runs is ignored.
  async busy(btn, fn) {
    if (!btn) return fn();
    if (btn.classList.contains('is-busy')) return;
    const was = btn.disabled;
    btn.classList.add('is-busy'); btn.setAttribute('aria-busy', 'true'); btn.disabled = true;
    try { return await fn(); }
    finally { btn.classList.remove('is-busy'); btn.removeAttribute('aria-busy'); btn.disabled = was; }
  },
  // Placeholders shaped like what is loading: 'cards' (a notes grid), 'tiles', 'rows', 'doc' (a drawer)
  skeleton(kind, n = 6) {
    const line = (w, h) => `<div class="skel skel-line" style="width:${w}%${h ? `;height:${h}px` : ''}"></div>`;
    const wrap = inner => `<div class="skel-wrap" aria-busy="true" aria-label="Loading">${inner}</div>`;
    if (kind === 'cards') return wrap(`<div class="notes-grid">${Array.from({ length: n }, (_, i) => `<div class="skel-card">${line(28, 14)}${line(70 - (i % 3) * 10, 14)}${line(95)}${line(88)}${line(60 - (i % 2) * 15)}</div>`).join('')}</div>`);
    if (kind === 'tiles') return wrap(`<div class="tiles">${Array.from({ length: n }, () => `<div class="skel-card">${line(45)}${line(60, 26)}${line(80)}</div>`).join('')}</div><div class="skel-card" style="height:220px">${line(30, 14)}${line(55)}</div>`);
    if (kind === 'rows') return wrap(`<div class="skel-stack">${Array.from({ length: n }, (_, i) => `<div class="skel-card">${line(35 + (i % 3) * 12, 14)}${line(85)}${line(60)}</div>`).join('')}</div>`);
    return wrap(`<div class="skel-stack">${line(30, 18)}${line(100)}${line(95)}${line(80)}<div style="height:14px"></div>${line(25, 14)}${line(100, 8)}${line(70)}<div style="height:14px"></div>${line(25, 14)}${line(90)}${line(85)}${line(75)}</div>`);
  },

  // ---------------- toasts ----------------
  flash(msg, opts = {}) {
    const box = $('#flash');
    const t = document.createElement('div');
    t.className = 'toast' + (opts.bad ? ' bad' : '');
    t.innerHTML = `<span>${esc(msg)}</span>`;
    if (opts.action) {
      const b = document.createElement('button');
      b.textContent = opts.action.label;
      b.onclick = () => { opts.action.run(); t.remove(); };
      t.appendChild(b);
    }
    box.appendChild(t);
    while (box.children.length > 3) box.firstChild.remove();
    setTimeout(() => { t.classList.add('out'); setTimeout(() => t.remove(), 260); }, opts.ms || (opts.bad ? 6000 : 2600));
  },

  // ---------------- dialog ----------------
  ask({ title, text = '', input = false, value = '', placeholder = '', okText = 'OK', danger = false, textarea = false, body = '', cancelText = 'Cancel' }) {
    const d = $('#dlg');
    if (d.open) d.close('cancel');
    $('#dtitle').textContent = title;
    $('#dtext').textContent = text;
    $('#dtext').hidden = !text;
    const holder = $('#dbody');
    holder.innerHTML = body;
    let field = null;
    if (input) {
      field = document.createElement(textarea ? 'textarea' : 'input');
      field.value = value; field.placeholder = placeholder; field.autocomplete = 'off';
      if (textarea) field.rows = 5;
      field.id = 'dinput';
      holder.appendChild(field);
    }
    const ok = $('#dok');
    ok.textContent = okText;
    ok.className = danger ? 'primary danger' : 'primary';
    $('#dcancel').textContent = cancelText;
    $('#dcancel').hidden = !cancelText;
    return new Promise(res => {
      const onClose = () => {
        d.removeEventListener('close', onClose);
        if (d.returnValue !== 'ok') return res(null);
        res(input ? field.value : true);
      };
      d.addEventListener('close', onClose);
      d.returnValue = '';
      d.showModal();
      if (field) {
        field.focus(); field.select();
        if (!textarea) field.onkeydown = e => { if (e.key === 'Enter' && !e.isComposing) { e.preventDefault(); d.close('ok'); } };
      } else ok.focus();
    });
  },

  // ---------------- popup menu ----------------
  // items: [{label, sub, icon, run, checked, danger, sep}]
  menu(anchor, items, dir = 'down') {
    App.closeMenu();
    const m = document.createElement('div');
    m.className = 'menu ' + dir;
    m.setAttribute('role', 'menu');
    items.forEach(it => {
      if (it.sep) { m.appendChild(document.createElement('hr')); return; }
      const b = document.createElement('button');
      b.type = 'button';
      b.setAttribute('role', it.checked !== undefined ? 'menuitemradio' : 'menuitem');
      if (it.checked !== undefined) b.setAttribute('aria-checked', it.checked ? 'true' : 'false');
      if (it.danger) b.classList.add('danger');
      b.innerHTML = `${it.checked !== undefined ? icon('check', 'check') : it.icon ? icon(it.icon) : ''}<span class="mi"><span>${esc(it.label)}</span>${it.sub ? `<small>${esc(it.sub)}</small>` : ''}</span>`;
      b.onclick = e => { e.stopPropagation(); App.closeMenu(); it.run && it.run(); };
      m.appendChild(b);
    });
    const host = anchor.closest('.picker, .chat-item, .menu-host') || anchor.parentElement;
    host.style.position = host.style.position || 'relative';
    host.appendChild(m);
    anchor.setAttribute('aria-expanded', 'true');
    // keep the menu on screen
    const r = m.getBoundingClientRect();
    if (r.right > innerWidth - 8) { m.style.right = '0'; m.style.left = 'auto'; }
    if (r.left < 8) { m.style.left = '0'; m.style.right = 'auto'; }
    if (dir === 'down' && r.bottom > innerHeight - 8) { m.classList.remove('down'); m.classList.add('up'); }
    const btns = $$('button', m);
    (btns.find(b => b.getAttribute('aria-checked') === 'true') || btns[0])?.focus();
    const onKey = e => {
      const i = btns.indexOf(document.activeElement);
      if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); App.closeMenu(); anchor.focus(); }
      else if (e.key === 'ArrowDown') { e.preventDefault(); btns[(i + 1) % btns.length].focus(); }
      else if (e.key === 'ArrowUp') { e.preventDefault(); btns[(i - 1 + btns.length) % btns.length].focus(); }
      else if (e.key === 'Tab') App.closeMenu();
    };
    const onDown = e => { if (!m.contains(e.target) && e.target !== anchor && !anchor.contains(e.target)) App.closeMenu(); };
    m.addEventListener('keydown', onKey, true);
    setTimeout(() => document.addEventListener('pointerdown', onDown, true));
    App._menuClose = () => {
      document.removeEventListener('pointerdown', onDown, true);
      anchor.setAttribute('aria-expanded', 'false');
      m.remove();
    };
  },
  closeMenu() { if (App._menuClose) { const f = App._menuClose; App._menuClose = null; f(); } },

  // ---------------- side viewer ----------------
  viewerStack: [],
  openViewer({ title, html, actions = '', onMount, key }) {
    const v = $('#viewer');
    if (!v.classList.contains('open')) App.viewerStack = [];
    const top = App.viewerStack[App.viewerStack.length - 1];
    if (top && key && top.key === key) App.viewerStack.pop();      // same item again: replace, not stack
    // walking from note to note keeps a back stack (the Back button)
    App.viewerStack.push({ title, html, actions, onMount, key });
    App._renderViewer();
  },
  _renderViewer() {
    const top = App.viewerStack[App.viewerStack.length - 1];
    if (!top) return App.closeViewer();
    const v = $('#viewer');
    $('#vtitle').textContent = top.title;
    $('#vactions').innerHTML = top.actions;
    const doc = $('#vdoc');
    doc.innerHTML = top.html;
    doc.scrollTop = 0;
    doc.classList.remove('swap'); void doc.offsetWidth; doc.classList.add('swap');
    $('#vback').hidden = App.viewerStack.length < 2;
    hydrateIcons(v);
    v.classList.add('open');
    v.setAttribute('aria-hidden', 'false');
    $('#scrim').classList.add('on');
    if (!v.contains(document.activeElement)) { App._viewerReturn = document.activeElement; $('#vclose').focus(); }
    top.onMount && top.onMount($('#vdoc'), $('#vactions'));
  },
  viewerBack() { App.viewerStack.pop(); App._renderViewer(); },
  closeViewer() {
    const v = $('#viewer');
    if (!v.classList.contains('open')) return;
    v.classList.remove('open');
    v.setAttribute('aria-hidden', 'true');
    App.viewerStack = [];
    if (!$('#side').classList.contains('open')) $('#scrim').classList.remove('on');
    const r = App._viewerReturn;
    App._viewerReturn = null;
    if (r && document.contains(r)) r.focus();
  },

  // ---------------- formatting ----------------
  ago(ts) {
    const t = typeof ts === 'number' ? ts * 1000 : Date.parse(ts);
    if (!t) return '';
    const s = (Date.now() - t) / 1000;
    if (s < 45) return 'now';
    if (s < 3600) return Math.round(s / 60) + 'm';
    if (s < 86400) return Math.round(s / 3600) + 'h';
    if (s < 86400 * 7) return Math.round(s / 86400) + 'd';
    return new Date(t).toLocaleDateString(undefined, { month: 'short', day: 'numeric' });
  },
  when(ts) {
    const t = typeof ts === 'number' ? ts * 1000 : Date.parse(ts);
    return t ? new Date(t).toLocaleString(undefined, { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' }) : '';
  },
  num(n, d = 0) { return n == null || isNaN(n) ? '–' : Number(n).toLocaleString(undefined, { maximumFractionDigits: d, minimumFractionDigits: d }); },
  ms(n) { return n == null ? '–' : n < 1000 ? `${Math.round(n)} ms` : `${(n / 1000).toFixed(1)} s`; },
  money(n) { return n == null ? '–' : n === 0 ? '$0' : n < 0.01 ? `$${n.toFixed(4)}` : `$${n.toFixed(2)}`; },
  copy(text) {
    const done = () => App.flash('Copied');
    if (navigator.clipboard && window.isSecureContext) return navigator.clipboard.writeText(text).then(done, () => App._copyFallback(text, done));
    App._copyFallback(text, done);
  },
  _copyFallback(text, done) {
    const ta = document.createElement('textarea');
    ta.value = text; ta.style.position = 'fixed'; ta.style.opacity = '0';
    document.body.appendChild(ta); ta.select();
    try { document.execCommand('copy'); done(); } catch { App.flash("Couldn't copy", { bad: true }); }
    ta.remove();
  },

  // ---------------- status ----------------
  setOnline(ok) {
    if (ok === App.online) return;
    App.online = ok;
    let b = $('#offline');
    if (!ok && !b) {
      b = document.createElement('div');
      b.id = 'offline'; b.className = 'banner bad';
      b.innerHTML = `${icon('wifi')}<span>Can't reach the server. Retrying… Start it with <code>uv run python -m brain.server</code>.</span><span class="spacer"></span><button id="retry-now">Retry now</button>`;
      $('#page').prepend(b);
      $('#retry-now').onclick = () => App.poll();
    } else if (ok && b) {
      b.remove();
      App.flash('Back online');
      App.refreshChats();
      App.page?.reconnect?.();
    }
  },
  async poll() {
    try {
      const s = await App.api('GET', '/api/status', undefined, { quiet: true });
      const prevRunning = JSON.stringify(App.status?.running || {});
      App.status = s;
      App.renderStatus();
      if (JSON.stringify(s.running) !== prevRunning) App.refreshChats();
    } catch {}
  },
  renderStatus() {
    const s = App.status;
    if (!s) return;
    const b = $('#mode');
    b.hidden = false;
    b.className = 'mode-badge ' + s.mode;
    b.textContent = { live: 'API', subscription: 'Subscription', demo: 'Demo' }[s.mode] || s.mode;
    b.title = s.mode === 'live' ? `Using Claude through your API key (${s.answer_model}). Click for settings.`
      : s.mode === 'subscription' ? `Using Claude through your ${s.subscription?.plan ? s.subscription.plan[0].toUpperCase() + s.subscription.plan.slice(1) + ' ' : ''}subscription, via Claude Code (${s.answer_model}). Click for settings.`
      : 'Demo mode: an offline engine, no language model. Sign in to Claude Code or add an API key to use Claude.';
    $('#n-notes').textContent = s.notes ? s.notes : '';
    const emb = s.embedder_status === 'loading' ? 'loading embeddings…' : s.embedder;
    $('#status-line').textContent = `${s.notes} memor${s.notes === 1 ? 'y' : 'ies'} · ${emb}`;
    $('#status-line').title = `Notes folder: ${s.notes_dir}`;
    App.page?.onStatus?.(s);
  },

  // ---------------- chats sidebar ----------------
  async refreshChats() {
    try { App.chats = await App.api('GET', '/api/chats', undefined, { quiet: App.chatsLoaded }); } catch { return; }
    App.chatsLoaded = true;
    App.renderChats();
  },
  renderChats() {
    const box = $('#side-chats');
    const f = $('#chat-filter').value.trim().toLowerCase();
    const list = App.chats.filter(c => !f || c.title.toLowerCase().includes(f) || (c.last || '').toLowerCase().includes(f));
    const active = App.pageName === 'chat' ? App.page?.chatId : null;
    if (!App.chatsLoaded) {
      box.innerHTML = `<div class="skel-wrap" aria-busy="true" aria-label="Loading chats" style="padding:4px 10px;display:flex;flex-direction:column;gap:12px">${[70, 55, 80, 45].map(w => `<div class="skel skel-line" style="width:${w}%"></div>`).join('')}</div>`;
      return;
    }
    if (!list.length) {
      box.innerHTML = `<div class="side-empty">${f ? 'No chats match.' : 'No chats yet.'}</div>`;
      return;
    }
    box.innerHTML = list.map(c => `
      <div class="chat-item${c.id === active ? ' active' : ''}" role="listitem" data-id="${c.id}" tabindex="0" title="${esc(c.title)}">
        ${c.running ? `<span class="dot ${c.running === 'answering' ? 'run' : 'mem'}" title="${c.running === 'answering' ? 'Answering' : 'Writing to memory'}"></span>` : ''}
        <span class="t">${esc(c.title)}</span>
        ${c.pinned ? icon('pin', 'pin') : ''}
        ${!c.memory_on ? '<span class="chip" title="Memory off for this chat" style="padding:0 5px;font-size:10.5px">off</span>' : ''}
        <span class="when">${App.ago(c.updated)}</span>
        <button class="icon-btn more-btn" aria-label="Chat actions" aria-haspopup="menu" aria-expanded="false">${icon('more')}</button>
      </div>`).join('');
    $$('.chat-item', box).forEach(el => {
      const id = el.dataset.id;
      el.onclick = e => { if (e.target.closest('.more-btn')) return; App.go(`#/chat/${id}`); App.closeSide(); };
      el.onkeydown = e => { if ((e.key === 'Enter' || e.key === ' ') && e.target === el) { e.preventDefault(); el.click(); } };
      $('.more-btn', el).onclick = e => { e.stopPropagation(); App.chatMenu(e.currentTarget, App.chats.find(c => c.id === id)); };
    });
  },
  chatMenu(anchor, c) {
    if (!c) return;
    App.menu(anchor, [
      { label: 'Rename', icon: 'edit', run: () => App.renameChat(c) },
      { label: c.pinned ? 'Unpin' : 'Pin to top', icon: 'pin', run: () => App.patchChat(c.id, { pinned: !c.pinned }) },
      { label: c.memory_on ? 'Turn memory off' : 'Turn memory on', icon: 'brain', run: () => App.patchChat(c.id, { memory_on: !c.memory_on }) },
      { label: 'Export as markdown', icon: 'download', run: () => App.exportChat(c) },
      { sep: true },
      { label: 'Delete', icon: 'trash', danger: true, run: () => App.deleteChat(c) },
    ]);
  },
  async patchChat(id, body) {
    try {
      const c = await App.api('PATCH', `/api/chats/${id}`, body);
      await App.refreshChats();
      if (App.pageName === 'chat' && App.page.chatId === id) App.page.onChatPatched(c);
      return c;
    } catch (e) { App.flash(e.message, { bad: true }); }
  },
  async renameChat(c) {
    const t = await App.ask({ title: 'Rename chat', input: true, value: c.title, okText: 'Rename' });
    if (t === null) return;
    if (!t.trim()) return App.flash("The title can't be empty.", { bad: true });
    App.patchChat(c.id, { title: t.trim() });
  },
  async deleteChat(c) {
    const ok = await App.ask({ title: 'Delete this chat?', text: `“${c.title}” and its messages will be deleted. Memories it created stay in long-term memory.`, okText: 'Delete', danger: true });
    if (!ok) return;
    try {
      await App.api('DELETE', `/api/chats/${c.id}`);
      localStorage.removeItem('draft:' + c.id);
      const wasOpen = App.pageName === 'chat' && App.page.chatId === c.id;
      await App.refreshChats();
      if (wasOpen) App.go(App.chats[0] ? `#/chat/${App.chats[0].id}` : '#/chat', true);
      App.flash('Chat deleted');
    } catch (e) { App.flash(e.message, { bad: true }); }
  },
  async exportChat(c) {
    try {
      const text = await App.api('GET', `/api/chats/${c.id}/export`);
      const a = document.createElement('a');
      a.href = URL.createObjectURL(new Blob([text], { type: 'text/markdown' }));
      a.download = (c.title.replace(/[^\w\- ]+/g, '').trim() || 'chat') + '.md';
      document.body.appendChild(a); a.click(); a.remove();
      setTimeout(() => URL.revokeObjectURL(a.href), 1000);
    } catch (e) { App.flash(e.message, { bad: true }); }
  },
  async newChat() {
    // reuse an empty chat instead of piling up empty ones
    const empty = App.chats.find(c => !c.n && !c.running);
    if (empty) { App.go(`#/chat/${empty.id}`); App.closeSide(); return; }
    try {
      const c = await App.api('POST', '/api/chats', {});
      await App.refreshChats();
      App.go(`#/chat/${c.id}`);
      App.closeSide();
    } catch (e) { App.flash(e.message, { bad: true }); }
  },

  // ---------------- router ----------------
  go(hash, replace = false) {
    if (location.hash === hash) return App.route();
    if (replace) { history.replaceState(null, '', hash); App.route(); } else location.hash = hash;
  },
  route() {
    const h = location.hash.replace(/^#\/?/, '');
    const [name, ...rest] = h.split('/');
    const page = App.pages[name] ? name : 'chat';
    const param = decodeURIComponent(rest.join('/') || '');
    $$('#nav a').forEach(a => a.classList.toggle('active', a.dataset.page === page));
    if (App.pageName === page && App.page?.update) {
      App.page.update(param);
    } else {
      App.page?.unmount?.();
      const el = $('#page');
      const off = $('#offline');
      el.innerHTML = '';
      if (off) el.appendChild(off);
      App.pageName = page;
      App.page = App.pages[page];
      el.classList.remove('page-enter'); void el.offsetWidth; el.classList.add('page-enter');
      App.page.mount(el, param);
    }
    $('#top-title').textContent = { chat: 'Chat', memory: 'Memory', graph: 'Knowledge graph', metrics: 'Metrics', import: 'Import' }[page];
    App.renderChats();
  },
  closeSide() { $('#side').classList.remove('open'); if (!$('#viewer').classList.contains('open')) $('#scrim').classList.remove('on'); },

  // ---------------- settings ----------------
  async openSettings() {
    let data;
    const fresh = !$('#viewer').classList.contains('open') || App.viewerStack.at(-1)?.key !== 'settings';
    if (fresh) App.openViewer({ title: 'Settings', key: 'settings', html: App.skeleton('doc') });
    try { data = await App.api('GET', '/api/settings'); }
    catch (e) { if (App.viewerStack.at(-1)?.key === 'settings') App.closeViewer(); return App.flash(e.message, { bad: true }); }
    if (fresh && App.viewerStack.at(-1)?.key !== 'settings') return;      // closed or moved on while loading
    const s = data.settings;
    const theme = localStorage.getItem('theme') || 'system';
    const opt = (list, cur) => list.map(m => `<option value="${m.id}"${m.id === cur ? ' selected' : ''}>${esc(m.name)} · ${esc(m.desc)}</option>`).join('');
    const rng = (id, label, min, max, step, val, help) => `<label class="field"><span>${label}</span><div class="range"><input type="range" id="${id}" min="${min}" max="${max}" step="${step}" value="${val}"><output for="${id}">${val}</output></div><small>${help}</small></label>`;
    const keyMsg = data.key_source === 'env' ? 'Using ANTHROPIC_API_KEY from the environment.' : data.has_key ? 'A key is saved on this computer (data/secrets.json).' : 'No key saved.';
    const sub = data.subscription || {};
    const subMsg = sub.logged_in ? `Claude Code is signed in${sub.plan ? ` (${esc(sub.plan[0].toUpperCase() + sub.plan.slice(1))} plan)` : ''}. Replies count against your subscription's usage limits; there is no per-token bill.` : esc(sub.error || 'Claude Code not found.');
    const backendName = { auto: 'Automatic', subscription: 'My Claude subscription (Claude Code)', api: 'API key', demo: 'Demo engine (offline)' };
    const modeNow = { live: 'your API key', subscription: 'your Claude subscription', demo: 'the demo engine' }[data.mode] || data.mode;
    const html = `<div class="settings">
      <div class="set-sec"><h4>Appearance</h4>
        <div class="seg" id="s-theme" role="group" aria-label="Theme">${['system', 'light', 'dark'].map(t => `<button type="button" data-t="${t}" aria-pressed="${t === theme}">${icon(t === 'system' ? 'monitor' : t === 'light' ? 'sun' : 'moon')} ${t[0].toUpperCase() + t.slice(1)}</button>`).join('')}</div>
      </div>
      <div class="set-sec"><h4>Claude</h4>
        <label class="field"><span>Use Claude through</span><select id="s-backend">${(data.backends || ['auto']).map(b => `<option value="${b}"${b === (s.force_demo ? 'demo' : s.backend) ? ' selected' : ''}>${backendName[b] || b}</option>`).join('')}</select><small>Now using <b>${modeNow}</b>. Automatic picks an API key if one is saved, else your subscription, else the demo engine.</small></label>
        <div class="sub-status ${sub.logged_in ? 'ok' : 'off'}">${icon(sub.logged_in ? 'check' : 'alert')}<span>${subMsg}</span></div>
        <label class="field"><span>API key</span><div class="keybox"><input type="password" id="s-key" placeholder="${data.has_key ? '•••••••• (saved)' : 'sk-ant-…'}" autocomplete="off" ${data.key_source === 'env' ? 'disabled' : ''}><button type="button" id="s-key-save" ${data.key_source === 'env' ? 'disabled' : ''}>Save</button>${data.key_source === 'saved' ? '<button type="button" id="s-key-del" class="danger">Remove</button>' : ''}</div><small>${keyMsg} Get one at console.anthropic.com. It never leaves this computer except to call the API.</small></label>
      </div>
      <div class="set-sec"><h4>Models</h4>
        <div class="field-row">
          <label class="field"><span>Answers</span><select id="s-answer">${opt(data.answer_models, s.answer_model)}</select></label>
          <label class="field"><span>Memory operations</span><select id="s-memory">${opt(data.memory_models, s.memory_model)}</select></label>
        </div>
        <label class="field"><span>Effort</span><select id="s-effort">${data.efforts.map(e => `<option${e === s.effort ? ' selected' : ''}>${e}</option>`).join('')}</select><small>How hard the answer model thinks. Medium is the default; higher is slower and costs more.</small></label>
      </div>
      <div class="set-sec"><h4>Memory</h4>
        ${rng('s-short', 'Short-term memory (messages)', 0, 40, 1, s.short_term_messages, 'How many recent messages stay in context word for word.')}
        ${rng('s-k', 'Memories recalled per message', 0, 20, 1, s.recall_k, 'How many long-term notes are brought into context.')}
        ${rng('s-hops', 'Link hops', 0, 3, 1, s.hops, 'How far recall spreads along links from the notes it finds directly.')}
        ${rng('s-link', 'Link candidates', 0, 15, 1, s.link_k, 'How many similar notes a new note is compared with to choose its links.')}
        ${rng('s-hl', 'Forgetting half-life (days)', 1, 365, 1, Math.round(s.half_life_days), 'An unused memory loses half its strength in this time. Important notes fade slower.')}
        ${rng('s-calls', 'Model calls a day on its own', 0, 200, 5, s.daily_calls, 'For thinking about your prompts, practising with past requests and checking notes against the code. 0 turns all three off.')}
        <label class="check-row"><input type="checkbox" id="s-evo" ${s.evolution ? 'checked' : ''}><span>Memory evolution<br><small class="meta">A new note may update the context and tags of notes it links to (A-MEM).</small></span></label>
        <label class="check-row"><input type="checkbox" id="s-asleep" ${s.auto_sleep ? 'checked' : ''}><span>Sleep on its own<br><small class="meta">Once a day, after 30 minutes with nothing happening: merge duplicates and link close notes.</small></span></label>
        <label class="check-row"><input type="checkbox" id="s-adeep" ${s.auto_deep_sleep ? 'checked' : ''}><span>Deep sleep<br><small class="meta">Then also turn related events into lasting facts and retire facts that newer ones contradict. A few calls to the memory model.</small></span></label>
        <label class="check-row"><input type="checkbox" id="s-reflect" ${s.auto_reflect ? 'checked' : ''}><span>Reflect<br><small class="meta">With every deep sleep, look back at recent answers: notes that misled get weaker, and your corrections become lessons that new sessions start with.</small></span></label>
      </div>
      <div class="set-sec"><h4>Claude Code sessions</h4>
        <p class="meta">With the hook installed (<code>brain hook install</code>), every Claude Code session on this computer can use this memory.</p>
        <label class="check-row"><input type="checkbox" id="s-arecall" ${s.agent_recall ? 'checked' : ''}><span>Recall into sessions<br><small class="meta">Each prompt gets the few notes close to it in meaning, from the same repository first.</small></span></label>
        <label class="check-row"><input type="checkbox" id="s-alearn" ${s.agent_learn ? 'checked' : ''}><span>Learn from sessions<br><small class="meta">New turns of a session are read once it goes quiet. Uses the memory model.</small></span></label>
        ${rng('s-aidle', 'Learn after quiet for (minutes)', 0, 120, 1, Math.round(s.agent_idle_min), 'A session is learned once per burst of work, not after every message.')}
      </div>
    </div>`;
    App.openViewer({
      title: 'Settings', key: 'settings', html, onMount: root => {
        $$('#s-theme button', root).forEach(b => b.onclick = () => { setTheme(b.dataset.t); $$('#s-theme button', root).forEach(x => x.setAttribute('aria-pressed', x === b)); });
        let timer;
        const save = async (patch) => {
          try { await App.api('PUT', '/api/settings', { settings: patch }); App.poll(); }
          catch (e) { App.flash(e.message, { bad: true }); }
        };
        const deb = (patch) => { clearTimeout(timer); timer = setTimeout(() => save(patch()), 300); };
        const ranges = { 's-short': 'short_term_messages', 's-k': 'recall_k', 's-hops': 'hops', 's-link': 'link_k', 's-hl': 'half_life_days', 's-aidle': 'agent_idle_min', 's-calls': 'daily_calls' };
        Object.entries(ranges).forEach(([id, key]) => {
          const el = $('#' + id, root);
          el.oninput = () => { el.nextElementSibling.textContent = el.value; deb(() => ({ [key]: Number(el.value) })); };
        });
        $('#s-answer', root).onchange = e => save({ answer_model: e.target.value });
        $('#s-memory', root).onchange = e => save({ memory_model: e.target.value });
        $('#s-effort', root).onchange = e => save({ effort: e.target.value });
        $('#s-evo', root).onchange = e => save({ evolution: e.target.checked });
        $('#s-arecall', root).onchange = e => save({ agent_recall: e.target.checked });
        $('#s-alearn', root).onchange = e => save({ agent_learn: e.target.checked });
        $('#s-asleep', root).onchange = e => save({ auto_sleep: e.target.checked });
        $('#s-adeep', root).onchange = e => save({ auto_deep_sleep: e.target.checked });
        $('#s-reflect', root).onchange = e => save({ auto_reflect: e.target.checked });
        $('#s-backend', root).onchange = async e => { await save({ backend: e.target.value, force_demo: false }); await App.poll(); App.openSettingsAgain(); };
        const keyIn = $('#s-key', root);
        const saveKey = async () => {
          const k = keyIn.value.trim();
          if (!k) return App.flash('Paste a key first.', { bad: true });
          try { await App.busy($('#s-key-save', root), () => App.api('PUT', '/api/settings', { api_key: k })); App.flash('Key saved. Live mode is on.'); await App.poll(); App.openSettingsAgain(); }
          catch (e) { App.flash(e.message, { bad: true }); }
        };
        $('#s-key-save', root).onclick = saveKey;
        keyIn.onkeydown = e => { if (e.key === 'Enter') { e.preventDefault(); saveKey(); } };
        const del = $('#s-key-del', root);
        if (del) del.onclick = async () => {
          if (!await App.ask({ title: 'Remove the saved key?', text: 'The app goes back to demo mode.', okText: 'Remove', danger: true })) return;
          try { await App.api('PUT', '/api/settings', { api_key: '' }); App.flash('Key removed'); await App.poll(); App.openSettingsAgain(); }
          catch (e) { App.flash(e.message, { bad: true }); }
        };
      },
    });
  },
  openSettingsAgain() { App.viewerStack.pop(); App.openSettings(); },

  // ---------------- start ----------------
  async start() {
    hydrateIcons();
    $('#newchat').onclick = () => App.newChat();
    $('#top-new').onclick = () => App.newChat();
    $('#settings').onclick = () => App.openSettings();
    $('#mode').onclick = () => App.openSettings();
    $('#chat-filter').oninput = () => App.renderChats();
    $('#chat-filter').onkeydown = e => { if (e.key === 'Escape') { e.target.value = ''; App.renderChats(); e.target.blur(); } };
    $('#vclose').onclick = () => App.closeViewer();
    $('#vback').onclick = () => App.viewerBack();
    $('#menu-btn').onclick = () => { $('#side').classList.add('open'); $('#scrim').classList.add('on'); };
    $('#scrim').onclick = () => { App.closeViewer(); App.closeSide(); };
    addEventListener('hashchange', () => App.route());
    addEventListener('keydown', e => {
      if (e.key === 'Escape' && !$('#dlg').open) {
        // one Escape closes one thing; later listeners (the chat's "Esc stops the reply") don't see it
        if (App._menuClose) { e.stopImmediatePropagation(); return App.closeMenu(); }
        if ($('#viewer').classList.contains('open')) { e.preventDefault(); e.stopImmediatePropagation(); return App.closeViewer(); }
        if ($('#side').classList.contains('open')) { e.stopImmediatePropagation(); return App.closeSide(); }
      }
      if ((e.ctrlKey || e.metaKey) && e.altKey && (e.key === 'n' || e.key === 'N')) { e.preventDefault(); App.newChat(); }
      if ((e.ctrlKey || e.metaKey) && (e.key === 'k' || e.key === 'K')) { e.preventDefault(); if (innerWidth <= 860) $('#menu-btn').click(); $('#chat-filter').focus(); }
    });
    addEventListener('click', e => {
      const b = e.target.closest('.cb-copy');
      if (b) { const code = b.closest('.codeblock').querySelector('code').textContent; App.copy(code); }
    });
    addEventListener('online', () => App.poll());
    App.renderChats();                                   // placeholders until the list arrives
    const chats = App.refreshChats();
    await App.poll();
    // only the chat page needs the chat list to pick what to show; other pages start at once
    const first = location.hash.replace(/^#\/?/, '').split('/')[0];
    if (first && first !== 'chat' && App.pages[first]) { App.route(); await chats; }
    else { await chats; App.route(); }
    setInterval(() => { if (!document.hidden) App.poll(); }, 4000);
    document.addEventListener('visibilitychange', () => { if (!document.hidden) { App.poll(); App.refreshChats(); } });
  },
};
