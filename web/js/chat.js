// The chat page: a conversation with streamed replies and, beside it, the memory inspector
// (what was recalled, what is in short-term memory, what was written to long-term memory).
// A turn runs on the server: switching chats or reloading only detaches from its stream,
// and opening the chat again re-attaches and replays it.
const MAX_LEN = 32000;
const SUGGESTIONS = [
  ['Introduce yourself', "Hi! I'm Alex. I work as a product designer in Berlin and I have a dog called Pixel."],
  ['Share a preference', 'I prefer short answers with bullet points, and I am vegetarian.'],
  ['Ask what it remembers', 'What do you remember about me?'],
  ['Test linking', 'My dog Pixel is afraid of thunderstorms. What do you know about my dog?'],
];

const ChatPage = {
  chatId: null, chat: null, messages: [], el: null,
  live: null,            // the turn being streamed: {assistantId, text, thinking, phase, recall, memory, ...}
  reader: null, abort: null, selected: null, stickBottom: true, settings: null,

  mount(el, param) {
    this.el = el;
    el.insertAdjacentHTML('beforeend', `
      <div class="chatpage">
        <section class="chat-col">
          <div class="chat-head" id="chat-head"></div>
          <div class="chat-log" id="chat-log"><div class="chat-inner" id="chat-inner"></div></div>
          <button class="jump" id="jump" hidden>${icon('arrowdown')} Jump to latest</button>
          <div class="composer-wrap">
            <div class="composer" id="composer">
              <label class="sr" for="input">Message</label>
              <textarea id="input" rows="1" placeholder="Message Brain… (Enter to send, Shift+Enter for a new line)"></textarea>
              <div class="comp-bar">
                <div class="picker" id="model-picker"></div>
                <span class="spacer"></span>
                <span class="count" id="count"></span>
                <button class="send primary" id="send" aria-label="Send" title="Send (Enter)">${icon('send')}</button>
              </div>
            </div>
          </div>
        </section>
        <aside class="inspector" id="insp" aria-label="Memory inspector"></aside>
      </div>`);
    this.inp = $('#input');
    this.log = $('#chat-log');
    this.inner = $('#chat-inner');
    this.inp.addEventListener('input', () => this.onInput());
    this.inp.addEventListener('keydown', e => this.onKey(e));
    $('#send').onclick = () => (this.busy() ? this.stop() : this.send());
    $('#jump').onclick = () => this.scrollBottom(true);
    this.log.addEventListener('scroll', () => {
      const near = this.log.scrollHeight - this.log.scrollTop - this.log.clientHeight < 80;
      this.stickBottom = near;
      $('#jump').hidden = near;
    }, { passive: true });
    this._keyStop = e => { if (e.key === 'Escape' && this.busy() && !$('#dlg').open && !$('#viewer').classList.contains('open') && !App._menuClose) { e.preventDefault(); this.stop(); } };
    addEventListener('keydown', this._keyStop);
    const wide = innerWidth > 1100;
    this.inspOpen = localStorage.getItem('insp') ? localStorage.getItem('insp') === '1' : wide;
    App.api('GET', '/api/settings').then(s => { this.settings = s; this.renderPicker(); }).catch(() => {});
    this.update(param);
  },

  unmount() {
    this.detach();
    this.saveDraft();
    this._draft = null;
    removeEventListener('keydown', this._keyStop);
  },

  async update(param) {
    this.detach();
    this.saveDraft();
    this.selected = null;
    this.live = null;
    if (!param) {
      if (App.chats.length) return App.go(`#/chat/${App.chats[0].id}`, true);
      this.chatId = null; this.chat = null; this.messages = [];
      this.render();
      this.loadDraft();
      this.focusInput();
      return;
    }
    this.chatId = param;
    this.inner.innerHTML = '<div class="phase-line" style="margin:auto"><span class="dot run"></span> Loading…</div>';
    let data;
    try { data = await App.api('GET', `/api/chats/${param}`); }
    catch (e) {
      if (this.chatId !== param) return;
      if (e.status === 404) { App.flash('That chat no longer exists.', { bad: true }); App.refreshChats(); return App.go('#/chat', true); }
      this.inner.innerHTML = `<div class="msg-err" style="margin:auto">${icon('alert')}<span class="grow">${esc(e.message)}</span><button id="reload-chat">Retry</button></div>`;
      $('#reload-chat').onclick = () => this.update(param);
      return;
    }
    if (this.chatId !== param) return;          // switched again while loading
    this.chat = data.chat;
    this.messages = data.messages;
    this.render();
    this.loadDraft();
    if (this.messages.length) this.scrollBottom(true); else this.log.scrollTop = 0;
    if (data.chat.running) this.attach();
    this.focusInput();
  },

  focusInput() { if (innerWidth > 860) setTimeout(() => this.inp && this.inp.focus(), 0); },
  busy() { return !!(this.live && !this.live.answerDone); },

  // ---------------- drafts ----------------
  // The text in the box belongs to the chat it was loaded for (_draft), which for a moment is not the
  // chat that is opening: saving it under chatId would overwrite the other chat's draft.
  draftKey() { return 'draft:' + (this.chatId || 'new'); },
  saveDraft() { clearTimeout(this._dt); if (!this.inp || !this._draft) return; const v = this.inp.value; v.trim() ? localStorage.setItem(this._draft, v) : localStorage.removeItem(this._draft); },
  loadDraft() { this._draft = this.draftKey(); this.inp.value = localStorage.getItem(this._draft) || ''; this.onInput(); },

  // ---------------- rendering ----------------
  render() {
    this.renderHead();
    this.renderLog();
    this.renderInspector();
    this.renderPicker();
    this.renderSend();
  },

  renderHead() {
    const h = $('#chat-head');
    const c = this.chat;
    if (!c) { h.innerHTML = `<b class="chat-title" style="cursor:default">New chat</b><span class="spacer"></span>${this.inspBtn()}`; this.bindInspBtn(); return; }
    h.innerHTML = `
      <button class="chat-title" id="ctitle" title="Click to rename">${esc(c.title)}</button>
      <button class="ghost memtoggle" id="memtoggle" role="switch" aria-checked="${c.memory_on}" title="${c.memory_on ? 'Memory on: recalls from and writes to long-term memory; only the last messages stay in context' : 'Memory off: the whole conversation is sent every time and nothing is remembered (the baseline for comparison)'}"><span class="sw"></span>Memory ${c.memory_on ? 'on' : 'off'}</button>
      <span class="spacer"></span>
      <span class="menu-host"><button class="icon-btn" id="chat-more" aria-label="Chat actions" aria-haspopup="menu" aria-expanded="false">${icon('more')}</button></span>
      ${this.inspBtn()}`;
    $('#ctitle').onclick = () => this.editTitle();
    $('#memtoggle').onclick = async () => {
      const on = !this.chat.memory_on;
      const c2 = await App.patchChat(c.id, { memory_on: on });
      if (c2) App.flash(on ? 'Memory on for this chat' : 'Memory off: this chat is now the no-memory baseline');
    };
    $('#chat-more').onclick = e => App.chatMenu(e.currentTarget, { ...App.chats.find(x => x.id === c.id), ...this.chat });
    this.bindInspBtn();
  },
  inspBtn() { return `<button class="icon-btn${this.inspOpen ? ' on' : ''}" id="insp-toggle" title="Memory inspector" aria-label="Toggle memory inspector" aria-pressed="${this.inspOpen}">${icon('panel')}</button>`; },
  bindInspBtn() { $('#insp-toggle').onclick = () => this.toggleInspector(); },
  toggleInspector(force) {
    this.inspOpen = force ?? !this.inspOpen;
    localStorage.setItem('insp', this.inspOpen ? '1' : '0');
    this.renderInspector();
    const b = $('#insp-toggle');
    if (b) { b.classList.toggle('on', this.inspOpen); b.setAttribute('aria-pressed', this.inspOpen); }
  },

  editTitle() {
    const btn = $('#ctitle');
    const input = document.createElement('input');
    input.className = 'chat-title-input';
    input.value = this.chat.title;
    input.setAttribute('aria-label', 'Chat title');
    btn.replaceWith(input);
    input.focus(); input.select();
    let done = false;
    const finish = async save => {
      if (done) return; done = true;
      const t = input.value.trim();
      if (save && t && t !== this.chat.title) await App.patchChat(this.chat.id, { title: t });
      else if (save && !t) App.flash("The title can't be empty.", { bad: true });
      this.renderHead();
    };
    input.onkeydown = e => { if (e.key === 'Enter') { e.preventDefault(); finish(true); } if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); finish(false); } };
    input.onblur = () => finish(true);
  },

  onChatPatched(c) {
    this.chat = { ...this.chat, ...c };
    this.renderHead();
    this.renderPicker();
  },

  renderLog() {
    if (!this.messages.length && !this.live) {
      const mode = App.status?.mode;
      this.inner.innerHTML = `
        <div class="chat-empty">
          <div class="big">${icon('brain')}</div>
          <h2>A chat that remembers</h2>
          <p>Tell it things in any chat; it writes them as linked notes in long-term memory and recalls them later, even in a new chat. Only the last few messages stay in its short-term memory.</p>
          ${mode === 'demo' ? `<p class="chip warn" style="margin-top:6px">Demo mode: no language model yet. <a href="#" id="open-settings">Connect Claude</a></p>` : ''}
          <div class="suggest">${SUGGESTIONS.map(([t, s], i) => `<button data-i="${i}"><b>${esc(t)}</b><span>${esc(s)}</span></button>`).join('')}</div>
        </div>`;
      $$('.suggest button', this.inner).forEach(b => b.onclick = () => { this.inp.value = SUGGESTIONS[+b.dataset.i][1]; this.onInput(); this.send(); });
      const os = $('#open-settings');
      if (os) os.onclick = e => { e.preventDefault(); App.openSettings(); };
      return;
    }
    this.inner.innerHTML = this.messages.map((m, i) => this.msgHTML(m, i)).join('') + this.orphanErrorHTML();
    this.bindMessages();
  },

  lastAssistantId() { for (let i = this.messages.length - 1; i >= 0; i--) if (this.messages[i].role === 'assistant') return this.messages[i].id; return null; },

  msgHTML(m, i) {
    const last = i === this.messages.length - 1;
    if (m.role === 'user') {
      return `<div class="msg user${last ? ' last' : ''}" data-id="${m.id}">
        <div class="bubble">${esc(m.content)}</div>
        <div class="msg-foot"><div class="msg-acts">
          <button class="icon-btn" data-act="copy" title="Copy" aria-label="Copy message">${icon('copy')}</button>
          <button class="icon-btn" data-act="edit" title="Edit and resend" aria-label="Edit and resend">${icon('edit')}</button>
        </div></div></div>`;
    }
    const meta = m.meta || {};
    const isLive = this.live && this.live.assistantId === m.id;
    const streaming = isLive && !this.live.answerDone;
    const thinking = isLive ? this.live.thinking : meta.thinking;
    const text = isLive ? this.live.text : m.content;
    const rec = (isLive ? this.live.recall?.items : meta.recalled) || [];
    const src = (isLive ? this.live.recall?.sources : meta.sources) || [];
    const memEv = isLive ? this.live.memory : meta.memory_events;
    const written = (memEv || []).filter(e => e.type === 'created' || e.type === 'merged').length;
    const memorizing = isLive && this.live.answerDone && !this.live.finished && (isLive ? this.live.memoryOn : true);
    const model = meta.model === 'demo' ? 'Demo engine' : (meta.model || '').replace('claude-', '').replace(/-(\d)-(\d)/, ' $1.$2');
    const time = new Date(m.created * 1000).toLocaleTimeString(undefined, { hour: '2-digit', minute: '2-digit' });
    const looked = isLive && streaming && this.live.looked;        // it just searched its memory again
    const phase = !streaming ? '' : looked ? `Searched memory for “${esc(looked.searches[0] || '')}”: ${looked.found ? `${looked.found} more` : 'nothing more'}…` : text ? '' : this.live.phase === 'recall' ? 'Searching memory…' : 'Thinking…';
    const err = meta.error, adapted = meta.adapted;
    const stats = !streaming && meta.latency_ms ? `${App.ms(meta.latency_ms)}${meta.output_tokens ? ` · ${App.num(meta.output_tokens)} tokens out` : ''}` : '';
    return `<div class="msg asst${last ? ' last' : ''}${this.selected === m.id ? ' sel' : ''}" data-id="${m.id}">
      <div class="msg-head"><span class="av">${icon('brain')}</span><b>Brain</b><span class="meta">${time}${model ? ' · ' + esc(model) : ''}</span></div>
      ${thinking ? `<details class="thinking"${streaming && !text ? ' open' : ''}><summary>${icon('chev', 'chev')}<span class="${streaming && !text ? 'shimmer' : ''}">${streaming && !text ? 'Thinking' : 'Thought process'}</span></summary><div class="th-body">${esc(thinking)}</div></details>` : ''}
      ${phase && !text && (looked || !thinking) ? `<div class="phase-line"><span class="dot run"></span><span class="shimmer">${phase}</span></div>` : ''}
      <div class="msg-body${streaming ? ' cursor' : ''}">${md(text || '')}</div>
      ${phase && text ? `<div class="phase-line"><span class="dot run"></span><span class="shimmer">${phase}</span></div>` : ''}
      ${meta.stopped || (isLive && this.live.stopped) ? '<div class="msg-note">Stopped.</div>' : ''}
      ${meta.truncated ? '<div class="msg-note">The reply hit the length limit and was cut off.</div>' : ''}
      ${err ? `<div class="msg-err">${icon('alert')}<span class="grow">${esc(err.message)}</span><button data-act="regen">${icon('retry')} Retry</button></div>` : ''}
      ${streaming ? '' : `<div class="msg-foot">
        ${meta.memory_on === false ? '<span class="chip" title="Memory was off for this reply">memory off</span>' : `<button class="chip accent" data-act="inspect" title="Show what was recalled">${icon('brain')} ${rec.length} memor${rec.length === 1 ? 'y' : 'ies'}${src.length ? ` · ${src.length} from repositories` : ''}</button>`}
        ${memorizing ? `<span class="chip"><span class="dot mem"></span> writing to memory…</span>` : written ? `<button class="chip good" data-act="inspect" title="Show what was written">${icon('plusnote')} ${written} note${written === 1 ? '' : 's'} written</button>` : ''}
        ${adapted && !adapted.undone ? `<span class="chip good adapted" title="${esc(adapted.rule)}">${icon('evolve')}<span>${{ here: 'In this chat', learned: 'Learned', changed: 'Changed a rule' }[adapted.what]}: ${esc(adapted.title)}</span><button data-act="undo-adapt" aria-label="Undo: ${esc(adapted.title)}">Undo</button></span>` : ''}
        <span class="msg-stats">${stats}</span>
        <span class="spacer"></span>
        <div class="msg-acts">
          <button class="icon-btn" data-act="copy" title="Copy" aria-label="Copy reply">${icon('copy')}</button>
          ${m.id === this.lastAssistantId() ? `<button class="icon-btn" data-act="regen" title="Regenerate" aria-label="Regenerate reply">${icon('retry')}</button>` : ''}
          <button class="icon-btn" data-act="inspect" title="Inspect memory for this reply" aria-label="Inspect memory for this reply">${icon('panel')}</button>
        </div></div>`}
    </div>`;
  },

  orphanErrorHTML() {
    // a failed turn whose reply never started: the error sits under the user's message
    if (!this.orphanError) return '';
    return `<div class="msg asst"><div class="msg-err">${icon('alert')}<span class="grow">${esc(this.orphanError)}</span><button data-act="regen">${icon('retry')} Retry</button><button data-act="dismiss" class="ghost">Dismiss</button></div></div>`;
  },

  async undoAdapt(m, b) {
    b.disabled = true;
    try {
      await App.api('POST', `/api/memory/adapt/${m.meta.adapted.id}/undo`);
      App.flash('Undone. It only comes back if you ask for it.');
    } catch (e) { App.flash(e.status === 404 ? 'This was undone already.' : e.message, { bad: e.status !== 404 }); if (e.status !== 404) { b.disabled = false; return; } }
    m.meta = { ...m.meta, adapted: { ...m.meta.adapted, undone: true } };
    this.rerenderMessage(m.id);
    App.poll();
  },

  bindMessages() {
    $$('.msg', this.inner).forEach(el => {
      const id = el.dataset.id;
      const m = this.messages.find(x => x.id === id);
      $$('[data-act]', el).forEach(b => b.onclick = e => {
        e.stopPropagation();
        const act = b.dataset.act;
        if (act === 'copy') App.copy(m.content);
        else if (act === 'edit') this.startEdit(id);
        else if (act === 'regen') this.regenerate();
        else if (act === 'inspect') { this.selected = id; this.toggleInspector(true); }
        else if (act === 'undo-adapt') this.undoAdapt(m, b);
        else if (act === 'dismiss') { this.orphanError = null; this.renderLog(); }
      });
    });
  },

  rerenderMessage(id) {
    const el = $(`.msg[data-id="${id}"]`, this.inner);
    const i = this.messages.findIndex(m => m.id === id);
    if (!el || i < 0) return this.renderLog();
    const open = $('details.thinking', el)?.open;
    el.outerHTML = this.msgHTML(this.messages[i], i);
    const nel = $(`.msg[data-id="${id}"]`, this.inner);
    nel.style.animation = 'none';
    const d = $('details.thinking', nel);
    if (d && open !== undefined && !(this.live && this.live.assistantId === id && !this.live.text)) d.open = open;
    this.bindMessages();
  },

  // streamed text: only the body (and thinking) change, redrawn at most once a frame
  paintLive() {
    if (this._raf) return;
    this._raf = requestAnimationFrame(() => {
      this._raf = null;
      const L = this.live;
      if (!L || !L.assistantId) return;
      const el = $(`.msg[data-id="${L.assistantId}"]`, this.inner);
      if (!el) return;
      const hadText = el.dataset.hasText === '1';
      const hadThinking = !!$('details.thinking', el);
      if ((!!L.text) !== hadText || (!!L.thinking) !== hadThinking) {
        this.rerenderMessage(L.assistantId);
        const nel = $(`.msg[data-id="${L.assistantId}"]`, this.inner);
        if (nel) nel.dataset.hasText = L.text ? '1' : '0';
      } else {
        const body = $('.msg-body', el);
        body.innerHTML = md(L.text);
        const th = $('.th-body', el);
        if (th) th.textContent = L.thinking;
      }
      this.scrollBottom();
    });
  },

  scrollBottom(force) {
    if (force || this.stickBottom) {
      this.log.scrollTop = this.log.scrollHeight;
      this.stickBottom = true;
      $('#jump').hidden = true;
    }
  },

  // ---------------- composer ----------------
  onInput() {
    const t = this.inp;
    t.style.height = 'auto';
    t.style.height = Math.min(t.scrollHeight, innerHeight * 0.4) + 'px';
    const n = t.value.length;
    const c = $('#count');
    c.textContent = n > 2000 ? `${n.toLocaleString()} / ${MAX_LEN.toLocaleString()}` : '';
    c.classList.toggle('over', n > MAX_LEN);
    this.renderSend();
    clearTimeout(this._dt);
    this._dt = setTimeout(() => this.saveDraft(), 400);
  },
  onKey(e) {
    if (e.key === 'Enter' && !e.shiftKey && !e.isComposing && e.keyCode !== 229) {
      e.preventDefault();
      if (!this.busy()) this.send();
    }
  },
  renderSend() {
    const b = $('#send');
    if (!b) return;
    const busy = this.busy();
    b.classList.toggle('stop', busy);
    b.innerHTML = icon(busy ? 'stop' : 'send');
    b.setAttribute('aria-label', busy ? 'Stop' : 'Send');
    b.title = busy ? 'Stop (Esc)' : 'Send (Enter)';
    const v = this.inp.value;
    b.disabled = !busy && (!v.trim() || v.length > MAX_LEN || this._sending);
  },
  renderPicker() {
    const p = $('#model-picker');
    if (!p) return;
    const s = this.settings;
    const demo = App.status?.mode === 'demo';
    if (!s) { p.innerHTML = ''; return; }
    const cur = (this.chat && this.chat.model) || s.settings.answer_model;
    const m = s.answer_models.find(x => x.id === cur) || s.answer_models[0];
    p.innerHTML = `<button type="button" id="model-btn" aria-haspopup="menu" aria-expanded="false" title="${demo ? 'Demo mode: no model is called. Connect Claude in Settings.' : 'Model for this chat'}">${icon('spark')} ${demo ? 'Demo engine' : esc(m.name)} ${icon('down')}</button>`;
    $('#model-btn').onclick = e => {
      if (demo) return App.openSettings();
      App.menu(e.currentTarget, s.answer_models.map(x => ({
        label: x.name, sub: x.desc + (x.id === s.settings.answer_model ? ' · default' : ''), checked: x.id === cur,
        run: async () => {
          if (!this.chat) { s.settings.answer_model = x.id; await App.api('PUT', '/api/settings', { settings: { answer_model: x.id } }).catch(() => {}); return this.renderPicker(); }
          App.patchChat(this.chat.id, { model: x.id });
        },
      })), 'up');
    };
  },
  onStatus() { this.renderPicker(); },

  // ---------------- sending ----------------
  async send(opts = {}) {
    if (this.busy() || this._sending) return;
    const text = opts.text ?? this.inp.value;
    if (!opts.regenerate && !text.trim()) return;
    if (text.length > MAX_LEN) return App.flash(`The message is too long (limit ${MAX_LEN.toLocaleString()} characters).`, { bad: true });
    this._sending = true;
    this.renderSend();
    try {
      if (!this.chatId) {
        const c = await App.api('POST', '/api/chats', {});
        localStorage.removeItem('draft:new');
        this.chatId = c.id; this.chat = c; this._draft = this.draftKey();
        history.replaceState(null, '', `#/chat/${c.id}`);
        App.refreshChats();
        this.renderHead();
      }
      const cid = this.chatId;
      this.orphanError = null;
      // local view: what the server is about to do
      if (opts.regenerate) {
        const lastUser = [...this.messages].reverse().find(m => m.role === 'user');
        if (lastUser) this.messages = this.messages.slice(0, this.messages.indexOf(lastUser));
      } else if (opts.edit_of) {
        const i = this.messages.findIndex(m => m.id === opts.edit_of);
        if (i >= 0) this.messages = this.messages.slice(0, i);
      }
      if (!opts.regenerate && !opts.edit_of) { this.inp.value = ''; this.onInput(); localStorage.removeItem(this.draftKey()); }
      this.live = { chatId: cid, text: '', thinking: '', phase: 'recall', answerDone: false, finished: false, memory: null, memoryOn: this.chat?.memory_on !== false, pendingText: text };
      this.renderLog();
      this.scrollBottom(true);
      this.renderSend();
      this.abort = new AbortController();
      const r = await fetch(`/api/chats/${cid}/send`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, signal: this.abort.signal,
        body: JSON.stringify({ text: opts.regenerate ? '' : text, edit_of: opts.edit_of || null, regenerate: !!opts.regenerate }),
      });
      if (!r.ok) {
        let msg = `${r.status}`;
        try { msg = (await r.json()).detail || msg; } catch {}
        this.live = null;
        if (!opts.regenerate && !opts.edit_of) { this.inp.value = text; this.onInput(); }
        await this.reload();
        App.flash(msg, { bad: true });
        return;
      }
      App.setOnline(true);
      this._sending = false;
      this.consume(r.body.getReader(), cid);
    } catch (e) {
      if (e.name === 'AbortError') return;
      App.setOnline(false);
      this.live = null;
      if (!opts.regenerate && !opts.edit_of && !this.inp.value) { this.inp.value = text; this.onInput(); }
      App.flash("Couldn't send: the server isn't reachable. Your message is back in the box.", { bad: true });
      this.renderLog();
    } finally {
      this._sending = false;
      this.renderSend();
    }
  },

  regenerate() {
    if (this.busy()) return;
    this.send({ regenerate: true });
  },

  startEdit(id) {
    if (this.busy()) return App.flash('Wait for the answer to finish, or stop it.');
    const el = $(`.msg[data-id="${id}"]`, this.inner);
    const m = this.messages.find(x => x.id === id);
    if (!el || !m) return;
    el.innerHTML = `<div class="user-edit"><label class="sr" for="edit-${id}">Edit message</label><textarea id="edit-${id}">${esc(m.content)}</textarea>
      <div class="row end"><span class="meta" style="margin-right:auto">Replies after this message are replaced.</span><button data-x="cancel">Cancel</button><button class="primary" data-x="save">Send</button></div></div>`;
    const ta = $('textarea', el);
    ta.style.height = Math.min(ta.scrollHeight + 4, innerHeight * 0.5) + 'px';
    ta.focus(); ta.setSelectionRange(ta.value.length, ta.value.length);
    const save = () => {
      const t = ta.value.trim();
      if (!t) return App.flash("The message can't be empty.", { bad: true });
      if (t.length > MAX_LEN) return App.flash('The message is too long.', { bad: true });
      this.send({ text: t, edit_of: id });
    };
    $('[data-x=cancel]', el).onclick = () => this.renderLog();
    $('[data-x=save]', el).onclick = save;
    ta.onkeydown = e => {
      if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) { e.preventDefault(); save(); }
      if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); this.renderLog(); }
    };
  },

  async stop() {
    if (!this.live || !this.chatId) return;
    this.live.stopped = true;
    try { await App.api('POST', `/api/chats/${this.chatId}/stop`); }
    catch (e) { App.flash(e.message, { bad: true }); }
  },

  // re-attach to a running turn (after switching back, a reload or a dropped connection)
  async attach() {
    const cid = this.chatId;
    this.detach();
    this.abort = new AbortController();
    try {
      const r = await fetch(`/api/chats/${cid}/stream`, { signal: this.abort.signal });
      if (!r.ok) return;
      this.live = { chatId: cid, text: '', thinking: '', phase: 'recall', answerDone: false, finished: false, memory: null, memoryOn: this.chat?.memory_on !== false, replay: true };
      this.renderSend();
      this.consume(r.body.getReader(), cid);
    } catch (e) { if (e.name !== 'AbortError') App.setOnline(false); }
  },

  reconnect() { if (this.chatId) this.reload().then(() => { if (this.chat?.running) this.attach(); }); },

  detach() {
    if (this.abort) { this.abort.abort(); this.abort = null; }
    this.reader = null;
    if (this._raf) { cancelAnimationFrame(this._raf); this._raf = null; }
  },

  async reload() {
    if (!this.chatId) return;
    try {
      const d = await App.api('GET', `/api/chats/${this.chatId}`);
      this.chat = d.chat; this.messages = d.messages;
    } catch {}
    this.renderLog(); this.renderInspector(); this.renderSend();
  },

  async consume(reader, cid) {
    this.reader = reader;
    const dec = new TextDecoder();
    let buf = '';
    let ended = false;
    try {
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        if (this.chatId !== cid || this.reader !== reader) return;
        buf += dec.decode(value, { stream: true });
        let i;
        while ((i = buf.indexOf('\n\n')) >= 0) {
          const chunk = buf.slice(0, i); buf = buf.slice(i + 2);
          const line = chunk.split('\n').find(l => l.startsWith('data: '));
          if (!line) continue;
          let ev;
          try { ev = JSON.parse(line.slice(6)); } catch { continue; }
          if (ev.type === 'end') ended = true;
          this.onEvent(ev);
        }
      }
    } catch (e) {
      if (e.name === 'AbortError' || this.chatId !== cid) return;
    }
    if (this.chatId !== cid || this.reader !== reader) return;
    if (!ended) {
      // the connection dropped mid-turn: the turn goes on on the server, so re-attach
      App.flash('Connection lost. Reconnecting…');
      setTimeout(async () => {
        if (this.chatId !== cid) return;
        await this.reload();
        if (this.chat?.running) this.attach(); else { this.live = null; this.renderLog(); this.renderSend(); }
      }, 1200);
    }
  },

  onEvent(ev) {
    const L = this.live;
    if (!L) return;
    switch (ev.type) {
      case 'title':
        if (this.chat) { this.chat.title = ev.title; this.renderHead(); }
        App.refreshChats();
        break;
      case 'user': {
        if (!this.messages.find(m => m.id === ev.message.id)) this.messages.push(ev.message);
        L.userId = ev.message.id;
        if (!L.replay) App.refreshChats();      // the sidebar shows the running dot at once
        this.renderLog();
        this.scrollBottom(true);
        break;
      }
      case 'phase':
        L.phase = ev.phase;
        this.renderInspector();
        if (ev.phase === 'memorize') { const m = this.messages.find(x => x.id === L.assistantId); if (m) this.rerenderMessage(m.id); }
        break;
      case 'recall':
        L.recall = ev;
        App.lastRecall = ev.items.map(i => i.id);
        this.renderInspector();
        break;
      case 'assistant_start': {
        L.assistantId = ev.message.id;
        L.text = ''; L.thinking = '';
        const ex = this.messages.find(m => m.id === ev.message.id);
        if (!ex) this.messages.push(ev.message);
        this.selected = null;
        this.renderLog();
        this.scrollBottom(true);
        break;
      }
      case 'search':
        // the answer model searched memory again: what it found joins what was recalled
        L.searches = [...(L.searches || []), { searches: ev.searches, found: ev.found }];
        if (L.recall) L.recall = { ...L.recall, items: [...L.recall.items, ...ev.items.filter(x => !L.recall.items.some(i => i.id === x.id))] };
        App.lastRecall = (L.recall?.items || []).map(i => i.id);
        L.looked = ev;
        if (L.assistantId) this.rerenderMessage(L.assistantId);
        this.renderInspector();
        break;
      case 'thinking': L.thinking += ev.text; this.paintLive(); break;
      case 'text':
        L.text += ev.text;
        if (L.looked) { L.looked = null; this.rerenderMessage(L.assistantId); }
        else this.paintLive();
        break;
      case 'error':
        L.error = ev;
        if (!ev.message_id) this.orphanError = ev.message;
        break;
      case 'warning': App.flash(ev.message, { bad: true }); break;
      case 'done': {
        L.answerDone = true;
        L.metrics = ev.metrics;
        if (ev.message) {
          const i = this.messages.findIndex(m => m.id === ev.message.id);
          if (i >= 0) this.messages[i] = ev.message; else this.messages.push(ev.message);
        } else {
          this.messages = this.messages.filter(m => m.id !== L.assistantId);
          L.assistantId = null;
        }
        if (this._raf) { cancelAnimationFrame(this._raf); this._raf = null; }
        this.renderLog();
        this.renderInspector();
        this.renderSend();
        this.scrollBottom();
        App.refreshChats();
        break;
      }
      case 'adapted': {                          // what the message said about how to help
        const m = this.messages.find(x => x.id === L.assistantId);
        if (m) { m.meta = { ...m.meta, adapted: ev.change }; this.rerenderMessage(m.id); }
        break;
      }
      case 'memory': {
        L.memory = ev.events || [];
        L.memoryMs = ev.ms;
        const m = this.messages.find(x => x.id === L.assistantId);
        if (m) { m.meta = { ...m.meta, memory_events: L.memory, memorize_ms: ev.ms }; }
        App.poll();
        break;
      }
      case 'end': {
        L.finished = true;
        L.answerDone = true;
        const id = L.assistantId;
        this.live = null;
        this.selected = this.selected || id;
        this.renderLog();
        this.renderInspector();
        this.renderSend();
        App.refreshChats();
        break;
      }
    }
  },

  // ---------------- inspector ----------------
  turnData() {
    const L = this.live;
    if (L && (!this.selected || this.selected === L.assistantId)) {
      return {
        live: true, phase: L.phase, answerDone: L.answerDone, finished: L.finished, memoryOn: L.memoryOn,
        recalled: L.recall?.items, searches: L.searches || [], sources: L.recall?.sources || [], recallMs: L.recall?.ms, shortTerm: L.recall?.short_term,
        ctx: L.recall?.context_tokens, full: L.recall?.full_history_tokens,
        latency: L.metrics?.latency_ms, memory: L.memory, memoryMs: L.memoryMs, error: L.error,
        windowFrom: this.messages.length,
      };
    }
    const id = this.selected || this.lastAssistantId();
    const m = this.messages.find(x => x.id === id);
    if (!m) return null;
    const meta = m.meta || {};
    return {
      live: false, messageId: m.id, memoryOn: meta.memory_on !== false, recalled: meta.recalled || [], searches: meta.searches || [], sources: meta.sources || [],
      recallMs: meta.recall_ms, shortTerm: meta.short_term, ctx: meta.context_tokens, full: meta.full_history_tokens,
      latency: meta.latency_ms, memory: meta.memory_events, memoryMs: meta.memorize_ms, error: meta.error,
      windowFrom: this.messages.indexOf(m) - 1, finished: true, answerDone: true,
    };
  },

  renderInspector() {
    const box = $('#insp');
    if (!box) return;
    box.classList.toggle('closed', !this.inspOpen);
    if (!this.inspOpen) { box.innerHTML = ''; return; }
    const d = this.turnData();
    const head = `<div class="insp-head"><b>Memory inspector</b>${d && !d.live && this.lastAssistantId() !== d.messageId ? `<button class="ghost" id="insp-latest" style="font-size:12px;padding:2px 8px">Latest</button>` : ''}<button class="icon-btn" id="insp-close" aria-label="Close inspector">${icon('x')}</button></div>`;
    if (!d) {
      box.innerHTML = head + `<div class="insp-body"><div class="insp-empty">Send a message to see how memory works: what is recalled from long-term memory, what stays in short-term memory, and which notes are written afterwards.</div>
        <div class="insp-sec"><h4>Long-term memory</h4><div class="ctxbar"><span><b>${App.status?.notes ?? 0}</b> notes in memory</span><a href="#/graph">Open the knowledge graph →</a></div></div></div>`;
      this.bindInspector();
      return;
    }
    const step = (name, state, ms, label) => `<div class="step ${state}"><span class="sdot">${icon('check')}</span>${label}<span class="ms">${ms != null && state === 'done' ? App.ms(ms) : ''}</span></div>`;
    const off = !d.memoryOn;
    const recallState = off ? 'skip' : d.live && d.phase === 'recall' && !d.recalled ? 'active' : 'done';
    const answerState = d.answerDone ? 'done' : (d.recalled || off) ? 'active' : '';
    const memState = off ? 'skip' : d.error ? 'skip' : d.memory ? 'done' : d.answerDone ? 'active' : '';
    const steps = `<div class="steps">
      ${step('recall', recallState, d.recallMs, off ? 'Recall (memory off)' : 'Recall from long-term memory')}
      ${step('answer', answerState, d.latency, 'Answer')}
      ${step('memorize', memState, d.memoryMs, off ? 'Write to memory (off)' : 'Write to long-term memory')}
    </div>`;
    const ctx = d.ctx ? `<div class="insp-sec"><h4>Context sent <em>${App.num(d.ctx)} tokens</em></h4><div class="ctxbar">
        <div class="bar"><i style="width:${Math.max(3, Math.min(100, d.ctx / Math.max(d.full, d.ctx) * 100))}%"></i></div>
        <span>${off ? 'Memory off: the whole conversation is sent.' : d.full > d.ctx ? `<b>${Math.round((1 - d.ctx / d.full) * 100)}%</b> smaller than sending the whole chat (${App.num(d.full)} tokens).` : `The whole chat still fits in short-term memory (${App.num(d.full)} tokens).`}</span>
      </div></div>` : '';
    const st = d.shortTerm;
    const win = st ? this.messages.slice(Math.max(0, d.windowFrom - st.messages), Math.max(0, d.windowFrom)) : [];
    const stm = st ? `<div class="insp-sec"><h4>Short-term memory <em>${st.messages} of ${st.total_messages} messages</em></h4>
      ${st.messages ? `<div class="stm">${win.map(m => `<div class="${m.role === 'user' ? 'u' : 'a'}" title="${esc(m.content.slice(0, 300))}">${esc(m.content.slice(0, 120))}</div>`).join('')}</div>` : '<div class="insp-empty">Nothing yet: this was the first message.</div>'}
      ${st.total_messages > st.messages ? `<div class="insp-empty" style="margin-top:6px">${st.total_messages - st.messages} older messages are not in context; what matters from them is in long-term memory.</div>` : ''}</div>` : '';
    const rec = d.recalled;
    const recSec = off ? '' : `<div class="insp-sec"><h4>Recalled <em>${rec ? rec.length : '…'}</em></h4>
      ${!rec ? '<div class="insp-empty">Searching…</div>' : rec.length ? `<div class="rc-list">${rec.map((r, i) => this.rcardHTML(r, i)).join('')}</div>` : '<div class="insp-empty">Nothing related in long-term memory.</div>'}</div>`;
    const srcSec = off || !d.sources?.length ? '' : `<div class="insp-sec"><h4>From your repositories <em>${d.sources.length}</em></h4>
      <div class="rc-list">${d.sources.map((h, i) => repoHitHTML(h, i)).join('')}</div></div>`;
    const mem = d.memory;
    const memSec = off ? '' : `<div class="insp-sec"><h4>Written to memory <em>${mem ? mem.length + ' change' + (mem.length === 1 ? '' : 's') : ''}</em></h4>
      ${!mem ? (d.answerDone && !d.error ? '<div class="insp-empty"><span class="dot mem"></span> Writing notes, choosing links…</div>' : '<div class="insp-empty">After the answer.</div>') : mem.length ? `<div class="rc-list">${mem.map((e, i) => this.evHTML(e, i)).join('')}</div>` : '<div class="insp-empty">Nothing new worth remembering.</div>'}</div>`;
    const again = off || !d.searches?.length ? '' : `<div class="insp-sec"><h4>Searched again <em>${d.searches.length === 1 ? 'once' : d.searches.length + ' times'}</em></h4>
      <div class="looked">${d.searches.map(x => `<div>${icon('search')}<span>${x.searches.map(q => `“${esc(q)}”`).join(', ')}<br><span class="meta">${x.found ? `${x.found} more note${x.found === 1 ? '' : 's'}` : 'nothing more'}</span></span></div>`).join('')}</div></div>`;
    box.innerHTML = head + `<div class="insp-body">${steps}${ctx}${again}${recSec}${srcSec}${memSec}${stm}</div>`;
    this.bindInspector();
  },

  rcardHTML(r, i) {
    const pct = Math.round(Math.min(1, r.score) * 100);
    const via = r.via === 'search' ? `${icon('search')} found by searching again` : r.via === 'situation' ? `${icon('spark')} fits: ${esc(r.cue || 'this situation')}` : r.via === 'link' && r.path && r.path.length > 1 ? `${icon('link')} via ${r.path.length - 1} link${r.path.length > 2 ? 's' : ''}` : r.vector > 0 && r.keyword > 0 ? 'meaning + words' : r.keyword > 0 ? 'matching words' : 'similar meaning';
    return `<button class="rcard" data-note="${r.id}" style="animation-delay:${i * 40}ms">
      <span class="rc-top"><span class="kind ${r.kind}">${r.kind}</span><b>${esc(r.title || r.content)}</b></span>
      <span class="rc-txt">${esc(r.content)}</span>
      <span class="rc-meta"><span class="bar score" title="Relevance ${pct}%"><i style="width:${pct}%"></i></span><span>${via}</span></span>
    </button>`;
  },

  evHTML(e, i) {
    const map = {
      created: ['plusnote', 'New note', e.links && e.links.length ? `linked to ${e.links.length}: ${e.links.map(l => esc(l.title)).join(', ')}` : 'no links yet'],
      merged: ['merge', 'Merged into', 'the same fact was already known; it got stronger'],
      evolved: ['evolve', 'Updated', 'its context changed because of the new note'],
      superseded: ['replace', 'Replaced', 'an older fact, kept but marked outdated'],
      skipped: ['skip', 'Skipped', 'nothing new'],
    };
    const [ic, verb, sub] = map[e.type] || ['info', e.type, ''];
    return `<button class="ev ${e.type}" ${e.id ? `data-note="${e.id}"` : ''} style="animation-delay:${i * 50}ms">${icon(ic)}<span><b>${verb}</b> ${esc(e.title || e.content || '')}<br><span class="meta">${sub}</span></span></button>`;
  },

  bindInspector() {
    const box = $('#insp');
    const c = $('#insp-close', box); if (c) c.onclick = () => this.toggleInspector(false);
    const l = $('#insp-latest', box); if (l) l.onclick = () => { this.selected = null; this.renderInspector(); };
    $$('[data-note]', box).forEach(b => b.onclick = () => NoteView.open(b.dataset.note));
  },
};

App.pages.chat = ChatPage;
