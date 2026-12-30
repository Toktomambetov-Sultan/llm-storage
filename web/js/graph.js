// The knowledge graph: notes as nodes (colour = kind, project or topic; size = strength), links as edges
// (thickness = weight, dashed = made only because two notes read alike). The most linked notes are always named. Force layout on a canvas; drag nodes, pan, wheel/pinch zoom, hover for
// details, click to open. Notes recalled in the latest turn pulse. Of a large memory only the best linked and
// strongest notes are drawn; opening one, or finding one by name, brings in the notes around it.
const HUBS = 10;            // this many of the most linked notes keep their name at any zoom
const GROUPS = 6;           // colours for the largest projects or topics; more could not be told apart, so the rest is "Other"
const bare = s => (s || '').toLowerCase().replace(/[^\p{L}\p{N}]+/gu, '');

const GraphPage = {
  mount(el) {
    this.el = el;
    el.insertAdjacentHTML('beforeend', `<div class="graph-wrap" id="gwrap">
      <canvas id="gcanvas" aria-label="Knowledge graph of memory notes" role="img"></canvas>
      <div class="graph-ui">
        <div class="graph-card graph-head"><div class="row"><h1>Knowledge graph</h1><span class="meta" id="gcount"></span>
          <select id="gcolor" aria-label="Color notes by"><option value="kind">Color by kind</option><option value="project">Color by project</option><option value="topic">Color by topic</option></select></div>
          <div class="legend" id="glegend" role="group" aria-label="Colors: press one to show only its notes"></div></div>
        <span class="spacer"></span>
        <div class="graph-card row" style="padding:6px">
          <select id="gsource" aria-label="Show notes from" hidden></select>
          <input type="search" id="gsearch" placeholder="Find a note" aria-label="Find a note" style="width:200px;padding:5px 9px">
          <button class="icon-btn" id="gfit" title="Fit to screen" aria-label="Fit to screen">${icon('fit')}</button>
          <button class="icon-btn" id="grefresh" title="Reload" aria-label="Reload graph">${icon('refresh')}</button>
        </div>
      </div>
      <div class="gtip" id="gtip" hidden></div>
      <div class="graph-loading" id="gload" role="status"><div class="gl-in"><div class="gl-dots"><i></i><i></i><i></i></div><span id="gload-t">Loading your notes…</span></div></div>
      <div class="graph-empty" id="gempty" hidden><div class="empty-state">${icon('graph')}<h3>No notes yet</h3><p>As the agent writes memories, they appear here, linked to related ones.</p></div></div>
    </div>`);
    this.cv = $('#gcanvas');
    this.ctx = this.cv.getContext('2d');
    this.view = { x: 0, y: 0, k: 1 };
    this.nodes = []; this.edges = []; this.byId = {};
    this.hover = null; this.drag = null; this.q = ''; this.only = null;
    this.colorBy = localStorage.getItem('brain.graph.color') || 'kind';
    if (!['kind', 'project', 'topic'].includes(this.colorBy)) this.colorBy = 'kind';
    $('#gcolor').value = this.colorBy;
    $('#gcolor').onchange = e => { this.colorBy = e.target.value; localStorage.setItem('brain.graph.color', this.colorBy); this.only = null; this.group(); };
    this.resize = () => this.size();
    addEventListener('resize', this.resize);
    this._theme = () => this.readColors();
    addEventListener('themechange', this._theme);
    this.readColors();
    this.bind();
    $('#gsearch').oninput = e => { this.q = e.target.value.trim().toLowerCase(); this.focusSearch(); };
    $('#gfit').onclick = () => this.fit(true);
    $('#grefresh').onclick = () => App.busy($('#grefresh'), () => this.load());
    $('#gsource').onchange = e => { this.src = e.target.value; this.part ? this.load(true) : this.build(true); };
    this.size();
    this.load();
    this.running = true;
    const loop = () => { if (!this.running) return; this.tick(); this.draw(); this.raf = requestAnimationFrame(loop); };
    loop();
  },
  unmount() {
    this.running = false;
    cancelAnimationFrame(this.raf);
    removeEventListener('resize', this.resize);
    removeEventListener('themechange', this._theme);
  },
  refresh() { this.load(); },
  onStatus(s) { if (this._n !== undefined && s.notes !== this._n) this.load(); },

  readColors() {
    const cs = getComputedStyle(document.documentElement);
    const g = v => cs.getPropertyValue(v).trim();
    this.colors = { episodic: g('--epi'), semantic: g('--sem'), procedural: g('--pro'), decision: g('--dec'), rule: g('--rul'), line: g('--line-2'), ink: g('--ink'), muted: g('--muted'), bg: g('--bg'), accent: g('--accent'), panel: g('--panel') };
    this.colors.groups = Array.from({ length: GROUPS }, (_, i) => g(`--series-${i + 1}`));
    this.colors.other = g('--faint');
    if (this.g) this.group();
  },

  size() {
    const r = this.cv.getBoundingClientRect();
    const dpr = devicePixelRatio || 1;
    this.w = r.width; this.h = r.height;
    this.cv.width = Math.max(1, r.width * dpr); this.cv.height = Math.max(1, r.height * dpr);
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  },

  async load(refit) {
    let g;
    const seq = this._seq = (this._seq || 0) + 1;
    const ov = $('#gload');
    // a memory drawn in part is asked for one source at a time, so a small project is drawn whole
    const src = this.part && this.src ? `?source=${encodeURIComponent(this.src)}` : '';
    try { g = await App.api('GET', '/api/memory/graph' + src); }
    catch (e) { if (ov) ov.remove(); return App.flash(e.message, { bad: true }); }
    if (seq !== this._seq || !this.el || !document.contains(this.cv)) return;
    if (ov && g.nodes.length > 60) {
      // the first layout runs synchronously: say what is happening and let that paint first
      $('#gload-t').textContent = `Laying out ${g.nodes.length} notes and ${g.edges.length} links…`;
      await new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)));
    }
    this.g = g;
    this._n = g.total;
    this.part = src ? true : g.nodes.length < g.total;
    // sources: imported projects, claude.ai and chats here. Too many for colours to tell apart,
    // so they are a filter instead
    const srcs = g.sources;
    if (this.src && !srcs.some(s => s[0] === this.src)) { this.src = ''; if (src) return this.load(true); }
    const sel = $('#gsource');
    sel.hidden = srcs.length < 2;
    sel.innerHTML = `<option value="">All sources (${g.total})</option>` + srcs.map(([s, c]) => `<option value="${esc(s)}"${s === this.src ? ' selected' : ''}>${esc(s)} (${c})</option>`).join('');
    this.build(!!refit);
    if (ov) { ov.classList.add('gone'); setTimeout(() => ov.remove(), 400); }
  },

  // Which colour each note has. Worked out over all notes, so the source filter never repaints any.
  group() {
    const all = this.g.nodes, C = this.colors;
    let of, names;
    if (this.colorBy === 'kind') {
      of = Object.fromEntries(all.map(n => [n.id, n.kind]));
      names = ['episodic', 'semantic', 'procedural', 'decision', 'rule'].map(k => [k, C[k], k[0].toUpperCase() + k.slice(1)]);
    } else {
      const count = {}, add = k => { if (k) count[k] = (count[k] || 0) + 1; };
      if (this.colorBy === 'project') { of = Object.fromEntries(all.map(n => [n.id, n.source || ''])); Object.values(of).forEach(add); }
      else {
        // a note's topic is its most widely used tag; tags that only repeat a project's name say nothing new
        const projects = [...new Set(all.map(n => bare(n.source)))].filter(Boolean);
        const isProject = t => t.length > 3 && projects.some(p => p.includes(t) || t.includes(p));
        const tags = Object.fromEntries(all.map(n => [n.id, [...new Set(n.tags.map(t => t.toLowerCase().trim()))].filter(t => t && !isProject(bare(t)))]));
        const used = {};
        Object.values(tags).flat().forEach(t => { used[t] = (used[t] || 0) + 1; });
        of = Object.fromEntries(all.map(n => [n.id, tags[n.id].sort((a, b) => used[b] - used[a] || (a < b ? -1 : 1))[0] || '']));
        Object.values(of).forEach(add);
      }
      const top = Object.entries(count).sort((a, b) => b[1] - a[1] || (a[0] < b[0] ? -1 : 1)).slice(0, GROUPS).map(x => x[0]);
      names = top.map((k, i) => [k, C.groups[i], k]);
      const shown = new Set(top);
      let rest = false;
      for (const id in of) if (!shown.has(of[id])) { of[id] = '\0other'; rest = true; }
      if (rest) names.push(['\0other', C.other, 'Other']);
    }
    this.groupOf = of;
    this.groupColor = Object.fromEntries(names.map(([k, c]) => [k, c]));
    if (this.only && !(this.only in this.groupColor)) this.only = null;
    const box = $('#glegend');
    if (!box) return;
    box.innerHTML = names.map(([, c, label], i) => `<button type="button" data-i="${i}" title="Show only these notes"><i style="background:${c}"></i>${esc(label)}</button>`).join('');
    const mark = () => $$('button', box).forEach((b, i) => { b.setAttribute('aria-pressed', this.only === names[i][0]); b.classList.toggle('off', !!this.only && this.only !== names[i][0]); });
    $$('button', box).forEach((b, i) => b.onclick = () => { this.only = this.only === names[i][0] ? null : names[i][0]; this.findHubs(); mark(); });
    mark();
    this.findHubs();
  },

  // the most linked notes, or with one colour picked the most linked of that colour
  findHubs() {
    if (!this.deg) { this.hubs = new Set(); return; }
    this.hubs = new Set(this.nodes.filter(n => this.deg[n.id] && (!this.only || this.groupOf[n.id] === this.only))
      .sort((a, b) => this.deg[b.id] - this.deg[a.id] || b.r - a.r).slice(0, HUBS));
  },

  build(refit) {
    const g = this.g;
    this.group();
    const keep = this.src ? new Set(g.nodes.filter(n => n.source === this.src).map(n => n.id)) : null;
    const old = refit ? {} : this.byId;
    const drawn = Object.keys(old).length > 0;
    // a note that was not drawn before starts next to one it is linked to
    const near = {};
    if (drawn) g.edges.forEach(e => {
      if (old[e.source] && !old[e.target]) near[e.target] = old[e.source];
      if (old[e.target] && !old[e.source]) near[e.source] = old[e.target];
    });
    // and notes that came in with none of their links drawn start together, at the edge
    const edge = { x: 30 * Math.sqrt(g.nodes.length) + 120, y: 0 };
    this.nodes = g.nodes.filter(n => !keep || keep.has(n.id)).map((n, i) => {
      const a = i * 2.399963;  // golden-angle spiral start
      const by = near[n.id] || (drawn && !old[n.id] ? edge : null);
      const o = old[n.id] || (by && { x: by.x + Math.cos(a) * 60, y: by.y + Math.sin(a) * 60 });
      const rr = 30 * Math.sqrt(i + 1);
      return { ...n, x: o ? o.x : Math.cos(a) * rr, y: o ? o.y : Math.sin(a) * rr, vx: 0, vy: 0, r: 6 + Math.min(2, n.strength) * 4 };
    });
    this.byId = Object.fromEntries(this.nodes.map(n => [n.id, n]));
    this.edges = g.edges.filter(e => this.byId[e.source] && this.byId[e.target]).map(e => ({ ...e, s: this.byId[e.source], t: this.byId[e.target] }));
    this.deg = {};
    this.edges.forEach(e => { this.deg[e.source] = (this.deg[e.source] || 0) + 1; this.deg[e.target] = (this.deg[e.target] || 0) + 1; });
    this.findHubs();
    const num = x => x.toLocaleString('en-US');
    const all = this.src ? (g.sources.find(s => s[0] === this.src) || [0, 0])[1] : g.total;
    const c = $('#gcount');
    c.textContent = `${num(this.nodes.length)}${this.nodes.length < all ? ` of ${num(all)}` : ''} note${all === 1 ? '' : 's'} · ${num(this.edges.length)} link${this.edges.length === 1 ? '' : 's'}`;
    c.title = this.nodes.length < all ? 'The best linked and strongest notes. Open a note, or find one by name, to bring in the ones around it.' : '';
    $('#gempty').hidden = this.nodes.length > 0;
    this.hover = null;
    this.alpha = 1;
    if (!drawn) { for (let i = 0; i < 120; i++) this.tick(true); this.fit(false); }
  },

  tick(fast) {
    if (!this.nodes.length || this.alpha < 0.005) return;
    const N = this.nodes, E = this.edges;
    const a = this.alpha;
    // repulsion, only between notes closer than REACH. Notes go into a grid of REACH-sized cells, so
    // each is compared with the notes of its own cell and the neighbouring ones instead of all others.
    const REACH = 500, R2 = REACH * REACH;
    const push = (p, q) => {
      let dx = q.x - p.x, dy = q.y - p.y;
      let d2 = dx * dx + dy * dy;
      if (d2 > R2) return;
      if (d2 < 0.01) { dx = Math.random() - 0.5; dy = Math.random() - 0.5; d2 = dx * dx + dy * dy; }
      const f = (1400 / Math.max(d2, 144)) * a;      // capped: two notes that start close together must not be flung away
      const d = Math.sqrt(d2);
      dx /= d; dy /= d;
      p.vx -= dx * f; p.vy -= dy * f; q.vx += dx * f; q.vy += dy * f;
    };
    const grid = new Map();
    for (const n of N) {
      const k = Math.floor(n.x / REACH) + ',' + Math.floor(n.y / REACH);
      let c = grid.get(k);
      if (!c) grid.set(k, c = []);
      c.push(n);
    }
    for (const [k, c] of grid) {
      for (let i = 0; i < c.length; i++) for (let j = i + 1; j < c.length; j++) push(c[i], c[j]);
      const [cx, cy] = k.split(',').map(Number);
      for (const [ox, oy] of [[1, 0], [-1, 1], [0, 1], [1, 1]]) {      // each neighbouring pair of cells once
        const o = grid.get((cx + ox) + ',' + (cy + oy));
        if (o) for (const p of c) for (const q of o) push(p, q);
      }
    }
    for (const e of E) {
      const dx = e.t.x - e.s.x, dy = e.t.y - e.s.y;
      const d = Math.sqrt(dx * dx + dy * dy) || 1;
      const f = (d - 90) * 0.02 * a * Math.min(2, e.weight || 1);
      const fx = dx / d * f, fy = dy / d * f;
      e.s.vx += fx; e.s.vy += fy; e.t.vx -= fx; e.t.vy -= fy;
    }
    for (const n of N) {
      n.vx -= n.x * 0.004 * a; n.vy -= n.y * 0.004 * a;     // gentle pull to the centre
      if (this.drag && this.drag.node === n) { n.vx = n.vy = 0; continue; }
      n.vx *= 0.82; n.vy *= 0.82;
      const sp = Math.hypot(n.vx, n.vy);
      if (sp > 40) { n.vx *= 40 / sp; n.vy *= 40 / sp; }   // and no step jumps across the canvas
      n.x += n.vx; n.y += n.vy;
    }
    this.alpha *= fast ? 0.97 : 0.985;
  },

  fit(animate) {
    if (!this.nodes.length) return;
    let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
    for (const n of this.nodes) { x0 = Math.min(x0, n.x - n.r); y0 = Math.min(y0, n.y - n.r); x1 = Math.max(x1, n.x + n.r); y1 = Math.max(y1, n.y + n.r); }
    const pad = 90;
    const k = Math.min(2.2, Math.max(0.15, Math.min((this.w - pad * 2) / (x1 - x0 || 1), (this.h - pad * 2 - 40) / (y1 - y0 || 1))));
    const target = { k, x: this.w / 2 - (x0 + x1) / 2 * k, y: this.h / 2 + 20 - (y0 + y1) / 2 * k };
    if (!animate) { this.view = target; return; }
    const from = { ...this.view };
    const t0 = performance.now();
    const step = t => {
      const p = Math.min(1, (t - t0) / 400), e = 1 - Math.pow(1 - p, 3);
      this.view = { k: from.k + (target.k - from.k) * e, x: from.x + (target.x - from.x) * e, y: from.y + (target.y - from.y) * e };
      if (p < 1) requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  },

  // Bring in a note and what is linked to it, when only a part of the memory is drawn.
  async around(id) {
    if (!this.part) return;
    let more;
    const g = this.g;
    try { more = await App.api('GET', `/api/memory/graph?limit=60&around=${encodeURIComponent(id)}`); }
    catch { return; }
    if (g !== this.g || !document.contains(this.cv)) return;         // reloaded meanwhile
    const have = new Set(g.nodes.map(n => n.id)), key = e => [e.source, e.target].sort().join();
    const links = new Set(g.edges.map(key));
    const nodes = more.nodes.filter(n => !have.has(n.id) && (!this.src || n.source === this.src));
    const edges = more.edges.filter(e => !links.has(key(e)));
    if (!nodes.length && !edges.length) return;
    g.nodes.push(...nodes); g.edges.push(...edges);
    this.build(false);
    this.alpha = 0.3;
    for (let i = 0; i < 40; i++) this.tick(true);        // settle at once: a note just searched for must not drift away
    this.alpha = 0;
  },

  focusSearch() {
    clearTimeout(this._find);
    if (!this.q) return;
    const n = this.nodes.find(n => n.title.toLowerCase().includes(this.q) || n.tags.some(t => t.toLowerCase().includes(this.q)));
    if (!n) {
      if (this.part) this._find = setTimeout(async () => {           // not drawn: look in the whole memory
        const q = this.q;
        try {
          const hit = (await App.api('GET', `/api/memory/notes?sort=match&limit=5&q=${encodeURIComponent(q)}`)).notes
            .find(x => (x.title.toLowerCase().includes(q) || x.tags.some(t => t.toLowerCase().includes(q))));
          if (!hit || q !== this.q) return;
          await this.around(hit.id);
          if (q === this.q && this.byId[hit.id]) this.focusSearch();
        } catch { /* the list on the Memory page shows what went wrong */ }
      }, 300);
      return;
    }
    const k = Math.max(this.view.k, 1.2);
    this.view = { k, x: this.w / 2 - n.x * k, y: this.h / 2 - n.y * k };
  },

  toWorld(px, py) { return { x: (px - this.view.x) / this.view.k, y: (py - this.view.y) / this.view.k }; },
  pick(px, py) {
    const p = this.toWorld(px, py);
    let best = null, bd = Infinity;
    for (const n of this.nodes) {
      const d = Math.hypot(n.x - p.x, n.y - p.y);
      if (d < Math.max(n.r + 4, 10 / this.view.k) && d < bd) { best = n; bd = d; }
    }
    return best;
  },

  bind() {
    const cv = this.cv;
    const pos = e => { const r = cv.getBoundingClientRect(); return { x: e.clientX - r.left, y: e.clientY - r.top }; };
    const pointers = new Map();
    cv.addEventListener('pointerdown', e => {
      cv.setPointerCapture(e.pointerId);
      const p = pos(e);
      pointers.set(e.pointerId, p);
      if (pointers.size === 2) { const [a, b] = [...pointers.values()]; this.pinch = { d: Math.hypot(a.x - b.x, a.y - b.y), k: this.view.k }; this.drag = null; return; }
      const n = this.pick(p.x, p.y);
      this.drag = { node: n, sx: p.x, sy: p.y, vx: this.view.x, vy: this.view.y, moved: false };
      cv.classList.add('dragging');
    });
    cv.addEventListener('pointermove', e => {
      const p = pos(e);
      if (pointers.has(e.pointerId)) pointers.set(e.pointerId, p);
      if (this.pinch && pointers.size === 2) {
        const [a, b] = [...pointers.values()];
        const d = Math.hypot(a.x - b.x, a.y - b.y);
        this.zoomAt((a.x + b.x) / 2, (a.y + b.y) / 2, (this.pinch.k * d / this.pinch.d) / this.view.k);
        return;
      }
      if (this.drag) {
        const dx = p.x - this.drag.sx, dy = p.y - this.drag.sy;
        if (Math.abs(dx) + Math.abs(dy) > 3) this.drag.moved = true;
        if (this.drag.node) { const w = this.toWorld(p.x, p.y); this.drag.node.x = w.x; this.drag.node.y = w.y; this.alpha = Math.max(this.alpha, 0.3); }
        else { this.view.x = this.drag.vx + dx; this.view.y = this.drag.vy + dy; }
        return;
      }
      const n = this.pick(p.x, p.y);
      this.hover = n;
      cv.style.cursor = n ? 'pointer' : 'grab';
      const tip = $('#gtip');
      if (n) {
        tip.hidden = false;
        tip.innerHTML = `<b>${esc(n.title)}</b><span class="kind ${n.kind}">${n.kind}</span> <span class="meta">${this.deg[n.id] || 0} links · strength ${n.strength.toFixed(2)} · ${esc(n.source || '')}${n.tags.length ? '<br>' + n.tags.slice(0, 4).map(esc).join(' · ') : ''}</span>${n.superseded ? '<br><span class="chip warn">outdated</span>' : ''}`;
        const tx = Math.min(p.x + 14, this.w - 290), ty = Math.min(p.y + 14, this.h - 90);
        tip.style.left = tx + 'px'; tip.style.top = ty + 'px';
      } else tip.hidden = true;
    });
    const up = e => {
      pointers.delete(e.pointerId);
      if (pointers.size < 2) this.pinch = null;
      cv.classList.remove('dragging');
      if (this.drag && !this.drag.moved && this.drag.node) { NoteView.open(this.drag.node.id); this.around(this.drag.node.id); }
      this.drag = null;
    };
    cv.addEventListener('pointerup', up);
    cv.addEventListener('pointercancel', up);
    cv.addEventListener('pointerleave', () => { this.hover = null; $('#gtip').hidden = true; });
    cv.addEventListener('wheel', e => {
      e.preventDefault();
      const p = pos(e);
      this.zoomAt(p.x, p.y, Math.exp(-e.deltaY * 0.0015));
    }, { passive: false });
  },

  zoomAt(px, py, f) {
    const k = Math.min(4, Math.max(0.1, this.view.k * f));
    f = k / this.view.k;
    this.view.x = px - (px - this.view.x) * f;
    this.view.y = py - (py - this.view.y) * f;
    this.view.k = k;
  },

  draw() {
    const c = this.ctx, C = this.colors, v = this.view;
    c.clearRect(0, 0, this.w, this.h);
    if (!this.nodes.length) return;
    c.save();
    c.translate(v.x, v.y);
    c.scale(v.k, v.k);
    const hl = this.hover ? new Set([this.hover.id, ...this.edges.filter(e => e.s === this.hover || e.t === this.hover).flatMap(e => [e.source, e.target])]) : null;
    const recalled = new Set(App.lastRecall || []);
    const only = this.only ? n => this.groupOf[n.id] === this.only : null;
    const faded = n => (hl && !hl.has(n.id)) || (match && !match(n)) || (only && !only(n) && this.hover !== n);
    const match = this.q ? n => n.title.toLowerCase().includes(this.q) || n.tags.some(t => t.toLowerCase().includes(this.q)) : null;
    for (const e of this.edges) {
      const on = hl && hl.has(e.source) && hl.has(e.target);
      c.strokeStyle = on ? C.accent : C.line;
      c.globalAlpha = (hl && !on) || (only && !on && !(only(e.s) && only(e.t))) ? 0.25 : 1;
      c.setLineDash(e.by === 'similar' && !on ? [4 / v.k, 4 / v.k] : []);
      c.lineWidth = (on ? 2 : 1) * Math.min(3, e.weight || 1) / v.k * Math.max(1, v.k * 0.8);
      c.beginPath(); c.moveTo(e.s.x, e.s.y); c.lineTo(e.t.x, e.t.y); c.stroke();
    }
    c.setLineDash([]);
    c.globalAlpha = 1;
    const t = performance.now() / 1000;
    for (const n of this.nodes) {
      const dim = faded(n);
      c.globalAlpha = dim ? 0.25 : n.superseded ? 0.5 : 1;
      if (recalled.has(n.id)) {
        const pr = n.r + 4 + (Math.sin(t * 3) + 1) * 4;
        c.beginPath(); c.arc(n.x, n.y, pr, 0, Math.PI * 2);
        c.fillStyle = C.accent; c.globalAlpha = 0.18; c.fill(); c.globalAlpha = dim ? 0.25 : 1;
      }
      c.beginPath(); c.arc(n.x, n.y, n.r, 0, Math.PI * 2);
      c.fillStyle = this.groupColor[this.groupOf[n.id]] || C.semantic; c.fill();
      c.lineWidth = 2 / v.k; c.strokeStyle = this.hubs.has(n) ? C.ink : C.bg; c.stroke();
    }
    c.globalAlpha = 1;
    // labels last, only where they fit: hovered and matching notes first, then the most linked;
    // the hubs keep a readable name at any zoom, moved beside or above the dot when the place below is taken.
    // With hundreds of notes, drawing every label turns into an unreadable smear; zoom in to see more.
    const font = getComputedStyle(document.body).fontFamily;
    const order = this.nodes.filter(n => v.k > 0.55 || this.hover === n || this.hubs.has(n) || (match && match(n)))
      .map(n => [n, (this.hover === n ? 1e6 : 0) + (match && match(n) ? 1e5 : 0) + (this.hubs.has(n) ? 1e4 : 0) + (this.deg[n.id] || 0) * 10 + n.r])
      .sort((a, b) => b[1] - a[1]);
    const placed = [];
    c.textAlign = 'center'; c.textBaseline = 'top'; c.lineJoin = 'round';
    for (const [n] of order) {
      const label = n.title.length > 34 ? n.title.slice(0, 32) + '…' : n.title;
      const must = this.hover === n, hub = this.hubs.has(n);
      const fs = 12 / (must || hub ? v.k : Math.max(v.k, 0.8));
      c.font = `${must || hub ? 600 : 500} ${fs}px ${font}`;
      const w = c.measureText(label).width, gap = 4 / v.k;
      const at = (x, y) => [x - w / 2 - 3 / v.k, y - 2 / v.k, x + w / 2 + 3 / v.k, y + fs + 2 / v.k, x, y];
      const free = b => !placed.some(p => b[0] < p[2] && b[2] > p[0] && b[1] < p[3] && b[3] > p[1]);
      const spots = [at(n.x, n.y + n.r + gap)];
      if (hub) {
        const side = n.r + gap * 1.5 + w / 2;
        spots.push(at(n.x, n.y - n.r - gap - fs), at(n.x + side, n.y - fs / 2), at(n.x - side, n.y - fs / 2));
        for (let i = 1; i < 14; i++) spots.push(at(n.x, n.y + n.r + gap + i * (fs + gap)), at(n.x, n.y - n.r - gap - fs - i * (fs + gap)));
      }
      const box = spots.find(free) || (must || hub ? spots[0] : null);
      if (!box) continue;
      const sx0 = box[0] * v.k + v.x, sx1 = box[2] * v.k + v.x, sy0 = box[1] * v.k + v.y, sy1 = box[3] * v.k + v.y;
      if (sx1 < 0 || sx0 > this.w || sy1 < 0 || sy0 > this.h) continue;            // off screen
      placed.push(box);
      if (placed.length > 220 && !must) break;
      const dim = faded(n);
      c.fillStyle = dim ? C.muted : C.ink;
      c.globalAlpha = dim ? 0.5 : 1;
      c.lineWidth = 3 / v.k; c.strokeStyle = C.bg; c.strokeText(label, box[4], box[5]);      // readable over the lines
      c.fillText(label, box[4], box[5]);
    }
    c.restore();
  },
};

App.pages.graph = GraphPage;
