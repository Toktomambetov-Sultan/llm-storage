// The knowledge graph: notes as nodes (colour = kind, size = strength), links as edges
// (thickness = weight). Force layout on a canvas; drag nodes, pan, wheel/pinch zoom, hover for
// details, click to open. Notes recalled in the latest turn pulse.
const GraphPage = {
  mount(el) {
    this.el = el;
    el.insertAdjacentHTML('beforeend', `<div class="graph-wrap" id="gwrap">
      <canvas id="gcanvas" aria-label="Knowledge graph of memory notes" role="img"></canvas>
      <div class="graph-ui">
        <div class="graph-card"><h1>Knowledge graph</h1><div class="legend" style="margin-top:6px">
          <span><i style="background:var(--epi)"></i>Episodic</span><span><i style="background:var(--sem)"></i>Semantic</span><span><i style="background:var(--pro)"></i>Procedural</span>
          <span class="meta" id="gcount"></span></div></div>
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
    this.hover = null; this.drag = null; this.q = '';
    this.resize = () => this.size();
    addEventListener('resize', this.resize);
    this._theme = () => this.readColors();
    addEventListener('themechange', this._theme);
    this.readColors();
    this.bind();
    $('#gsearch').oninput = e => { this.q = e.target.value.trim().toLowerCase(); this.focusSearch(); };
    $('#gfit').onclick = () => this.fit(true);
    $('#grefresh').onclick = () => App.busy($('#grefresh'), () => this.load());
    $('#gsource').onchange = e => { this.src = e.target.value; this.build(true); };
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
    this.colors = { episodic: g('--epi'), semantic: g('--sem'), procedural: g('--pro'), line: g('--line-2'), ink: g('--ink'), muted: g('--muted'), bg: g('--bg'), accent: g('--accent'), panel: g('--panel') };
  },

  size() {
    const r = this.cv.getBoundingClientRect();
    const dpr = devicePixelRatio || 1;
    this.w = r.width; this.h = r.height;
    this.cv.width = Math.max(1, r.width * dpr); this.cv.height = Math.max(1, r.height * dpr);
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  },

  async load() {
    let g;
    const ov = $('#gload');
    try { g = await App.api('GET', '/api/memory/graph'); }
    catch (e) { if (ov) ov.remove(); return App.flash(e.message, { bad: true }); }
    if (!this.el || !document.contains(this.cv)) return;
    if (ov && g.nodes.length > 60) {
      // the first layout runs synchronously: say what is happening and let that paint first
      $('#gload-t').textContent = `Laying out ${g.nodes.length} notes and ${g.edges.length} links…`;
      await new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)));
    }
    this.g = g;
    this._n = g.nodes.length;
    // sources: imported projects, claude.ai and chats here. Too many for colours to tell apart,
    // so they are a filter instead
    const counts = {};
    g.nodes.forEach(n => { counts[n.source] = (counts[n.source] || 0) + 1; });
    const srcs = Object.entries(counts).sort((a, b) => b[1] - a[1]);
    if (this.src && !counts[this.src]) this.src = '';
    const sel = $('#gsource');
    sel.hidden = srcs.length < 2;
    sel.innerHTML = `<option value="">All sources (${g.nodes.length})</option>` + srcs.map(([s, c]) => `<option value="${esc(s)}"${s === this.src ? ' selected' : ''}>${esc(s)} (${c})</option>`).join('');
    this.build(false);
    if (ov) { ov.classList.add('gone'); setTimeout(() => ov.remove(), 400); }
  },

  build(refit) {
    const g = this.g;
    const keep = this.src ? new Set(g.nodes.filter(n => n.source === this.src).map(n => n.id)) : null;
    const old = refit ? {} : this.byId;
    this.nodes = g.nodes.filter(n => !keep || keep.has(n.id)).map((n, i) => {
      const o = old[n.id];
      const a = i * 2.399963;  // golden-angle spiral start
      const rr = 30 * Math.sqrt(i + 1);
      return { ...n, x: o ? o.x : Math.cos(a) * rr, y: o ? o.y : Math.sin(a) * rr, vx: 0, vy: 0, r: 6 + Math.min(2, n.strength) * 4 };
    });
    this.byId = Object.fromEntries(this.nodes.map(n => [n.id, n]));
    this.edges = g.edges.filter(e => this.byId[e.source] && this.byId[e.target]).map(e => ({ ...e, s: this.byId[e.source], t: this.byId[e.target] }));
    this.deg = {};
    this.edges.forEach(e => { this.deg[e.source] = (this.deg[e.source] || 0) + 1; this.deg[e.target] = (this.deg[e.target] || 0) + 1; });
    $('#gcount').textContent = `${this.nodes.length} note${this.nodes.length === 1 ? '' : 's'} · ${this.edges.length} link${this.edges.length === 1 ? '' : 's'}`;
    $('#gempty').hidden = this.nodes.length > 0;
    this.hover = null;
    this.alpha = 1;
    if (!Object.keys(old).length) { for (let i = 0; i < 120; i++) this.tick(true); this.fit(false); }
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

  focusSearch() {
    if (!this.q) return;
    const n = this.nodes.find(n => n.title.toLowerCase().includes(this.q) || n.tags.some(t => t.toLowerCase().includes(this.q)));
    if (!n) return;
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
        tip.innerHTML = `<b>${esc(n.title)}</b><span class="kind ${n.kind}">${n.kind}</span> <span class="meta">${this.deg[n.id] || 0} links · strength ${n.strength.toFixed(2)} · ${esc(n.source || '')}</span>${n.superseded ? '<br><span class="chip warn">outdated</span>' : ''}`;
        const tx = Math.min(p.x + 14, this.w - 290), ty = Math.min(p.y + 14, this.h - 90);
        tip.style.left = tx + 'px'; tip.style.top = ty + 'px';
      } else tip.hidden = true;
    });
    const up = e => {
      pointers.delete(e.pointerId);
      if (pointers.size < 2) this.pinch = null;
      cv.classList.remove('dragging');
      if (this.drag && !this.drag.moved && this.drag.node) NoteView.open(this.drag.node.id);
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
    const match = this.q ? n => n.title.toLowerCase().includes(this.q) || n.tags.some(t => t.toLowerCase().includes(this.q)) : null;
    for (const e of this.edges) {
      const on = hl && hl.has(e.source) && hl.has(e.target);
      c.strokeStyle = on ? C.accent : C.line;
      c.globalAlpha = hl && !on ? 0.25 : 1;
      c.lineWidth = (on ? 2 : 1) * Math.min(3, e.weight || 1) / v.k * Math.max(1, v.k * 0.8);
      c.beginPath(); c.moveTo(e.s.x, e.s.y); c.lineTo(e.t.x, e.t.y); c.stroke();
    }
    c.globalAlpha = 1;
    const t = performance.now() / 1000;
    for (const n of this.nodes) {
      const dim = (hl && !hl.has(n.id)) || (match && !match(n));
      c.globalAlpha = dim ? 0.25 : n.superseded ? 0.5 : 1;
      if (recalled.has(n.id)) {
        const pr = n.r + 4 + (Math.sin(t * 3) + 1) * 4;
        c.beginPath(); c.arc(n.x, n.y, pr, 0, Math.PI * 2);
        c.fillStyle = C.accent; c.globalAlpha = 0.18; c.fill(); c.globalAlpha = dim ? 0.25 : 1;
      }
      c.beginPath(); c.arc(n.x, n.y, n.r, 0, Math.PI * 2);
      c.fillStyle = C[n.kind] || C.semantic; c.fill();
      c.lineWidth = 2 / v.k; c.strokeStyle = C.bg; c.stroke();
    }
    c.globalAlpha = 1;
    // labels last, only where they fit: hovered and matching notes first, then the most linked.
    // With hundreds of notes, drawing every label turns into an unreadable smear; zoom in to see more.
    const font = getComputedStyle(document.body).fontFamily;
    const fs = 12 / Math.max(v.k, 0.8);
    const order = this.nodes.filter(n => v.k > 0.55 || this.hover === n || (match && match(n)))
      .map(n => [n, (this.hover === n ? 1e6 : 0) + (match && match(n) ? 1e5 : 0) + (this.deg[n.id] || 0) * 10 + n.r])
      .sort((a, b) => b[1] - a[1]);
    const placed = [];
    c.textAlign = 'center'; c.textBaseline = 'top';
    for (const [n] of order) {
      const label = n.title.length > 34 ? n.title.slice(0, 32) + '…' : n.title;
      c.font = `${this.hover === n ? 600 : 500} ${fs}px ${font}`;
      const w = c.measureText(label).width, y = n.y + n.r + 4 / v.k;
      const box = [n.x - w / 2 - 3 / v.k, y - 2 / v.k, n.x + w / 2 + 3 / v.k, y + fs + 2 / v.k];
      const sx0 = box[0] * v.k + v.x, sx1 = box[2] * v.k + v.x, sy0 = box[1] * v.k + v.y, sy1 = box[3] * v.k + v.y;
      if (sx1 < 0 || sx0 > this.w || sy1 < 0 || sy0 > this.h) continue;            // off screen
      const must = this.hover === n;
      if (!must && placed.some(b => box[0] < b[2] && box[2] > b[0] && box[1] < b[3] && box[3] > b[1])) continue;
      placed.push(box);
      if (placed.length > 220 && !must) break;
      const dim = (hl && !hl.has(n.id)) || (match && !match(n));
      c.fillStyle = dim ? C.muted : C.ink;
      c.globalAlpha = dim ? 0.5 : 1;
      c.fillText(label, n.x, y);
    }
    c.restore();
  },
};

App.pages.graph = GraphPage;
