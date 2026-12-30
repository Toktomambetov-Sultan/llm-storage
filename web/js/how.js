// How it works: the neural hero, chapter nav, and fourteen animated scenes. Each scene builds its
// stage from scratch and plays a timeline (Web Animations API) when it scrolls into view;
// Replay restarts it. Leaving the view cancels a running timeline. Reduced motion: every
// scene jumps straight to its final state.
(() => {
const RM = matchMedia('(prefers-reduced-motion: reduce)').matches;
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const NS = 'http://www.w3.org/2000/svg';
const EASE = 'cubic-bezier(.2,.8,.2,1)';
const SPRING = 'cubic-bezier(.34,1.56,.64,1)';
class Cancelled extends Error {}

// ---------------- a scene's toolkit ----------------
function kit(stage, token) {
  const alive = () => token.alive;
  const check = () => { if (!token.alive) throw new Cancelled(); };
  const wait = ms => new Promise((res, rej) => {
    if (RM) return token.alive ? res() : rej(new Cancelled());
    setTimeout(() => (token.alive ? res() : rej(new Cancelled())), ms);
  });
  const svg = document.createElementNS(NS, 'svg');
  svg.setAttribute('class', 'lines');
  svg.setAttribute('viewBox', '0 0 100 100');
  svg.setAttribute('preserveAspectRatio', 'none');
  stage.appendChild(svg);
  const K = {
    alive, check, wait, svg,
    // an element at (x%, y%); center = translate so (x, y) is its middle
    el(cls, html = '', x = 0, y = 0, opts = {}) {
      const d = document.createElement('div');
      d.className = cls;
      d.innerHTML = html;
      d.style.position = 'absolute';
      d.style.left = x + '%'; d.style.top = y + '%';
      if (opts.w) d.style.width = opts.w + '%';
      if (opts.center !== false) d.style.translate = opts.center === 'x' ? '-50% 0' : '-50% -50%';
      if (opts.hidden) d.style.opacity = '0';
      if (opts.style) Object.assign(d.style, opts.style);
      stage.appendChild(d);
      return d;
    },
    async anim(el, frames, o = {}) {
      check();
      const a = el.animate(frames, { duration: RM ? 0 : (o.d ?? 500), delay: RM ? 0 : (o.delay || 0), easing: o.e || EASE, fill: 'forwards' });
      token.anims.add(a);
      try { await a.finished; } catch { throw new Cancelled(); }
      token.anims.delete(a);
      check();
      // keep the end state as inline style, so later animations start from it
      const last = frames[frames.length - 1];
      for (const k in last) if (k !== 'offset' && k !== 'easing') el.style[k] = last[k];
      a.cancel();
    },
    show(el, o = {}) { return K.anim(el, [{ opacity: 0, transform: `translateY(${o.dy ?? 10}px) scale(${o.s ?? 0.96})` }, { opacity: 1, transform: 'none' }], { d: o.d ?? 450, delay: o.delay, e: o.e }); },
    pop(el, o = {}) { return K.anim(el, [{ opacity: 0, transform: 'scale(.3)' }, { opacity: 1, transform: 'scale(1)' }], { d: o.d ?? 420, delay: o.delay, e: SPRING }); },
    hide(el, o = {}) { return K.anim(el, [{ opacity: getComputedStyle(el).opacity }, { opacity: 0 }], { d: o.d ?? 350, delay: o.delay }); },
    moveTo(el, x, y, o = {}) { return K.anim(el, [{ left: el.style.left, top: el.style.top }, { left: x + '%', top: y + '%' }], { d: o.d ?? 600, delay: o.delay, e: o.e }); },
    line(x1, y1, x2, y2, o = {}) {
      const l = document.createElementNS(NS, 'line');
      l.setAttribute('x1', x1); l.setAttribute('y1', y1); l.setAttribute('x2', o.draw ? x1 : x2); l.setAttribute('y2', o.draw ? y1 : y2);
      l.setAttribute('stroke', o.color || 'var(--line-2)');
      l.setAttribute('stroke-width', o.w || 1.5);
      l.setAttribute('stroke-linecap', 'round');
      if (o.dash) l.setAttribute('stroke-dasharray', o.dash);
      if (o.opacity != null) l.setAttribute('opacity', o.opacity);
      svg.appendChild(l);
      l._to = [x2, y2];
      return l;
    },
    drawLine(l, d = 500) {
      check();
      const [x1, y1] = [+l.getAttribute('x1'), +l.getAttribute('y1')];
      const [x2, y2] = l._to;
      if (RM) { l.setAttribute('x2', x2); l.setAttribute('y2', y2); return Promise.resolve(); }
      return new Promise((res, rej) => {
        const t0 = performance.now();
        const f = t => {
          if (!token.alive) return rej(new Cancelled());
          const p = Math.min(1, (t - t0) / d), e = 1 - Math.pow(1 - p, 3);
          l.setAttribute('x2', x1 + (x2 - x1) * e); l.setAttribute('y2', y1 + (y2 - y1) * e);
          p < 1 ? requestAnimationFrame(f) : res();
        };
        requestAnimationFrame(f);
      });
    },
    // a glowing dot travelling from (x1,y1) to (x2,y2)
    async pulse(x1, y1, x2, y2, d = 600) {
      const p = K.el('pulse-dot', '', x1, y1, { center: false });
      await K.anim(p, [{ left: x1 + '%', top: y1 + '%', opacity: 0 }, { opacity: 1, offset: .15 }, { left: x2 + '%', top: y2 + '%', opacity: 1 }], { d, e: 'cubic-bezier(.45,0,.55,1)' });
      p.remove();
    },
    async type(el, text, cps = 38) {
      el.classList.add('caret');
      if (RM) { el.textContent = text; el.classList.remove('caret'); return; }
      for (let i = 1; i <= text.length; i++) {
        check();
        el.textContent = text.slice(0, i);
        await wait(1000 / cps);
      }
      el.classList.remove('caret');
    },
    async count(el, from, to, d = 800, fmt = v => Math.round(v).toLocaleString()) {
      if (RM) { el.textContent = fmt(to); return; }
      const t0 = performance.now();
      while (true) {
        check();
        const p = Math.min(1, (performance.now() - t0) / d);
        el.textContent = fmt(from + (to - from) * (1 - Math.pow(1 - p, 3)));
        if (p >= 1) break;
        await new Promise(r => requestAnimationFrame(r));
      }
    },
    node(x, y, kind = 'sem', label = '', o = {}) {
      const n = K.el(`node ${kind}${o.big ? ' big' : ''}`, '', x, y, { center: false, hidden: o.hidden });
      let lb = null;
      if (label) { lb = K.el('nlabel', label, x, y, { center: false, hidden: o.hidden }); lb.style.translate = '-50% .9em'; }
      return { n, lb, x, y };
    },
  };
  return K;
}

// ---------------- scenes ----------------
const scenes = {};

// 1. The desk fills up and the oldest messages fall off
scenes.desk = async (K, st) => {
  const msgs = [
    ['you', "Hi! I'm Alex", 30], ['ai', 'Hi Alex! How can I help?', 40], ['you', 'My dog is called Pixel', 35], ['ai', 'What a cute name!', 30],
    ['you', 'I live in Berlin', 30], ['ai', 'Great city.', 25], ['you', "I'm vegetarian", 30], ['ai', 'Noted!', 20],
    ['you', 'Plan a dinner for Friday?', 45], ['ai', 'Sure: a lentil curry…', 60], ['you', "What's my dog's name?", 35],
  ];
  K.el('lbl', 'The conversation', 6, 7, { center: false });
  K.el('lbl', 'The model’s desk: everything it re-reads for each reply', 6, 49, { center: false });
  K.el('desk', '', 4, 55, { center: false, w: 92, style: { height: '40%' } });
  const ml = K.el('lbl', 'Desk space', 62, 7, { center: false });
  const meter = K.el('meter', '<i></i>', 62, 14, { center: false, w: 32 });
  const tk = K.el('big-num', '0', 62, 19, { center: false });
  K.el('lbl', 'tokens re-read per reply', 62, 31, { center: false, style: { textTransform: 'none', letterSpacing: 0, fontWeight: 500 } });
  const slots = [];
  for (let r = 0; r < 4; r++) for (let c = 0; c < 2; c++) slots.push([27 + c * 46, 61 + r * 9.4]);
  const onDesk = [];
  let tokens = 0;
  for (const [who, text, t] of msgs) {
    const b = K.el(`bubble ${who}`, text, who === 'you' ? 36 : 26, 26);
    await K.show(b, { d: 350 });
    await K.wait(180);
    if (onDesk.length === 8) {
      const old = onDesk.shift();
      tokens -= old.t;
      const fall = K.el('tag-fall', 'fell off the desk', 88, 62, { hidden: true });
      K.show(fall, { d: 250 });
      await K.anim(old.b, [{ transform: 'none', opacity: 1 }, { transform: 'translate(40%, 60%) rotate(18deg)', opacity: 0 }], { d: 600, e: 'cubic-bezier(.5,0,.75,0)' });
      old.b.remove();
      K.hide(fall, { delay: 500 });
      await Promise.all(onDesk.map((m, i) => K.moveTo(m.b, slots[i][0], slots[i][1], { d: 380 })));
    }
    const [sx, sy] = slots[onDesk.length];
    await K.moveTo(b, sx, sy, { d: 520 });
    onDesk.push({ b, t });
    tokens += t;
    const pct = onDesk.length / 8 * 100;
    const bar = meter.firstChild;
    bar.style.width = pct + '%';
    bar.style.background = pct >= 100 ? 'var(--bad)' : pct > 70 ? 'var(--warn)' : 'var(--good)';
    K.count(tk, tokens - t, tokens, 350).catch(() => {});
    tokens += 0;
  }
  // the punchline: what fell off is gone
  const ans = K.el('bubble ai wrap', 'Sorry, I don’t know your dog’s name.', 30, 40, { w: 40 });
  await K.show(ans, { d: 400 });
  ans.style.borderColor = 'var(--bad)';
  await K.anim(ans, [{ transform: 'translateX(0)' }, { transform: 'translateX(-6px)' }, { transform: 'translateX(6px)' }, { transform: 'translateX(-3px)' }, { transform: 'translateX(0)' }], { d: 450 });
};

// 2. Short-term desk + long-term notes
scenes.two = async (K, st) => {
  K.el('lbl', 'Short-term memory', 6, 9, { center: false });
  K.el('lbl', 'last 4 messages, word for word', 6, 15, { center: false, style: { textTransform: 'none', letterSpacing: 0, fontWeight: 500 } });
  K.el('desk', '', 4, 22, { center: false, w: 42, style: { height: '72%' } });
  K.el('lbl', 'Long-term memory', 56, 9, { center: false });
  K.el('lbl', 'notes that last', 56, 15, { center: false, style: { textTransform: 'none', letterSpacing: 0, fontWeight: 500 } });
  const base = [[70, 34, 'sem'], [86, 30, 'epi'], [62, 56, 'pro'], [80, 52, 'sem'], [92, 70, 'sem'], [68, 80, 'epi']];
  const nodes = base.map(([x, y, k]) => K.node(x, y, k));
  [[0, 1], [0, 3], [2, 3], [3, 4], [2, 5]].forEach(([a, b]) => K.line(base[a][0], base[a][1], base[b][0], base[b][1]));
  const msgs = [
    ['you', 'Hi there!', null], ['you', 'My dog is Pixel', ['Dog: Pixel', 76, 66, 3]], ['ai', 'Lovely name!', null], ['you', 'I live in Berlin', ['Lives in Berlin', 60, 42, 0]],
    ['ai', 'Nice city!', null], ['you', 'I love jazz', null], ['ai', 'Me too!', null], ['you', 'Any jazz bars?', null],
  ];
  const slotY = i => 31 + i * 16;
  const desk = [];
  for (const [who, text, note] of msgs) {
    const b = K.el(`bubble ${who}`, text, 25, 3, { hidden: true });
    b._note = note;
    if (desk.length === 4) {
      const old = desk.shift();
      await Promise.all(desk.map((m, i) => K.moveTo(m, 25, slotY(i), { d: 350 })));
      if (old._note) {
        const [label, nx, ny, link] = old._note;
        await K.anim(old, [{ left: '25%', top: old.style.top, transform: 'scale(1)', opacity: 1 }, { left: nx + '%', top: ny + '%', transform: 'scale(.25)', opacity: .2 }], { d: 700 });
        old.remove();
        const nn = K.node(nx, ny, 'sem', label, { hidden: true });
        await Promise.all([K.pop(nn.n), K.show(nn.lb, { d: 300 })]);
        const l = K.line(nx, ny, base[link][0], base[link][1], { draw: true, color: 'var(--accent)', w: 2 });
        await K.drawLine(l, 400);
      } else {
        const t = K.el('lbl', 'nothing worth keeping', 25, 88, { style: { textTransform: 'none', letterSpacing: 0, color: 'var(--faint)' }, hidden: true });
        K.show(t, { d: 200 });
        await K.anim(old, [{ opacity: 1, transform: 'scale(1)' }, { opacity: 0, transform: 'scale(.8)' }], { d: 400 });
        old.remove();
        K.hide(t, { delay: 300 });
      }
    }
    b.style.opacity = '';
    await K.show(b, { d: 300 });
    await K.moveTo(b, 25, slotY(desk.length), { d: 450 });
    desk.push(b);
    await K.wait(150);
  }
};

// 3. A sentence becomes a note card and a file
scenes.write = async (K, st) => {
  const steps = K.el('steps-mini', ['Read the exchange', 'Write one idea', 'Add keywords & tags', 'Save as a file'].map((s, i) => `<div><i>${i + 1}</i>${s}</div>`).join(''), 5, 34, { center: false });
  const S = $$('div', steps);
  const you = K.el('bubble you', '', 64, 11);
  S[0].classList.add('on');
  await K.show(you, { d: 300 });
  await K.type(you, 'My dog Pixel is afraid of thunderstorms.', 34);
  await K.wait(300);
  const card = K.el('card', `<div class="row"><span class="kind semantic">semantic</span><span class="t" id="w-t"></span></div><div class="c" id="w-c"></div><div class="row" id="w-k"></div><div class="row" id="w-g"></div><div class="c" id="w-x" style="font-style:italic"></div>`, 38, 26, { center: false, w: 56, hidden: true });
  const arrow = K.line(64, 17, 64, 25, { draw: true, color: 'var(--accent)', w: 2 });
  await K.drawLine(arrow, 300);
  S[1].classList.add('on');
  await K.show(card, { d: 450 });
  await K.type($('#w-t', card), 'Pixel is afraid of thunderstorms', 60);
  await K.type($('#w-c', card), 'The user’s dog Pixel is afraid of thunderstorms.', 55);
  S[2].classList.add('on');
  const kws = ['dog', 'Pixel', 'thunderstorms', 'afraid'];
  for (const w of kws) { const c = document.createElement('span'); c.className = 'chip kw'; c.textContent = w; $('#w-k', card).appendChild(c); await K.pop(c, { d: 300 }); }
  for (const w of ['#pets', '#about-user']) { const c = document.createElement('span'); c.className = 'chip'; c.textContent = w; $('#w-g', card).appendChild(c); await K.pop(c, { d: 300 }); }
  await K.type($('#w-x', card), 'About the user’s pet and what scares him.', 70);
  await K.wait(250);
  S[3].classList.add('on');
  const f = K.el('file', '📄 memory/notes/n-20261226-4f2a1c.md <b style="color:var(--good)">✓ saved</b>', 66, 85, { hidden: true });
  await K.show(f, { d: 400 });
};

// 4. Similar notes are found, real ones get links
scenes.link = async (K, st) => {
  const N = {
    dog: [70, 18, 'sem', 'Has a dog called Pixel'], walk: [84, 42, 'epi', 'Walked in Tiergarten'], berlin: [58, 80, 'sem', 'Lives in Berlin'],
    veg: [24, 80, 'sem', 'Is vegetarian'], short: [17, 56, 'pro', 'Wants short answers'], work: [42, 16, 'sem', 'Works as a designer'],
    storm: [82, 72, 'epi', 'Storm last Friday'], guitar: [18, 30, 'sem', 'Takes guitar lessons'],
  };
  const nodes = {};
  Object.entries(N).forEach(([k, [x, y, c, l]]) => { nodes[k] = K.node(x, y, c, l); });
  [['dog', 'walk'], ['walk', 'berlin'], ['veg', 'short'], ['work', 'guitar'], ['berlin', 'storm']].forEach(([a, b]) => K.line(N[a][0], N[a][1], N[b][0], N[b][1], { opacity: .7 }));
  const cx = 44, cy = 48;
  const card = K.el('card', '<div class="row"><span class="kind semantic">new</span><span class="t">Pixel is afraid of thunderstorms</span></div>', cx, cy, { hidden: true });
  await K.show(card, { d: 450 });
  await K.wait(400);
  await K.anim(card, [{ transform: 'scale(1)', opacity: 1 }, { transform: 'scale(.15)', opacity: 0 }], { d: 450 });
  card.remove();
  const nn = K.node(cx, cy, 'sem', 'Pixel is afraid of thunderstorms', { big: true, hidden: true });
  await Promise.all([K.pop(nn.n), K.show(nn.lb, { d: 300 })]);
  const label = K.el('judge', '🔍 Finding notes with a similar meaning…', 50, 92, { hidden: true });
  K.show(label, { d: 300 });
  for (let i = 0; i < 3; i++) {
    const r = K.el('ring', '', cx, cy, { style: { width: '4%', aspectRatio: '1' } });
    K.anim(r, [{ transform: 'scale(.4)', opacity: 1 }, { transform: 'scale(9)', opacity: 0 }], { d: 1300 }).then(() => r.remove()).catch(() => {});
    await K.wait(300);
  }
  await K.wait(500);
  const cands = [['dog', '0.82'], ['storm', '0.71'], ['berlin', '0.48']];
  const scores = [];
  for (const [k, s] of cands) {
    nodes[k].n.classList.add('lit');
    const sc = K.el('score', s, N[k][0], N[k][1], { center: false, hidden: true });
    scores.push(sc);
    await K.pop(sc, { d: 300 });
  }
  label.innerHTML = '<span class="spin"></span> The model checks: really related?';
  await K.wait(1300);
  const links = [['dog', 'same dog'], ['storm', 'about storms']];
  for (const [k, why] of links) {
    const l = K.line(cx, cy, N[k][0], N[k][1], { draw: true, color: 'var(--accent)', w: 2.5 });
    await K.drawLine(l, 500);
    const w = K.el('why', why, (cx + N[k][0]) / 2, (cy + N[k][1]) / 2, { center: false, hidden: true });
    w.style.translate = '-50% -50%';
    await K.pop(w, { d: 300 });
  }
  nodes.berlin.n.classList.remove('lit');
  const x = K.el('x', '✕', N.berlin[0] + 3, N.berlin[1] - 4, { center: false, hidden: true });
  await K.pop(x, { d: 300 });
  K.hide(scores[2], { d: 300 });
  label.innerHTML = '<b style="color:var(--good)">✓</b> 2 links added, 1 rejected';
  ['dog', 'storm'].forEach(k => nodes[k].n.classList.remove('lit'));
};

// 5. Evolution and superseding
scenes.evolve = async (K, st) => {
  K.el('lbl', 'Update', 5, 6, { center: false });
  const old = K.el('card', '<div class="row"><span class="kind semantic">semantic</span><span class="t">Has a dog called Pixel</span></div><div class="c" id="e-ctx">About the user’s pet.</div><div class="row" id="e-tags"><span class="chip">#pets</span></div>', 5, 13, { center: false, w: 38 });
  const nw = K.el('card', '<div class="row"><span class="kind semantic">new</span><span class="t">Pixel is afraid of thunderstorms</span></div><div class="c">The user’s dog Pixel is afraid of thunderstorms.</div>', 57, 13, { center: false, w: 38, hidden: true });
  await K.show(nw, { d: 450 });
  const l = K.line(57, 24, 43, 24, { draw: true, color: 'var(--accent)', w: 2.5 });
  await K.drawLine(l, 450);
  await K.wait(200);
  old.style.transition = 'box-shadow .5s';
  old.style.boxShadow = 'var(--glow)';
  const ctx = $('#e-ctx', old);
  await K.anim(ctx, [{ opacity: 1 }, { opacity: 0 }], { d: 250 });
  ctx.textContent = 'Pixel is the user’s dog; he gets scared during storms.';
  await K.anim(ctx, [{ opacity: 0 }, { opacity: 1 }], { d: 300 });
  const tag = document.createElement('span'); tag.className = 'chip kw'; tag.textContent = '#storms';
  $('#e-tags', old).appendChild(tag);
  await K.pop(tag, { d: 350 });
  const up = K.el('why', 'context updated', 24, 9, { center: false, hidden: true });
  up.style.translate = '-50% -50%';
  await K.pop(up, { d: 300 });
  await K.wait(500);
  old.style.boxShadow = '';

  K.el('lbl', 'Replace', 5, 52, { center: false });
  const ber = K.el('card', '<div class="row"><span class="kind semantic">semantic</span><span class="t">Lives in Berlin</span></div><div class="c">Since 2019.</div>', 5, 59, { center: false, w: 38, hidden: true });
  await K.show(ber, { d: 400 });
  await K.wait(300);
  const lis = K.el('card', '<div class="row"><span class="kind semantic">new</span><span class="t">Moved to Lisbon</span></div><div class="c">In June 2026.</div>', 57, 59, { center: false, w: 38, hidden: true });
  await K.show(lis, { d: 450 });
  const l2 = K.line(57, 69, 43, 69, { draw: true, color: 'var(--warn)', w: 2.5, dash: '4 3' });
  await K.drawLine(l2, 450);
  const rb = K.el('why', 'replaced by', 50, 76, { center: false, hidden: true });
  rb.style.translate = '-50% -50%';
  K.pop(rb, { d: 300 });
  const stamp = K.el('stamp', 'OUTDATED', 24, 82, { hidden: true });
  await K.anim(stamp, [{ opacity: 0, transform: 'rotate(-12deg) scale(2.2)' }, { opacity: 1, transform: 'rotate(-12deg) scale(1)' }], { d: 380, e: 'cubic-bezier(.5,0,.7,1.4)' });
  await K.anim(ber, [{ opacity: 1 }, { opacity: .55 }], { d: 400 });
};

// 6. Recall: cues, spreading activation, the desk, the answer
scenes.recall = async (K, st) => {
  const q = K.el('bubble you', 'Will <span data-w>Pixel</span> be okay in the <span data-w>storm</span>?', 50, 8, { hidden: true });
  const phase = K.el('judge', '', 50, 20, { hidden: true });
  const S = ['1 · Search by meaning and by words', '2 · Spread along the links', '3 · Re-read the best, keep the top few', '4 · Answer'].map(t => ({ classList: { add: () => { phase.style.opacity = 1; phase.textContent = t; } } }));
  const N = {
    fear: [52, 40, 'sem', 'Pixel fears thunderstorms'], dog: [30, 34, 'sem', 'Has a dog called Pixel'], storm: [74, 32, 'epi', 'Storm last Friday'],
    bed: [40, 56, 'epi', 'Pixel hides under the bed'], berlin: [80, 52, 'sem', 'Lives in Berlin'], vet: [17, 52, 'sem', 'Vet: Dr. Kim'],
    veg: [88, 38, 'sem', 'Is vegetarian'], guitar: [12, 33, 'sem', 'Guitar'], work: [64, 60, 'sem', 'Works as a designer'],
  };
  const E = [['fear', 'dog'], ['fear', 'storm'], ['fear', 'bed'], ['dog', 'vet'], ['dog', 'bed'], ['storm', 'berlin'], ['berlin', 'work'], ['veg', 'berlin'], ['guitar', 'dog']];
  const lines = {};
  E.forEach(([a, b]) => { lines[a + b] = K.line(N[a][0], N[a][1], N[b][0], N[b][1], { opacity: .8 }); });
  const nodes = {}, bars = {};
  Object.entries(N).forEach(([k, [x, y, c, l]]) => {
    nodes[k] = K.node(x, y, c, l);
    const b = K.el('abar', '<i></i>', x, y, { center: false, hidden: true });
    b.style.translate = '-50% -1.5em';
    bars[k] = b;
  });
  Object.values(nodes).forEach(n => n.lb.style.translate = '-50% .9em');
  await K.show(q, { d: 400 });
  S[0].classList.add('on');
  await K.wait(300);
  $$('[data-w]', q).forEach(w => w.classList.add('hl'));
  const act = async (k, v, d = 400) => { nodes[k].n.classList.add('lit'); bars[k].style.opacity = 1; bars[k].firstChild.style.width = v + '%'; await K.wait(d); };
  await Promise.all([K.pulse(50, 12, N.fear[0], N.fear[1], 650), K.pulse(46, 12, N.dog[0], N.dog[1], 650)]);
  await act('fear', 100, 200);
  await act('dog', 82, 500);
  const cue = K.el('why', 'matched by meaning + words', N.fear[0], N.fear[1] - 11, { center: false, hidden: true });
  cue.style.translate = '-50% -50%';
  await K.pop(cue, { d: 280 });
  await K.wait(500);
  S[1].classList.add('on');
  const hop = async (a, b, v) => {
    const l = lines[a + b] || lines[b + a];
    l.setAttribute('stroke', 'var(--accent)'); l.setAttribute('stroke-width', 2.5);
    await K.pulse(N[a][0], N[a][1], N[b][0], N[b][1], 600);
    await act(b, v, 120);
  };
  await Promise.all([hop('fear', 'bed', 62), hop('fear', 'storm', 48), hop('dog', 'vet', 40)]);
  await K.wait(250);
  await hop('storm', 'berlin', 20);
  await K.wait(500);
  S[2].classList.add('on');
  const tray = K.el('tray', '', 3, 72, { center: false, w: 50, style: { height: '24%' } });
  K.el('lbl', 'On the desk for this reply', 5, 68, { center: false, style: { fontSize: '.75em' } });
  const picks = ['fear', 'dog', 'bed', 'vet'];
  await Promise.all(picks.map(async (k, i) => {
    const chip = K.el('chip kw', N[k][3], N[k][0], N[k][1], { hidden: true });
    chip.style.zIndex = 3;
    await K.wait(i * 120);
    chip.style.opacity = 1;
    await K.moveTo(chip, 15.5 + (i % 2) * 25, 79 + Math.floor(i / 2) * 9, { d: 650 });
  }));
  ['storm', 'berlin', 'veg', 'guitar', 'work'].forEach(k => { nodes[k].n.style.opacity = .35; nodes[k].lb.style.opacity = .35; });
  await K.wait(300);
  S[3].classList.add('on');
  const ans = K.el('bubble ai wrap', '', 56, 70, { center: false, w: 40 });
  await K.show(ans, { d: 300 });
  await K.type(ans, 'Pixel gets scared in storms. Keep him inside; he likes to hide under the bed.', 50);
};

// 7. Not alike, but the note knows the situation: it comes up
scenes.fit = async (K, st) => {
  K.el('lbl', 'You ask', 5, 5, { center: false });
  K.el('lbl', 'Long-term memory', 52, 5, { center: false });
  const ask = K.el('card', '<span class="t">Make me a sales dashboard</span>', 5, 14, { center: false, w: 34, hidden: true });
  const note = K.el('card', '<div class="row"><span class="kind procedural">procedural</span><span class="t">Leave space between boxes</span></div>', 52, 14, { center: false, w: 43 });
  await K.show(ask, { d: 400 });
  await K.wait(400);
  const far = K.line(39, 20, 52, 20, { draw: true, color: '#d9534f', w: 2.5 });
  await K.drawLine(far, 400);
  const no = K.el('judge', 'Not alike', 45.5, 31, { hidden: true });
  await K.show(no, { d: 250 });
  await K.wait(900);
  far.style.opacity = .25;
  await K.hide(no, { d: 250 });
  // the situations the note was given when it was written
  const when = K.el('lbl', 'Comes to mind when you…', 52, 33, { center: false, hidden: true });
  await K.show(when, { d: 250 });
  const cues = [['design a poster', 40], ['make a dashboard', 49], ['lay out a web page', 58]].map(([t, y]) => K.el('chip kw', t, 52, y, { center: false, hidden: true }));
  for (const c of cues) await K.pop(c, { d: 260 });
  await K.wait(300);
  await K.drawLine(K.line(22, 25, 22, 52, { draw: true, color: '#a5a6ff', w: 2.5 }), 300);
  await K.drawLine(K.line(22, 52, 52, 52, { draw: true, color: '#a5a6ff', w: 2.5 }), 400);
  cues[1].style.boxShadow = '0 0 0 2px var(--accent)';
  note.style.borderColor = 'var(--accent)';
  await K.anim(note, [{ transform: 'scale(1)' }, { transform: 'scale(1.05)' }, { transform: 'scale(1)' }], { d: 450 });
  const dec = K.el('card', '<div class="row"><span class="kind decision">decision</span><span class="t">Sidebar, not tabs</span></div><div class="c">Tabs hid the filters. Worked out.</div>', 52, 68, { center: false, w: 43, hidden: true });
  await K.show(dec, { d: 400 });
  await K.wait(300);
  const end = K.el('judge', 'Both come up with your request', 24, 77, { hidden: true });
  await K.show(end, { d: 400 });
};

// 8. Forgetting curve with a time slider
scenes.forget = async (K, st) => {
  const X0 = 9, X1 = 94, Y0 = 10, Y1 = 58, DAYS = 90;
  const sx = d => X0 + (d / DAYS) * (X1 - X0);
  const sy = s => Y1 - (s / 2) * (Y1 - Y0);
  const g = K.svg;
  const ax = K.line(X0, Y1, X1, Y1, { color: 'var(--line-2)' });
  K.line(X0, Y0, X0, Y1, { color: 'var(--line-2)' });
  K.el('lbl', 'strength', X0 + 1, Y0 - 5, { center: false, style: { textTransform: 'none', letterSpacing: 0 } });
  K.el('lbl', 'days →', X1 - 7, Y1 + 2, { center: false, style: { textTransform: 'none', letterSpacing: 0 } });
  const recalls = [14, 32, 58];
  // as in memory.py: it halves every 30 days x (0.5 + importance); a recall restarts the clock and adds 0.15
  const strength = (d, rec, imp = .5) => {
    const past = rec.filter(r => r <= d);
    return Math.min(3, 1 + .15 * past.length) * Math.pow(.5, (d - (past.at(-1) || 0)) / (30 * (.5 + imp)));
  };
  const path = (rec, upto) => { let p = ''; for (let d = 0; d <= upto; d += .25) p += `${p ? 'L' : 'M'}${sx(d).toFixed(2)},${sy(strength(d, rec)).toFixed(2)}`; return p; };
  const mk = (color, w, dash) => { const p = document.createElementNS(NS, 'path'); p.setAttribute('fill', 'none'); p.setAttribute('stroke', color); p.setAttribute('stroke-width', w); p.setAttribute('stroke-linejoin', 'round'); if (dash) p.setAttribute('stroke-dasharray', dash); g.appendChild(p); return p; };
  const pNever = mk('var(--faint)', 2, '4 4');
  const pUsed = mk('var(--accent)', 3);
  const leg = K.el('legend', '<span><i style="background:var(--accent)"></i>recalled now and then</span><span><i style="background:var(--faint)"></i>never recalled</span>', 40, 2, { center: false });
  const marks = recalls.map(r => { const m = K.el('why', 'recalled', sx(r), sy(strength(r + .01, recalls)) - 4, { center: false, hidden: true }); m.style.translate = '-50% -50%'; return m; });
  const cursor = K.line(X0, Y0, X0, Y1, { color: 'var(--accent)', dash: '2 3', opacity: .5 });
  const items = [
    ['Pixel’s name', [5, 14, 25, 36, 48, 60, 72, 84], .5], ['Lives in Berlin', [18, 60], .5], ['Allergic to nuts', [], 1],
    ['Dinner on Friday', [], .1], ['Guitar lessons', [38], .5],
  ];
  const nodes = items.map(([label, rec, imp], i) => ({ ...K.node(12 + i * 19, 78, i === 2 ? 'pro' : i === 3 ? 'epi' : 'sem', label), rec, imp }));
  nodes.forEach(n => n.lb.style.translate = '-50% .9em');
  const sl = K.el('slider', '<label for="days">Days passed</label><input type="range" id="days" min="0" max="90" value="0"><b id="dval">0</b>', 50, 93);
  const input = $('input', sl), dval = $('#dval', sl);
  const setDay = d => {
    pUsed.setAttribute('d', path(recalls, d));
    pNever.setAttribute('d', path([], d));
    cursor.setAttribute('x1', sx(d)); cursor.setAttribute('x2', sx(d));
    dval.textContent = Math.round(d);
    input.value = d;
    marks.forEach((m, i) => { m.style.opacity = d >= recalls[i] ? 1 : 0; });
    nodes.forEach(n => {
      const s = strength(d, n.rec, n.imp);
      const o = Math.max(.12, Math.min(1, s));
      n.n.style.opacity = o; n.lb.style.opacity = Math.max(.3, o);
      n.n.style.transform = `scale(${.7 + Math.min(1.2, s) * .5})`;
    });
  };
  input.oninput = () => { token_user = true; setDay(+input.value); };
  let token_user = false;
  setDay(0);
  if (RM) { setDay(DAYS); return; }
  const t0 = performance.now(), D = 7000;
  while (true) {
    K.check();
    if (token_user) return;
    const p = Math.min(1, (performance.now() - t0) / D);
    setDay(p * DAYS);
    if (p >= 1) break;
    await new Promise(r => requestAnimationFrame(r));
  }
};

// 9. Sleep: merge, turn events into a fact, let go
scenes.sleep = async (K, st) => {
  st.classList.remove('dark');
  const dup = [['Likes coffee', 8, 12], ['Loves coffee', 11, 30], ['Drinks coffee every morning', 14, 48]].map(([t, x, y]) =>
    K.el('card', `<div class="row"><span class="kind semantic">semantic</span><span class="t">${t}</span></div>`, x, y, { center: false, w: 36 }));
  const runs = [['Ran 5 km on Sunday', 6], ['Bought running shoes', 27], ['Signed up for a 10k', 48]].map(([t, y]) =>
    K.el('card', `<div class="row"><span class="kind episodic">episodic</span><span class="t">${t}</span></div>`, 61, y, { center: false, w: 35 }));
  const faded = K.el('card', '<div class="row"><span class="kind episodic">episodic</span><span class="t">Saw a red car once</span></div>', 8, 74, { center: false, w: 34, style: { opacity: .35 } });
  await K.wait(700);
  st.classList.add('dark');
  const moon = K.el('moon', '', 50.5, 74, { hidden: true });
  const stars = Array.from({ length: 22 }, (_, i) => K.el('star', '', (i * 37) % 100, (i * 53) % 60, { center: false }));
  stars.forEach((s, i) => K.anim(s, [{ opacity: 0 }, { opacity: .8 }, { opacity: .3 }], { d: 1600, delay: i * 60 }).catch(() => {}));
  await K.show(moon, { d: 800 });
  const zz = K.el('lbl', 'z z z', 50.5, 63, { hidden: true, style: { color: '#c9c9ff' } });
  K.show(zz, { d: 500 });
  await K.wait(300);
  // merge the duplicates
  await Promise.all([K.moveTo(dup[0], 11, 30, { d: 650 }), K.moveTo(dup[2], 11, 30, { d: 650 })]);
  await Promise.all([K.hide(dup[0], { d: 250 }), K.hide(dup[2], { d: 250 })]);
  const t = $('.t', dup[1]);
  t.textContent = 'Drinks coffee every morning';
  const badge = document.createElement('span'); badge.className = 'chip kw'; badge.textContent = '×3 merged';
  $('.row', dup[1]).appendChild(badge);
  await K.pop(badge, { d: 350 });
  // deep sleep: three events show one lasting fact, linked to them
  const fact = K.el('card', '<div class="row"><span class="kind semantic">new fact</span><span class="t">Is training for a race</span></div>', 61, 74, { center: false, w: 35, hidden: true });
  await Promise.all([12, 33, 54].map((y, i) => K.drawLine(K.line(61, y, 57, y, { draw: true, color: '#a5a6ff', w: 2.5 }), 300 + i * 80)));
  await K.drawLine(K.line(57, 12, 57, 79, { draw: true, color: '#a5a6ff', w: 2.5 }), 500);
  await K.drawLine(K.line(57, 79, 61, 79, { draw: true, color: '#a5a6ff', w: 2.5 }), 200);
  await K.pop(fact, { d: 450 });
  await K.wait(400);
  // let the faded one go
  await K.anim(faded, [{ opacity: .35, transform: 'none' }, { opacity: 0, transform: 'translateY(30px) scale(.9)' }], { d: 900 });
  await K.wait(400);
  st.classList.remove('dark');
  K.hide(moon, { d: 500 }); K.hide(zz, { d: 300 });
  stars.forEach(s => s.style.opacity = 0);
  const m = K.el('judge', '☀️ Morning: a tidier memory, backed up', 28, 88, { hidden: true });
  await K.show(m, { d: 400 });
};

// 10. Looking back: the same correction twice becomes a rule; the note that misled gets weaker
scenes.reflect = async (K, st) => {
  K.el('lbl', 'What happened', 5, 5, { center: false });
  K.el('lbl', 'What Brain takes from it', 58, 5, { center: false });
  const said = [['Monday', '“You forgot to push”', 13], ['Tuesday', '“Push after each change”', 33], ['Wednesday', '“No, we left Heroku”', 53]].map(([d, t, y]) =>
    K.el('card', `<span class="c">${d}</span><span class="t">${t}</span>`, 5, y, { center: false, w: 36, hidden: true }));
  for (const c of said) { await K.show(c, { d: 350 }); await K.wait(250); }
  const bad = K.el('card', '<div class="row"><span class="kind semantic">semantic</span><span class="t">The shop runs on Heroku</span></div>', 58, 53, { center: false, w: 37 });
  await K.wait(500);
  await Promise.all([20, 40].map((y, i) => K.drawLine(K.line(41, y, 50, y, { draw: true, color: '#a5a6ff', w: 2.5 }), 300 + i * 80)));
  await K.drawLine(K.line(50, 20, 50, 40, { draw: true, color: '#a5a6ff', w: 2.5 }), 250);
  await K.drawLine(K.line(50, 30, 58, 30, { draw: true, color: '#a5a6ff', w: 2.5 }), 200);
  const lesson = K.el('card', '<div class="row"><span class="kind rule">rule</span><span class="t">Push after each change</span></div>', 58, 23, { center: false, w: 37, hidden: true });
  await K.pop(lesson, { d: 450 });
  await K.wait(500);
  await K.drawLine(K.line(41, 60, 58, 60, { draw: true, color: '#d9534f', w: 2.5 }), 350);
  const chip = document.createElement('span'); chip.className = 'chip kw'; chip.textContent = 'weaker';
  $('.row', bad).appendChild(chip);
  await K.anim(bad, [{ opacity: 1 }, { opacity: .45 }], { d: 700 });
  bad.style.opacity = .45;
  await K.wait(500);
  const next = K.el('judge', 'Thursday’s session starts with: Push after each change', 50, 86, { hidden: true });
  await K.show(next, { d: 450 });
};

// 11. Three sources, one filter: what was said becomes notes
scenes.sources = async (K, st) => {
  const src = [['This chat', 'after every reply', 13], ['Claude Code', 'when a session goes quiet', 38], ['claude.ai', 'from your export', 63]].map(([t, c, y]) =>
    K.el('card', `<span class="t">${t}</span><span class="c">${c}</span>`, 4, y, { center: false, w: 27 }));
  K.el('lbl', 'You and Claude', 4, 5, { center: false });
  K.el('lbl', 'Long-term memory', 66, 5, { center: false });
  const base = [[70, 32, 'epi'], [93, 13, 'sem'], [68, 58, 'pro'], [92, 60, 'sem']];
  base.forEach(([x, y, k]) => K.node(x, y, k));
  [[0, 1], [0, 2], [1, 3]].forEach(([a, b]) => K.line(base[a][0], base[a][1], base[b][0], base[b][1]));
  const gate = K.el('gate', '<b>Filter</b>', 48, 44, { w: 13, style: { height: '66%' } });
  const verdict = K.el('judge', '', 48, 84, { hidden: true });
  const says = [
    [0, 'I moved to Lisbon', 'sem', 'Moved to Lisbon', 80, 16, 1], [1, '▸ 412 lines of test output', null, 'Program output: skipped'],
    [1, 'We deploy with Helm', 'pro', 'Deploys with Helm', 81, 43, 0], [1, 'password: hunter2', null, 'Password: removed'],
    [2, 'Keep answers short', 'sem', 'Prefers short answers', 80, 72, 3],
  ];
  for (const [i, text, kind, label, nx, ny, link] of says) {
    const y = [19, 44, 69][i];
    src[i].style.borderColor = 'var(--accent)';
    const b = K.el(`bubble ${kind ? 'you' : 'ai'}`, text, 22, y, { hidden: true, style: { zIndex: 3 } });
    await K.show(b, { d: 300 });
    await K.wait(350);
    await K.moveTo(b, 48, 44, { d: 600 });
    if (kind) {
      await K.anim(b, [{ left: '48%', top: '44%', transform: 'scale(1)', opacity: 1 }, { left: nx + '%', top: ny + '%', transform: 'scale(.25)', opacity: .2 }], { d: 600 });
      const n = K.node(nx, ny, kind, label, { hidden: true });
      await Promise.all([K.pop(n.n), K.show(n.lb, { d: 300 }), K.drawLine(K.line(nx, ny, base[link][0], base[link][1], { draw: true, color: 'var(--accent)', w: 2 }), 400)]);
    } else {
      verdict.textContent = label;
      gate.classList.add('no');
      K.show(verdict, { d: 200 });
      await K.anim(b, [{ transform: 'scale(1)', opacity: 1 }, { transform: 'scale(.6)', opacity: 0 }], { d: 500 });
      await K.wait(700);
      gate.classList.remove('no');
      await K.hide(verdict, { d: 200 });
    }
    b.remove();
    src[i].style.borderColor = '';
  }
  verdict.innerHTML = '<b style="color:var(--good)">✓</b> Kept automatically';
  await K.show(verdict, { d: 400 });
};

// 12. A Claude Code prompt gets the notes that fit, and only those
scenes.agents = async (K, st) => {
  const term = K.el('term', '<div class="term-top"><i></i><i></i><i></i><span>Claude Code</span></div>', 4, 7, { center: false, w: 45, style: { height: '86%' } });
  const line = (cls, html = '') => { const d = document.createElement('div'); d.className = 'tl ' + cls; d.innerHTML = html; term.appendChild(d); return d; };
  K.el('lbl', 'Brain', 54, 8, { center: false });
  const p = line('you');
  await K.type(p, 'Why does the staging deploy fail?', 34);
  await K.wait(250);
  for (let i = 0; i < 2; i++) K.pulse(49, 20, 56, 22, 500 + i * 150).catch(() => {});
  await K.wait(450);
  const list = K.el('cands', [['Staging has its own settings', 91], ['Deploys wait for migrations', 64], ['Prefers short answers', 6], ['Likes jazz', 2]]
    .map(([t, v]) => `<div class="cand" data-v="${v}"><span>${t}</span><u><i></i></u></div>`).join('') + '<div class="judge"><span class="spin"></span> Does it really fit?</div>'
    + '<div class="tools"><span class="lbl2">Or Claude asks on its own</span>' + ['recall', 'remember', 'forget', 'search_repo', 'read_repo'].map(t => `<code>${t}</code>`).join('') + '</div>', 54, 15, { center: false, w: 42 });
  const q = $('.judge', list), tools = $('.tools', list);
  q.style.opacity = tools.style.opacity = 0;
  const rows = $$('.cand', list);
  rows.forEach(r => { r.style.opacity = 0; });
  for (const r of rows) await K.show(r, { d: 220 });
  await K.show(q, { d: 250 });
  for (const r of rows) { $('i', r).style.width = r.dataset.v + '%'; await K.wait(260); }
  await K.wait(450);
  rows.forEach(r => r.classList.add(+r.dataset.v > 15 ? 'yes' : 'no'));
  q.innerHTML = '<b style="color:var(--good)">✓</b> 2 fit, 2 left out';
  await K.wait(500);
  K.pulse(54, 24, 47, 34, 500).catch(() => {});
  await K.wait(450);
  const add = line('mem', '<b>From memory</b><span>Staging has its own settings</span><span>Deploys wait for migrations</span>');
  await K.show(add, { d: 400 });
  await K.wait(400);
  const ans = line('ai');
  await K.type(ans, 'Staging’s settings still name the old migration, so the deploy waits for it and times out.', 60);
  await K.wait(300);
  await K.show(tools, { d: 400 });
};

// 13. Three branches, mostly the same lines: only new ones go into the library
scenes.repos = async (K, st) => {
  const COLS = [['main', 4, 0], ['fix/refunds', 26, 1], ['feat/vouchers', 48, 2]], LEN = [82, 60, 74, 48, 68, 78, 56];
  const y = i => 25 + i * 5.6;
  const bars = COLS.map(([name, x, extra]) => {
    K.el('card', '', x, 9, { center: false, w: 19, style: { height: '56%' } });
    K.el('bname', name, x + 1.5, 13, { center: false });
    return LEN.slice(0, 5 + extra).map((w, i) => K.el('bar-line', '', x + 1.5, y(i), { center: false, w: 16 * w / 100 }));
  });
  K.el('tray', '', 74, 9, { center: false, w: 22, style: { height: '56%' } });
  K.el('bname', 'Library', 75.5, 13, { center: false });
  const count = K.el('judge', '', 50, 71, { hidden: true });
  let read = 0, kept = 0;
  const tell = () => { count.innerHTML = `${read} lines read, <b>${kept} kept</b>`; };
  tell();
  await K.show(count, { d: 300 });
  for (let c = 0; c < 3; c++) {
    for (let i = 0; i < bars[c].length; i++) {
      const b = bars[c][i];
      read++;
      if (i < kept) { b.classList.add('dup'); tell(); await K.wait(110); continue; }
      kept++;
      if (c) b.classList.add('new');
      const f = K.el('bar-line' + (c ? ' new' : ''), '', COLS[c][1] + 1.5, y(i), { center: false, w: 16 * LEN[i] / 100, style: { zIndex: 3 } });
      tell();
      await K.moveTo(f, 75.5, y(i), { d: c ? 750 : 260 });
    }
    await K.wait(300);
  }
  await K.wait(300);
  const q = K.el('bubble you', 'How do refunds work?', 20, 87, { hidden: true });
  await K.show(q, { d: 350 });
  await K.wait(300);
  await K.pulse(85, 53, 80, 80, 600);
  const hit = K.el('card', '<div class="row"><span class="kind procedural">code</span><span class="t">refunds.py</span></div><div class="row"><span class="chip">branch fix/refunds</span><span class="chip">PR #42 open</span><span class="chip warn">not on main yet</span></div>', 40, 78, { center: false, w: 56, hidden: true });
  await K.show(hit, { d: 450 });
};

// 14. Illustrative chart: tokens per reply with and without memory
scenes.measure = async (K, st) => {
  const X0 = 11, X1 = 92, Y0 = 16, Y1 = 80, T = 60, MAX = 25000;
  const sx = t => X0 + ((t - 1) / (T - 1)) * (X1 - X0);
  const sy = v => Y1 - (v / MAX) * (Y1 - Y0);
  const without = t => 350 + 400 * t;
  const withMem = t => Math.min(350 + 400 * t, 2600) + 180 * Math.sin(t * 1.3) * (t > 6 ? 1 : 0);
  K.el('legend', '<span><i style="background:var(--series-2)"></i>Without memory: whole chat every reply</span><span><i style="background:var(--series-1)"></i>With memory: last messages + recalled notes</span>', X0, 4, { center: false });
  for (let v = 0; v <= MAX; v += 5000) {
    K.line(X0, sy(v), X1, sy(v), { color: 'var(--line)', w: 1 });
    K.el('lbl', v ? (v / 1000) + 'k' : '0', X0 - 1.5, sy(v), { center: false, style: { translate: '-100% -50%', textTransform: 'none', letterSpacing: 0, fontWeight: 500, fontSize: '.75em' } });
  }
  [1, 20, 40, 60].forEach(t => K.el('lbl', t, sx(t), Y1 + 4, { style: { textTransform: 'none', letterSpacing: 0, fontWeight: 500, fontSize: '.75em' } }));
  K.el('lbl', 'tokens read per reply', X0, Y0 - 6, { center: false, style: { textTransform: 'none', letterSpacing: 0, fontSize: '.75em' } });
  K.el('lbl', 'message number in the conversation →', X1, Y1 + 9, { center: false, style: { translate: '-100% 0', textTransform: 'none', letterSpacing: 0, fontSize: '.75em' } });
  K.el('note-illus', 'Illustrative numbers, not measured', X0, Y1 + 9, { center: false });
  const mk = color => { const p = document.createElementNS(NS, 'path'); p.setAttribute('fill', 'none'); p.setAttribute('stroke', color); p.setAttribute('stroke-width', 2.5); p.setAttribute('stroke-linejoin', 'round'); p.setAttribute('stroke-linecap', 'round'); K.svg.appendChild(p); return p; };
  const pa = mk('var(--series-2)'), pb = mk('var(--series-1)');
  const path = (f, upto) => { let s = ''; for (let t = 1; t <= upto; t += .5) s += `${s ? 'L' : 'M'}${sx(t).toFixed(2)},${sy(f(t)).toFixed(2)}`; return s; };
  const la = K.el('why', '', 0, 0, { center: false, hidden: true }), lb = K.el('why', '', 0, 0, { center: false, hidden: true });
  la.style.translate = '-100% -140%'; lb.style.translate = '-100% -140%';
  la.style.color = 'var(--ink)'; lb.style.color = 'var(--ink)';
  const draw = upto => {
    pa.setAttribute('d', path(without, upto)); pb.setAttribute('d', path(withMem, upto));
    la.style.left = sx(upto) + '%'; la.style.top = sy(without(upto)) + '%'; la.textContent = Math.round(without(upto)).toLocaleString();
    lb.style.left = sx(upto) + '%'; lb.style.top = sy(withMem(upto)) + '%'; lb.textContent = Math.round(withMem(upto)).toLocaleString();
    la.style.opacity = lb.style.opacity = upto > 4 ? 1 : 0;
  };
  // hover: a crosshair with both values
  const cross = K.line(X0, Y0, X0, Y1, { color: 'var(--muted)', dash: '2 3', opacity: 0 });
  const tip = K.el('why', '', 0, Y0, { center: false, hidden: true });
  tip.style.translate = '-50% -120%'; tip.style.color = 'var(--ink)';
  st.onpointermove = e => {
    const r = st.getBoundingClientRect();
    const px = (e.clientX - r.left) / r.width * 100;
    if (px < X0 || px > X1) { cross.setAttribute('opacity', 0); tip.style.opacity = 0; return; }
    const t = Math.round(1 + (px - X0) / (X1 - X0) * (T - 1));
    cross.setAttribute('x1', sx(t)); cross.setAttribute('x2', sx(t)); cross.setAttribute('opacity', .8);
    tip.style.left = sx(t) + '%'; tip.style.opacity = 1;
    tip.textContent = `message ${t}: ${Math.round(without(t)).toLocaleString()} vs ${Math.round(withMem(t)).toLocaleString()} tokens`;
  };
  st.onpointerleave = () => { cross.setAttribute('opacity', 0); tip.style.opacity = 0; };
  if (RM) { draw(T); } else {
    const t0 = performance.now(), D = 4200;
    while (true) {
      K.check();
      const p = Math.min(1, (performance.now() - t0) / D);
      draw(1 + p * (T - 1));
      if (p >= 1) break;
      await new Promise(r => requestAnimationFrame(r));
    }
  }
  const big = K.el('judge', `<b>${Math.round(without(T) / withMem(T))}× less</b>&nbsp;to read at message ${T}`, 36, 34, { hidden: true });
  await K.pop(big, { d: 400 });
};

// ---------------- scene runner ----------------
const running = {};
async function play(name) {
  const st = $('#st-' + name);
  if (!st || !scenes[name]) return;
  if (running[name]) { running[name].alive = false; running[name].anims.forEach(a => a.cancel()); }
  const token = { alive: true, anims: new Set() };
  running[name] = token;
  st.innerHTML = '';
  st.onpointermove = st.onpointerleave = null;
  st.classList.remove('dark');
  try { await scenes[name](kit(st, token), st); }
  catch (e) { if (!(e instanceof Cancelled)) console.error(e); }
  if (running[name] === token) running[name] = null;
}
function stop(name) {
  const t = running[name];
  if (t) { t.alive = false; t.anims.forEach(a => a.cancel()); running[name] = null; }
}

const visible = {};
const io = new IntersectionObserver(entries => {
  for (const e of entries) {
    const sec = e.target, name = sec.id;
    if (e.isIntersecting && e.intersectionRatio >= 0.35) {
      sec.classList.add('seen');
      if (!visible[name]) { visible[name] = true; play(name); }
    } else if (!e.isIntersecting) {
      // left the screen: stop it; it plays again from the start when it comes back
      if (visible[name]) { visible[name] = false; stop(name); }
    }
  }
}, { threshold: [0, 0.35] });
$$('.scene').forEach(s => io.observe(s));
$$('.replay').forEach(b => b.onclick = () => play(b.dataset.scene));

// ---------------- hero: words and neurons ----------------
const h1 = $('.split');
h1.innerHTML = h1.textContent.split(' ').map((w, i) => `<span class="w" style="animation-delay:${0.25 + i * 0.07}s">${w}</span>`).join(' ');

const cv = $('#neurons'), cx = cv.getContext('2d');
let W, Hh, pts = [], mouse = { x: -999, y: -999 }, heroOn = true, fires = [];
function size() {
  const r = cv.getBoundingClientRect(), d = devicePixelRatio || 1;
  W = r.width; Hh = r.height;
  cv.width = W * d; cv.height = Hh * d; cx.setTransform(d, 0, 0, d, 0, 0);
  const n = Math.round(Math.min(110, W * Hh / 14000));
  pts = Array.from({ length: n }, () => ({ x: Math.random() * W, y: Math.random() * Hh, vx: (Math.random() - .5) * .25, vy: (Math.random() - .5) * .25, r: 1.2 + Math.random() * 1.8 }));
}
size();
addEventListener('resize', size);
cv.parentElement.addEventListener('pointermove', e => { const r = cv.getBoundingClientRect(); mouse = { x: e.clientX - r.left, y: e.clientY - r.top }; });
cv.parentElement.addEventListener('pointerleave', () => { mouse = { x: -999, y: -999 }; });
new IntersectionObserver(([e]) => { heroOn = e.isIntersecting; if (heroOn) frame(); }).observe(cv);
function colors() { const cs = getComputedStyle(document.documentElement); return { a: cs.getPropertyValue('--accent').trim(), l: cs.getPropertyValue('--line-2').trim() }; }
let C = colors();
addEventListener('themechange', () => { C = colors(); });
function frame() {
  if (!heroOn) return;
  cx.clearRect(0, 0, W, Hh);
  const D = 130;
  for (const p of pts) {
    if (!RM) { p.x += p.vx; p.y += p.vy; }
    if (p.x < 0 || p.x > W) p.vx *= -1;
    if (p.y < 0 || p.y > Hh) p.vy *= -1;
  }
  for (let i = 0; i < pts.length; i++) {
    for (let j = i + 1; j < pts.length; j++) {
      const a = pts[i], b = pts[j], d = Math.hypot(a.x - b.x, a.y - b.y);
      if (d < D) {
        const near = Math.hypot((a.x + b.x) / 2 - mouse.x, (a.y + b.y) / 2 - mouse.y) < 160;
        cx.strokeStyle = near ? C.a : C.l;
        cx.globalAlpha = (1 - d / D) * (near ? .9 : .55);
        cx.lineWidth = near ? 1.4 : 1;
        cx.beginPath(); cx.moveTo(a.x, a.y); cx.lineTo(b.x, b.y); cx.stroke();
        if (!RM && Math.random() < 0.0009) fires.push({ a, b, t: 0 });
      }
    }
  }
  cx.globalAlpha = 1;
  for (const p of pts) {
    const near = Math.hypot(p.x - mouse.x, p.y - mouse.y) < 160;
    cx.fillStyle = near ? C.a : C.l;
    cx.beginPath(); cx.arc(p.x, p.y, p.r + (near ? 1 : 0), 0, Math.PI * 2); cx.fill();
  }
  // signals firing along connections
  fires = fires.filter(f => f.t <= 1);
  for (const f of fires) {
    f.t += 0.025;
    const x = f.a.x + (f.b.x - f.a.x) * f.t, y = f.a.y + (f.b.y - f.a.y) * f.t;
    cx.fillStyle = C.a; cx.shadowColor = C.a; cx.shadowBlur = 12;
    cx.beginPath(); cx.arc(x, y, 2.6, 0, Math.PI * 2); cx.fill();
    cx.shadowBlur = 0;
  }
  requestAnimationFrame(frame);
}
frame();

// ---------------- chapters, progress, theme ----------------
const nav = $('#chapters');
const secs = $$('main > section');
nav.innerHTML = secs.filter(s => s.id !== 'intro').map(s => `<a href="#${s.id}" data-id="${s.id}">${s.dataset.title}</a>`).join('');
const navIO = new IntersectionObserver(entries => {
  entries.forEach(e => { if (e.isIntersecting) $$('a', nav).forEach(a => a.classList.toggle('on', a.dataset.id === e.target.id)); });
}, { rootMargin: '-45% 0px -50% 0px' });
secs.forEach(s => navIO.observe(s));
const top = $('.top'), prog = $('#progress');
addEventListener('scroll', () => {
  const h = document.documentElement;
  prog.style.width = (h.scrollTop / (h.scrollHeight - h.clientHeight) * 100) + '%';
  top.classList.toggle('scrolled', h.scrollTop > 10);
}, { passive: true });
const themeBtn = $('#theme');
const sun = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/></svg>';
const moonI = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M12 3a6 6 0 0 0 9 9 9 9 0 1 1-9-9Z"/></svg>';
const setIcon = () => { themeBtn.innerHTML = document.documentElement.dataset.theme === 'dark' ? sun : moonI; };
setIcon();
addEventListener('themechange', setIcon);
themeBtn.onclick = () => setTheme(document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark');
})();
