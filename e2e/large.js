// The Memory page and the graph with more notes than fit on them. Against a throwaway server with a large
// memory (thousands of notes):   BASE=http://127.0.0.1:4806 node e2e/large.js
const { chromium } = require('playwright');
const BASE = process.env.BASE || 'http://127.0.0.1:4806';
const OUT = __dirname + '/shots/';
require('fs').mkdirSync(OUT, { recursive: true });
(async () => {
  const b = await chromium.launch({ args: ['--enable-gpu-rasterization', '--ignore-gpu-blocklist', '--use-angle=d3d11', '--enable-gpu'] });
  const p = await b.newPage({ viewport: { width: 1440, height: 900 } });
  const errs = []; p.on('pageerror', e => errs.push(e.message));
  const check = (name, ok, more = '') => { console.log(ok ? 'ok   ' : 'FAIL ', name, more); if (!ok) process.exitCode = 1; };
  const total = (await (await p.request.get(BASE + '/api/status')).json()).notes;
  const cards = () => p.locator('.ncard').count();
  let t = Date.now();
  await p.goto(BASE + '/#/memory'); await p.waitForSelector('.ncard');
  check('first page of notes', await cards() === 60, `${Date.now() - t} ms`);
  check('the count is of all notes', (await p.textContent('#m-count')).replace(/\D/g, '') === String(total));
  for (let i = 0; i < 4; i++) { await p.evaluate(() => { const s = document.querySelector('.page-scroll'); s.scrollTop = s.scrollHeight; }); await p.waitForTimeout(500); }
  const n = await cards(), ids = await p.$$eval('.ncard', x => new Set(x.map(e => e.dataset.note)).size);
  check('scrolling brings the next pages, no note twice', n >= 240 && ids === n, `${n} cards`);
  await p.screenshot({ path: OUT + 'large-memory.png' });
  let fail = true;
  await p.route('**/api/memory/notes?*offset=*', r => fail && !/offset=0$/.test(r.request().url()) ? r.fulfill({ status: 500, body: '{"detail":"broken"}' }) : r.continue());
  await p.fill('#m-q', 'lighthouse'); await p.waitForTimeout(900);
  check('search', /of/.test(await p.textContent('#m-count')), await p.textContent('#m-count'));
  await p.evaluate(() => { const s = document.querySelector('.page-scroll'); s.scrollTop = s.scrollHeight; });
  await p.waitForSelector('.more-sentinel .msg-err button');
  check('a page that fails says so and stops', await cards() === 60);
  fail = false;
  await p.click('.more-sentinel .msg-err button'); await p.waitForTimeout(600);
  check('and can be tried again', await cards() >= 120);
  t = Date.now();
  await p.goto(BASE + '/#/graph'); await p.waitForFunction(() => GraphPage.nodes?.length > 100, null, { timeout: 30000 });
  check('graph draws a part', await p.evaluate(() => GraphPage.nodes.length) === 1500, `${Date.now() - t} ms, ${await p.textContent('#gcount')}`);
  await p.waitForTimeout(1500); await p.screenshot({ path: OUT + 'large-graph.png' });
  await p.waitForTimeout(6500);
  check('and does not reload with every status check', await p.evaluate(() => GraphPage._seq) === 1);
  const title = await p.evaluate(async () => {
    const have = new Set(GraphPage.nodes.map(n => n.id));
    return (await App.api('GET', '/api/memory/notes?limit=500&offset=9000')).notes.find(n => !have.has(n.id) && n.links.length).title;
  });
  const before = await p.evaluate(() => GraphPage.nodes.length);
  await p.fill('#gsearch', title); await p.waitForTimeout(1500);
  const r = await p.evaluate(t => ({ n: GraphPage.nodes.length, hit: GraphPage.nodes.some(n => n.title === t), bad: GraphPage.nodes.filter(n => !isFinite(n.x)).length }), title);
  check('a note that is not drawn is found and brought in', r.hit && r.n > before && !r.bad, `${before} -> ${r.n}`);
  const at = await p.evaluate(t => { const n = GraphPage.nodes.find(n => n.title === t), v = GraphPage.view; return { x: n.x * v.k + v.x, y: n.y * v.k + v.y, w: GraphPage.w, h: GraphPage.h }; }, title);
  check('and stays in the middle', Math.abs(at.x - at.w / 2) < 40 && Math.abs(at.y - at.h / 2) < 40, `${Math.round(at.x)},${Math.round(at.y)}`);
  await p.screenshot({ path: OUT + 'large-graph-found.png' });
  await p.fill('#gsearch', '');
  const src = await p.$eval('#gsource option:nth-child(2)', o => o.value);
  await p.selectOption('#gsource', src); await p.waitForTimeout(3000);
  check('one source', await p.evaluate(s => GraphPage.nodes.length > 100 && GraphPage.nodes.every(n => n.source === s), src), await p.textContent('#gcount'));
  await p.selectOption('#gsource', ''); await p.waitForTimeout(3000);
  check('and back to all', await p.evaluate(() => new Set(GraphPage.nodes.map(n => n.source)).size) > 1);
  check('no page errors', !errs.length, errs.join(' | '));
  await b.close();
})();
