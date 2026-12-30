// usage: node how.js [width] [height] [theme] [ids...]
const { chromium } = require('playwright');
const BASE = process.env.BASE || 'http://127.0.0.1:4802';
const OUT = __dirname + '/shots/';
require('fs').mkdirSync(OUT, { recursive: true });
(async () => {
  const [w = '1440', h = '900', theme = 'light', ...ids] = process.argv.slice(2);
  const b = await chromium.launch();
  const p = await b.newPage({ viewport: { width: +w, height: +h }, colorScheme: theme });
  const errs = [];
  p.on('pageerror', e => errs.push('pageerror: ' + e.message));
  p.on('console', m => { if (m.type() === 'error') errs.push('console: ' + m.text()); });
  await p.goto(BASE + '/how');
  await p.waitForTimeout(2200);
  await p.screenshot({ path: `${OUT}how-${w}-${theme}-00-intro.png` });
  const list = ids.length ? ids : ['desk', 'two', 'write', 'link', 'evolve', 'recall', 'fit', 'forget', 'sleep', 'reflect', 'sources', 'agents', 'repos', 'measure', 'try'];
  const waits = { desk: 16000, two: 16000, write: 9000, link: 9000, evolve: 8000, recall: 12000, fit: 9000, forget: 8500, sleep: 9000, reflect: 7500, sources: 14000, agents: 12500, repos: 12000, measure: 6500, try: 800 };
  for (const id of list) {
    await p.evaluate(id => document.getElementById(id).scrollIntoView({ behavior: 'instant', block: 'center' }), id);
    await p.waitForTimeout(waits[id] || 8000);
    await p.screenshot({ path: `${OUT}how-${w}-${theme}-${id}.png` });
  }
  console.log(errs.length ? errs.join('\n') : 'no errors');
  await b.close();
})();
