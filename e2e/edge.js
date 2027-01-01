// UI/UX edge cases. Run against a throwaway server (it creates chats and notes):
//   BRAIN_DATA=/tmp/brain-e2e BRAIN_PORT=4802 BRAIN_DEMO_DELAY=0.06 BRAIN_CLAUDE_BIN=none uv run python -m brain.server
//   (BRAIN_CLAUDE_BIN=none keeps it in demo mode, so the tests never use your Claude subscription)
//   cd e2e && npm install && npx playwright install chromium && node edge.js [test-name-prefix...]
const { chromium } = require('playwright');
const BASE = process.env.BASE || 'http://127.0.0.1:4802';
const OUT = __dirname + '/shots/';
require('fs').mkdirSync(OUT, { recursive: true });
const only = process.argv.slice(2);
const results = [];

(async () => {
  const b = await chromium.launch();
  const ctx = await b.newContext({ viewport: { width: 1440, height: 900 } });
  const p = await ctx.newPage();
  const errs = [];
  p.on('pageerror', e => errs.push('pageerror: ' + e.message));
  p.on('console', m => { if (m.type() === 'error' && !/Failed to load resource|ERR_FAILED|net::/.test(m.text())) errs.push('console: ' + m.text()); });
  p.on('dialog', d => { errs.push('unexpected dialog: ' + d.message()); d.dismiss(); });
  if (process.env.TRACE) { const t0 = Date.now(); p.on('request', r => { if (r.url().includes('/api/chats')) console.log('REQ', Date.now() - t0, r.method(), r.url().slice(-40)); }); p.on('requestfinished', r => { if (r.url().includes('/stream') || r.url().includes('/send')) console.log('FIN', Date.now() - t0, r.url().slice(-40)); }); p.on('requestfailed', r => console.log('FAILED', Date.now() - t0, r.url().slice(-40), r.failure()?.errorText)); }
  const shot = n => p.screenshot({ path: OUT + n + '.png' });
  const idle = (t = 20000) => p.waitForFunction(() => !ChatPage.live && !ChatPage._sending, null, { timeout: t });
  const say = async t => { await p.fill('#input', t); await p.keyboard.press('Enter'); await idle(); await p.waitForTimeout(200); };
  const api = (m, path, body) => p.evaluate(([m, path, body]) => App.api(m, path, body), [m, path, body]);
  const T = async (name, fn) => {
    if (only.length && !only.some(o => name.startsWith(o))) return;
    const e0 = errs.length;
    try { await fn(); results.push([errs.length > e0 ? 'ERR ' : 'ok  ', name, errs.slice(e0).join(' | ')]); }
    catch (e) { results.push(['FAIL', name, e.message.split('\n')[0]]); await shot('fail-' + name.replace(/\W+/g, '_')).catch(() => {}); await p.goto(BASE + '/#/chat').catch(() => {}); await p.waitForTimeout(500); }
  };
  const assert = (c, m) => { if (!c) throw new Error(m); };

  await p.goto(BASE + '/');
  await p.waitForTimeout(800);

  await T('empty: graph and metrics with no data', async () => {
    await p.goto(BASE + '/#/graph'); await p.waitForTimeout(800);
    assert(await p.locator('text=/no notes yet|no memories/i').count(), 'graph empty state missing');
    await shot('graph-empty');
    await p.goto(BASE + '/#/metrics'); await p.waitForTimeout(600);
    await shot('metrics-empty');
    await p.goto(BASE + '/#/memory'); await p.waitForTimeout(600);
    await shot('memory-empty');
    await p.goto(BASE + '/#/chat'); await p.waitForTimeout(500);
  });

  await T('composer: empty and whitespace cannot be sent', async () => {
    assert(await p.locator('#send').isDisabled(), 'send enabled on empty');
    const n0 = await p.locator('.msg').count();
    await p.fill('#input', '   \n  ');
    assert(await p.locator('#send').isDisabled(), 'send enabled on whitespace');
    await p.keyboard.press('Enter');
    await p.waitForTimeout(300);
    assert((await p.locator('.msg').count()) === n0, 'whitespace was sent');
    await p.fill('#input', '');
  });

  await T('composer: over-long message', async () => {
    await p.fill('#input', 'x'.repeat(32001));
    await p.waitForTimeout(100);
    assert(await p.locator('#send').isDisabled(), 'send enabled when too long');
    const c = await p.textContent('#count');
    assert(/32,001/.test(c), 'counter: ' + c);
    await shot('too-long');
    await p.fill('#input', '');
  });

  await T('xss: html in user text and replies is inert', async () => {
    await say('<img src=x onerror="window.__x=1"> my name is <b>Bob</b> [click](javascript:window.__x=2) <script>window.__x=3</script>');
    assert(!(await p.evaluate(() => window.__x)), 'script ran');
    assert(!(await p.locator('.msg img').count()), 'img element rendered');
    assert(!(await p.locator('a[href^="javascript"]').count()), 'javascript link rendered');
    await shot('xss');
  });

  await T('markdown: code, tables and long words render safely', async () => {
    const html = await p.evaluate(() => md('# T\n\n```js\nconst a = "<b>";\n```\n\n| a | b |\n|---|---|\n| 1 | <i>2</i> |\n\n' + 'w'.repeat(300)));
    assert(html.includes('&lt;b&gt;') && !html.includes('<i>2'), 'markdown not escaped');
    await say('Here is a very long word: ' + 'supercalifragilistic'.repeat(20));
    const ov = await p.evaluate(() => { const l = document.querySelector('#chat-log'); return l.scrollWidth > l.clientWidth + 2; });
    assert(!ov, 'horizontal overflow in chat log');
  });

  await T('stop: button stops mid-stream', async () => {
    await p.fill('#input', 'Tell me everything you know about me, in detail please, with as many facts as possible.');
    await p.keyboard.press('Enter');
    await p.waitForFunction(() => ChatPage.live && ChatPage.live.text.length > 5, null, { timeout: 10000 });
    await p.click('#send');
    await idle();
    assert(await p.locator('.msg.asst.last .msg-note:has-text("Stopped")').count(), 'no Stopped note');
    assert(!(await p.locator('#send').evaluate(b => b.classList.contains('stop'))), 'send still a stop button');
    await shot('stopped');
  });

  await T('stop: Esc stops; Esc in an open viewer only closes it', async () => {
    await p.fill('#input', 'I like hiking in the Alps every summer with my friends from university. I also enjoy skiing in winter and swimming in lakes. My brother Tom runs marathons.');
    await p.keyboard.press('Enter');
    await p.waitForFunction(() => ChatPage.live && ChatPage.live.text.length > 3, null, { timeout: 10000 });
    await p.click('#settings'); await p.waitForTimeout(150);
    await p.keyboard.press('Escape'); await p.waitForTimeout(150);
    assert(!(await p.evaluate(() => ChatPage.live?.stopped)), 'Esc closing the viewer also stopped the reply');
    assert(!(await p.locator('#viewer.open').count()), 'viewer still open');
    assert(await p.evaluate(() => ChatPage.busy()), 'reply finished before the test could press Esc');
    await p.keyboard.press('Escape');
    await idle();
    assert(await p.locator('.msg.asst.last .msg-note:has-text("Stopped")').count(), 'Esc did not stop');
  });

  await T('busy: a second send while answering is refused', async () => {
    await p.fill('#input', 'My favourite colour is green and my favourite food is ramen.');
    await p.keyboard.press('Enter');
    await p.waitForFunction(() => ChatPage.live && ChatPage.live.assistantId, null, { timeout: 10000 });
    const cid = await p.evaluate(() => ChatPage.chatId);
    const st = await p.evaluate(async cid => (await fetch(`/api/chats/${cid}/send`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{"text":"again"}' })).status, cid);
    assert(st === 409, 'expected 409, got ' + st);
    await p.fill('#input', 'typed while busy');
    await p.keyboard.press('Enter');
    assert((await p.inputValue('#input')) === 'typed while busy', 'Enter while busy cleared the box');
    await idle();
    await p.fill('#input', '');
  });

  await T('switch: leave a chat mid-stream and come back', async () => {
    const cid = await p.evaluate(() => ChatPage.chatId);
    await p.fill('#input', 'My sister Maria lives in Madrid and works as a nurse at a big hospital.');
    await p.keyboard.press('Enter');
    await p.waitForFunction(() => ChatPage.live && ChatPage.live.text.length > 3, null, { timeout: 10000 });
    await p.click('#newchat'); await p.waitForTimeout(700);
    assert((await p.evaluate(() => ChatPage.chatId)) !== cid, 'did not switch');
    assert(await p.locator(`.chat-item[data-id="${cid}"] .dot`).count(), 'no running dot in sidebar');
    await shot('switched-away');
    await p.click(`.chat-item[data-id="${cid}"]`);
    await p.waitForTimeout(400);
    await idle();
    const txt = await p.locator('.msg.asst.last .msg-body').innerText();
    assert(txt.length > 20, 'reply missing after coming back: ' + txt);
    await shot('switched-back');
  });

  await T('reload: reload mid-stream re-attaches', async () => {
    await p.fill('#input', 'My grandfather built boats in Norway and taught me how to sail when I was ten.');
    await p.keyboard.press('Enter');
    await p.waitForFunction(() => ChatPage.live && ChatPage.live.text.length > 3, null, { timeout: 10000 });
    const before = await p.evaluate(() => [ChatPage.busy(), ChatPage.live.text.length, location.hash]);
    await p.reload();
    await p.waitForFunction(() => typeof ChatPage !== 'undefined' && ChatPage.live, null, { timeout: 3000 }).catch(async () => { throw new Error('not re-attached after reload ' + JSON.stringify(before) + JSON.stringify(await p.evaluate(() => [location.hash, ChatPage.chatId, ChatPage.chat && ChatPage.chat.running]))); });
    await p.waitForFunction(() => typeof ChatPage !== 'undefined' && ChatPage.live, null, { timeout: 3000 }).catch(() => { throw new Error('not re-attached after reload'); });
    await idle();
    const txt = await p.locator('.msg.asst.last .msg-body').innerText();
    assert(txt.length > 20, 'reply incomplete after reload');
    assert(!(await p.locator('.msg.asst .msg-body.cursor').count()), 'cursor still blinking');
  });

  await T('edit and regenerate', async () => {
    const n0 = await p.locator('.msg').count();
    await p.locator('.msg.user').last().hover();
    await p.locator('.msg.user').last().locator('[data-act=edit]').click();
    await p.fill('.user-edit textarea', 'Actually my grandfather built boats in Denmark.');
    await p.keyboard.press('Enter');
    await idle();
    assert((await p.locator('.msg').count()) === n0, 'message count changed after edit');
    assert(/Denmark/.test(await p.locator('.msg.user').last().innerText()), 'edit not applied');
    await p.locator('.msg.asst.last [data-act=regen]').click();
    await idle();
    assert((await p.locator('.msg').count()) === n0, 'message count changed after regenerate');
    // editing to empty is refused
    await p.locator('.msg.user').last().locator('[data-act=edit]').click();
    await p.fill('.user-edit textarea', '   ');
    await p.keyboard.press('Enter');
    await p.waitForTimeout(200);
    assert(await p.locator('.user-edit').count(), 'empty edit was sent');
    await p.keyboard.press('Escape');
    assert(!(await p.locator('.user-edit').count()), 'Esc did not cancel edit');
  });

  await T('rename: empty title refused, long title fits', async () => {
    const t0 = await p.textContent('#ctitle');
    await p.click('#ctitle');
    await p.fill('.chat-title-input', '   ');
    await p.keyboard.press('Enter');
    await p.waitForTimeout(300);
    assert((await p.textContent('#ctitle')) === t0, 'empty title saved');
    await p.click('#ctitle');
    await p.fill('.chat-title-input', 'A very long chat title that keeps going and going so that it must be truncated somewhere sensible');
    await p.keyboard.press('Enter');
    await p.waitForTimeout(400);
    const ov = await p.evaluate(() => { const h = document.querySelector('#chat-head'); return h.scrollWidth > h.clientWidth + 2; });
    assert(!ov, 'header overflows with long title');
    await shot('long-title');
  });

  await T('memory toggle off: no recall, no write', async () => {
    await p.click('#newchat'); await p.waitForTimeout(400);
    await say('Memory test start.');
    await p.click('#memtoggle'); await p.waitForTimeout(300);
    assert(/off/i.test(await p.textContent('#memtoggle')), 'toggle did not switch');
    await say('My secret hobby is collecting stamps from Iceland.');
    assert(await p.locator('.msg.asst.last .chip:has-text("memory off")').count(), 'no memory off chip');
    const found = await api('GET', '/api/memory/notes?q=stamps');
    assert(!(found.notes || found).length, 'memory-off chat wrote a note');
    await shot('memory-off');
  });

  await T('not found: bad chat id and bad note id', async () => {
    await p.goto(BASE + '/#/chat/c-doesnotexist'); await p.waitForTimeout(800);
    assert(!/doesnotexist/.test(await p.evaluate(() => location.hash)), 'stayed on missing chat');
    await p.goto(BASE + '/#/memory/n-20990101-zzzzzz'); await p.waitForTimeout(800);
    await shot('bad-note');
    await p.goto(BASE + '/#/memory/..%2F..%2Fsecrets'); await p.waitForTimeout(800);
    await shot('bad-note-traversal');
    await p.keyboard.press('Escape');
    await p.goto(BASE + '/#/nonsense'); await p.waitForTimeout(500);
    assert(await p.locator('#input').count(), 'unknown route did not fall back to chat');
  });

  await T('delete the open chat', async () => {
    await p.goto(BASE + '/#/chat'); await p.waitForTimeout(500);
    const cid = await p.evaluate(() => ChatPage.chatId);
    await p.click('#chat-more'); await p.click('.menu button:has-text("Delete")');
    await p.click('#dok'); await p.waitForTimeout(600);
    assert((await p.evaluate(() => ChatPage.chatId)) !== cid, 'still on deleted chat');
    assert(!(await p.locator(`.chat-item[data-id="${cid}"]`).count()), 'deleted chat in sidebar');
  });

  await T('drafts survive switching chats', async () => {
    await p.click('#newchat'); await p.waitForTimeout(400);
    const cid = await p.evaluate(() => ChatPage.chatId);
    await p.fill('#input', 'half-written thought');
    await p.waitForTimeout(500);
    await p.click('.chat-item:not(.active)'); await p.waitForTimeout(400);
    await p.evaluate(cid => App.go('#/chat/' + cid), cid || ''); await p.waitForTimeout(500);
    assert((await p.inputValue('#input')) === 'half-written thought', 'draft lost');
    await p.fill('#input', ''); await p.waitForTimeout(500);
  });

  await T('drafts survive fast switching between chats', async () => {
    const ids = [(await api('POST', '/api/chats', {})).id, (await api('POST', '/api/chats', {})).id, (await api('POST', '/api/chats', {})).id];
    const open = async (id, wait) => { await p.evaluate(id => App.go('#/chat/' + id), id); await p.waitForTimeout(wait); };
    await p.route('**/api/chats/c-*', async r => { await new Promise(s => setTimeout(s, 150)); await r.continue(); });   // a slow server makes the gap wide
    await open(ids[0], 500); await p.fill('#input', 'for the first chat'); await p.waitForTimeout(500);
    for (const gap of [200, 350, 450, 560]) {             // the other chat's save is still waiting when the first one opens again
      await open(ids[1], gap); await open(ids[0], 700);
      assert((await p.inputValue('#input')) === 'for the first chat', `draft lost after ${gap} ms`);
    }
    await open(ids[1], 30); await open(ids[2], 700);       // left before it had loaded
    assert((await p.inputValue('#input')) === '', 'draft leaked into the third chat');
    await open(ids[1], 700);
    assert((await p.inputValue('#input')) === '', 'draft leaked into the second chat');
    await p.unroute('**/api/chats/c-*');
    await open(ids[0], 500); await p.fill('#input', ''); await p.waitForTimeout(500);
    for (const id of ids) await api('DELETE', '/api/chats/' + id);
  });

  await T('offline: banner, failed send keeps text, recovery', async () => {
    await p.goto(BASE + '/#/chat'); await p.waitForTimeout(500);
    await p.route('**/api/**', r => r.abort());
    await p.fill('#input', 'sent while offline');
    await p.keyboard.press('Enter');
    await p.waitForTimeout(600);
    assert(await p.locator('#offline').count(), 'no offline banner');
    assert((await p.inputValue('#input')) === 'sent while offline', 'text lost when offline');
    await shot('offline');
    await p.unroute('**/api/**');
    await p.click('#retry-now'); await p.waitForTimeout(800);
    assert(!(await p.locator('#offline').count()), 'banner did not clear');
    await p.fill('#input', '');
  });

  await T('server error: 500 on send shows a message', async () => {
    await p.route('**/send', r => r.fulfill({ status: 500, contentType: 'application/json', body: '{"detail":"Boom"}' }));
    await p.fill('#input', 'this will fail');
    await p.keyboard.press('Enter');
    await p.waitForTimeout(600);
    assert(await p.locator('.toast:has-text("Boom")').count(), 'no error toast');
    assert((await p.inputValue('#input')) === 'this will fail', 'text lost on 500');
    await p.unroute('**/send');
    await p.fill('#input', '');
  });

  await T('settings: bad key rejected, sliders save', async () => {
    await p.click('#settings'); await p.waitForTimeout(300);
    await p.fill('#s-key', 'not-a-key');
    await p.click('#s-key-save'); await p.waitForTimeout(400);
    assert(await p.locator('.toast.bad').count(), 'bad key accepted');
    await p.locator('#s-short').fill('10'); await p.waitForTimeout(700);
    const s = await api('GET', '/api/settings');
    assert(s.settings.short_term_messages === 10, 'slider not saved');
    await shot('settings');
    await p.locator('#s-short').fill('6'); await p.waitForTimeout(600);
    await p.keyboard.press('Escape');
  });

  await T('viewer: note links stack and Back works', async () => {
    await p.goto(BASE + '/#/memory'); await p.waitForTimeout(700);
    await p.locator('.ncard').first().click(); await p.waitForTimeout(400);
    const t1 = await p.textContent('#vtitle');
    const link = p.locator('#vdoc .nv-link').first();
    if (await link.count()) {
      await link.click(); await p.waitForTimeout(300);
      assert(await p.locator('#vback:not([hidden])').count(), 'no back button');
      await p.click('#vback'); await p.waitForTimeout(300);
      assert((await p.textContent('#vtitle')) === t1, 'back went to wrong note');
    }
    await p.keyboard.press('Escape');
    assert(!(await p.locator('#viewer.open').count()), 'viewer not closed');
  });

  await T('many chats: sidebar scrolls and search filters', async () => {
    for (let i = 0; i < 30; i++) await api('POST', '/api/chats', { title: 'Bulk chat ' + i });
    await p.goto(BASE + '/#/chat'); await p.reload(); await p.waitForTimeout(900);
    await p.keyboard.press('Control+k');
    await p.keyboard.type('Bulk chat 2');
    await p.waitForTimeout(200);
    const n = await p.locator('.chat-item').count();
    assert(n >= 1 && n < 40, 'filter count ' + n);
    await p.keyboard.press('Escape');
    await shot('many-chats');
  });

  await T('keyboard: Ctrl+Alt+N reuses the empty chat', async () => {
    await p.keyboard.press('Control+Alt+n'); await p.waitForTimeout(500);
    const a = await p.evaluate(() => ChatPage.chatId);
    await p.keyboard.press('Control+Alt+n'); await p.waitForTimeout(500);
    assert((await p.evaluate(() => ChatPage.chatId)) === a, 'created a second empty chat');
  });

  await T('benchmark: run, stop button, results and answers', async () => {
    await p.goto(BASE + '/#/metrics'); await p.waitForTimeout(700);
    await p.click('#bench-run');
    await p.waitForSelector('#bench-stop', { timeout: 3000 });
    await p.waitForSelector('.bench-scores', { timeout: 120000 });
    assert(await p.locator('#bench-run').count(), 'run button did not come back');
    await p.click('#bench summary');
    const n = await p.locator('.bench-q').count();
    assert(n === 13, 'answers shown: ' + n);
    assert(!(await p.evaluate(() => document.documentElement.scrollWidth > innerWidth + 1)), 'metrics page overflows');
    const notes = await api('GET', '/api/memory/notes');
    await shot('benchmark');
    assert(typeof notes.total === 'number', 'notes api');
  });

  // ---- layouts ----
  const pages = ['#/chat', '#/memory', '#/graph', '#/metrics'];
  for (const [w, h] of [[900, 800], [390, 844]]) {
    for (const theme of ['light', 'dark']) {
      await T(`layout ${w} ${theme}`, async () => {
        await p.setViewportSize({ width: w, height: h });
        await p.evaluate(t => setTheme(t), theme);
        const chats = await api('GET', '/api/chats');
        const withMsgs = chats.find(c => c.n > 2);
        for (const pg of pages) {
          await p.goto(BASE + '/' + (pg === '#/chat' && withMsgs ? '#/chat/' + withMsgs.id : pg)); await p.waitForTimeout(pg === '#/graph' ? 1800 : 700);
          const ov = await p.evaluate(() => document.documentElement.scrollWidth > innerWidth + 1);
          assert(!ov, `${pg} overflows horizontally`);
          await shot(`L-${w}-${theme}-${pg.slice(2)}`);
        }
        if (w <= 860) {
          await p.click('#menu-btn'); await p.waitForTimeout(400);
          await shot(`L-${w}-${theme}-drawer`);
          await p.click('#scrim', { position: { x: w - 20, y: 400 } }); await p.waitForTimeout(400);
          assert(!(await p.locator('#side.open').count()), 'drawer did not close');
        }
      });
    }
  }
  await p.evaluate(() => setTheme('system'));

  console.log(results.map(r => r.join('  ')).join('\n'));
  console.log(errs.length ? '\nERRORS:\n' + errs.join('\n') : '\nno page errors');
  await b.close();
})();
