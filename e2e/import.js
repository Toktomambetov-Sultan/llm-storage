// Import page, against a demo server with no Claude Code folder:
//   BRAIN_DATA=<tmp> BRAIN_PORT=4805 BRAIN_CLAUDE_BIN=none BRAIN_CLAUDE_PROJECTS=<missing dir> uv run python -m brain.server
//   BASE=http://127.0.0.1:4805 node e2e/import.js <good.zip> <bad.zip>
const { chromium } = require('playwright');
const BASE = process.env.BASE || 'http://127.0.0.1:4805';
const [good, bad] = process.argv.slice(2);
(async () => {
  const b = await chromium.launch();
  const p = await b.newPage({ viewport: { width: 1100, height: 900 } });
  const errs = []; p.on('pageerror', e => errs.push(e.message));
  const check = (name, ok) => { console.log(ok ? 'ok   ' : 'FAIL ', name); if (!ok) process.exitCode = 1; };
  await p.goto(BASE + '/#/import');
  await p.waitForSelector('.im-bar');
  check('no Claude Code folder is explained', (await p.textContent('#im')).includes('No Claude Code sessions were found'));
  check('nothing selected: Import is disabled', await p.isDisabled('#im-start'));
  check('nav marks Import active', await p.getAttribute('#nav a[data-page="import"]', 'class') === 'active');
  await p.setInputFiles('#im-file', bad);
  await p.waitForSelector('#flash:has-text("export")');
  check('bad file is rejected with a message', (await p.textContent('#flash')).includes("isn't a claude.ai export"));
  await p.setInputFiles('#im-file', good);
  await p.waitForSelector('.im-up');
  check('export is listed with its conversation count', (await p.textContent('.im-up')).includes('1 conversation'));
  check('its chat is listed and selected', await p.isChecked('input[data-key="web:w1"]'));
  await p.uncheck('input[data-key="web:w1"]');
  check('unticking disables Import', await p.isDisabled('#im-start'));
  await p.check('input[data-group="claude.ai:claude.ai"]');
  check('group checkbox selects its chats', await p.isChecked('input[data-key="web:w1"]'));
  const before = (await (await fetch(BASE + '/api/status')).json()).notes;
  await p.click('#im-start');                         // demo mode: no confirmation
  await p.waitForSelector('.im-job .chip.good', { timeout: 20000 });
  const job = await p.textContent('.im-job');
  check('import finishes and shows new memories', job.includes('Finished') && /New memories\s*[1-9]/.test(job));
  await p.click('.im-log a[data-note]');
  await p.waitForSelector('#viewer.open #vdoc .nv-content');       // the drawer opens with a placeholder first
  check('note viewer shows where it came from', (await p.textContent('#vdoc')).includes('claude.ai · “Trip to Porto”'));
  await p.keyboard.press('Escape');
  check('imported chat shows Imported', (await p.textContent('.im-g')).includes('Imported'));
  await p.click('#im-forget');
  await p.click('#dok');
  await p.waitForSelector('#flash:has-text("Forgot")');
  await p.waitForFunction(() => !document.querySelector('#im-forget'));
  check('forget removes exactly the imported memories', (await (await fetch(BASE + '/api/status')).json()).notes === before);
  await p.setViewportSize({ width: 380, height: 800 });
  const overflow = await p.evaluate(() => document.querySelector('.page-in').scrollWidth > document.querySelector('.page-scroll').clientWidth + 1);
  check('no sideways overflow at 380px', !overflow);
  console.log(errs.length ? 'PAGE ERRORS ' + errs.join(' | ') : '\nno page errors');
  await b.close();
})();
