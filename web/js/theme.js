// The colour theme, set before the page draws: localStorage 'theme' is 'system' (default),
// 'light' or 'dark'. setTheme(t) is used by the settings dialog.
(function () {
  const mq = matchMedia('(prefers-color-scheme: dark)');
  const pick = () => { const t = localStorage.getItem('theme') || 'system'; return t === 'system' ? (mq.matches ? 'dark' : 'light') : t; };
  const apply = () => { document.documentElement.dataset.theme = pick(); window.dispatchEvent(new Event('themechange')); };
  apply();
  mq.addEventListener('change', apply);
  addEventListener('storage', e => { if (e.key === 'theme') apply(); });
  window.setTheme = t => { localStorage.setItem('theme', t); apply(); };
})();
