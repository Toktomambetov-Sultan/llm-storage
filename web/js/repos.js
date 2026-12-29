// Repositories card on the Import page: add a GitHub repository, watch it being read, search it.
const REPO_KIND = { code: ['file', 'files'], pr: ['pull request', 'pull requests'], issue: ['issue', 'issues'], commit: ['commit', 'commits'], release: ['release', 'releases'], branch: ['branch', 'branches'], 'branch-code': ['file version only on branches', 'file versions only on branches'], wiki: ['wiki page', 'wiki pages'] };

// one search hit, also used by the chat's memory inspector
function repoHitHTML(h, i = 0) {
  const name = h.kind === 'code' ? `${h.ref}:${h.lines[0]}` : h.kind === 'branch-code' ? `${h.title.split('@')[0]}:${h.lines[0]}` : h.kind === 'pr' || h.kind === 'issue' ? `#${h.ref} ${h.title}` : h.title;
  const label = { code: 'code', pr: 'PR', issue: 'issue', commit: 'commit', release: 'release', wiki: 'wiki', branch: 'branch', 'branch-code': 'unmerged' }[h.kind];
  return `<a class="rcard rhit" href="${esc(h.url)}" target="_blank" rel="noopener" style="animation-delay:${i * 40}ms">
    <span class="rc-top"><span class="kind">${label}</span><b>${esc(name)}</b></span>
    <span class="rc-txt${h.kind.endsWith('code') ? ' mono' : ''}">${esc(h.text)}</span>
    <span class="rc-meta">${[h.repo.split('/')[1], h.state, h.date ? App.when(h.date) : ''].filter(Boolean).map(esc).join(' · ')}</span>
    ${Object.entries(h.related || {}).map(([name, r]) => `<span class="rc-meta">${esc(name[0].toUpperCase() + name.slice(1))}: ${r.items.slice(0, 3).map(x => esc(x.kind === 'pr' || x.kind === 'issue' ? `#${x.ref} ${x.title}` : x.kind === 'branch' ? x.ref : x.title)).join('; ')}${r.total > 3 ? `; and ${App.num(r.total - Math.min(3, r.items.length))} more` : ''}</span>`).join('')}</a>`;
}

const RepoCard = {
  mount(box) { this.box = box; this.refresh(); },
  unmount() { clearTimeout(this._t); this.box = null; },

  async refresh(quiet = false) {
    let d;
    try { d = await App.api('GET', '/api/repos', undefined, { quiet }); }
    catch (e) { if (this.box) this.box.innerHTML = `<div class="card"><div class="msg-err">${icon('alert')}<span class="grow">${esc(e.message)}</span></div></div>`; return; }
    if (!this.box) return;
    const was = this.d?.running;
    this.d = d;
    if (this.box.querySelector('.rp-list')) this.renderList(); else this.render();
    if (was && !d.running) App.flash(d.job?.status === 'error' ? `Reading failed: ${d.job.error}` : 'Repository is up to date', { bad: d.job?.status === 'error' });
    clearTimeout(this._t);
    if (d.running) this._t = setTimeout(() => this.refresh(true), 1200);
  },

  render() {
    this.box.innerHTML = `<div class="card">
      <div class="bench-head"><div class="grow"><h3>${icon('folder')} GitHub repositories</h3>
        <p>Code on every branch, pull requests with their reviews, issues, commits and releases, searchable in chat and from Claude Code. Read with your <span class="mono">gh</span> login and indexed on this computer, without a model. What changed is read again every 6 hours. Files that hold keys are left out, and values that look like keys or passwords are removed.</p></div></div>
      <form class="rp-form" id="rp-add"><input type="text" id="rp-url" placeholder="https://github.com/owner/name" aria-label="Repository link" autocomplete="off" spellcheck="false"><button class="primary" id="rp-go">${icon('plus')} Add</button></form>
      <div class="rp-list"></div>
      <form class="rp-form" id="rp-search" hidden><input type="search" id="rp-q" placeholder="Search the repositories" aria-label="Search the repositories"><select id="rp-kind" aria-label="What to search"><option value="">Everything</option>${Object.entries(REPO_KIND).map(([k, v]) => `<option value="${k}">${k === 'code' ? 'Code' : k === 'branch-code' ? 'Code only on branches' : v[1][0].toUpperCase() + v[1].slice(1)}</option>`).join('')}</select><button id="rp-find">${icon('search')} Search</button></form>
      <div id="rp-hits"></div></div>`;
    $('#rp-add').onsubmit = async ev => {
      ev.preventDefault();
      const url = $('#rp-url').value.trim();
      if (!url) return;
      try { await App.busy($('#rp-go'), () => App.api('POST', '/api/repos', { repo: url })); $('#rp-url').value = ''; this.refresh(); }
      catch (e) { App.flash(e.message, { bad: true }); }
    };
    $('#rp-search').onsubmit = async ev => {
      ev.preventDefault();
      const query = $('#rp-q').value.trim();
      if (!query) return;
      try {
        const r = await App.busy($('#rp-find'), () => App.api('POST', '/api/repos/search', { query, kind: $('#rp-kind').value }));
        const out = $('#rp-hits');
        if (out) out.innerHTML = r.hits.length ? `<div class="rc-list">${r.hits.map(repoHitHTML).join('')}</div>` : '<div class="insp-empty">Nothing found.</div>';
      } catch (e) { App.flash(e.message, { bad: true }); }
    };
    this.renderList();
  },

  renderList() {
    const list = $('.rp-list', this.box), { repos, running, job } = this.d;
    $('#rp-search').hidden = !repos.some(r => r.pieces);
    const names = new Set(repos.map(r => r.name));
    const rows = [...repos, ...(running && !names.has(job.repo) ? [{ name: job.repo, counts: {} }] : [])];
    list.innerHTML = rows.map(r => {
      const busy = running && job.repo === r.name;
      const what = Object.entries(REPO_KIND).filter(([k]) => r.counts[k]).map(([k, v]) => `${App.num(r.counts[k])} ${v[r.counts[k] === 1 ? 0 : 1]}`).join(' · ');
      const pct = busy && job.total ? Math.round(job.done / job.total * 100) : 0;
      return `<div class="rp-row"><div class="rp-top"><span class="grow"><a href="https://github.com/${esc(r.name)}" target="_blank" rel="noopener"><b>${esc(r.name)}</b></a><br><span class="meta">${what || (busy ? 'Reading for the first time' : 'Nothing read yet')}${r.synced ? ` · read ${App.when(r.synced)}` : ''}</span></span>
        <span class="row"><button data-sync="${esc(r.name)}"${running ? ' disabled' : ''}>${icon('refresh')} Update</button><button class="icon-btn" data-rm="${esc(r.name)}" title="Remove" aria-label="Remove ${esc(r.name)}"${running ? ' disabled' : ''}>${icon('trash')}</button></span></div>
        ${busy ? `<div class="bench-prog"><div class="bar"><i style="width:${pct}%"></i></div><span>${esc(job.step)}${job.total ? ` · ${App.num(job.done)} of ${App.num(job.total)}` : ''}</span></div>` : ''}
        ${r.error && !busy ? `<div class="msg-err">${icon('alert')}<span class="grow">${esc(r.error)}</span></div>` : ''}</div>`;
    }).join('');
    $$('[data-sync]', list).forEach(b => b.onclick = async () => {
      try { await App.busy(b, () => App.api('POST', '/api/repos', { repo: b.dataset.sync })); this.refresh(); } catch (e) { App.flash(e.message, { bad: true }); }
    });
    $$('[data-rm]', list).forEach(b => b.onclick = async () => {
      if (!await App.ask({ title: `Remove ${b.dataset.rm}?`, text: 'Its index and the local copy of its code are deleted from this computer. Nothing changes on GitHub, and your notes stay.', okText: 'Remove', danger: true })) return;
      try { await App.api('DELETE', `/api/repos/${b.dataset.rm}`); $('#rp-hits').innerHTML = ''; this.refresh(); } catch (e) { App.flash(e.message, { bad: true }); }
    });
  },
};
