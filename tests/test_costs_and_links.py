"""What a reply costs with prompt caching, and the exact links between files, pull requests, issues and commits."""
import sqlite3

import pytest

from brain.repos import links_of, render, render_related
from tests.test_repos import world  # noqa: F401


@pytest.mark.parametrize("model,read", [("claude-opus-5-6", 0.05), ("claude-sonnet-5-5", 0.05), ("claude-haiku-5-5", 0.1), ("claude-opus-5", 0.1)])
def test_cached_tokens_have_their_own_price(model, read):
    from brain import config
    from brain.agent import price
    from brain.llm import Usage
    pin, pout = config.PRICES[model]
    assert price(model, Usage(cache_read_tokens=1_000_000)) == pytest.approx(pin * read)
    assert price(model, Usage(cache_write_tokens=1_000_000)) == pytest.approx(pin * 1.25)
    assert price(model, Usage(1_000_000, 1_000_000)) == pytest.approx(pin + pout)


def test_an_older_database_gets_the_new_column(tmp_path):
    from brain.store import Store
    p = tmp_path / "brain.db"
    Store(p).db.close()
    db = sqlite3.connect(p)
    db.execute("ALTER TABLE turns DROP COLUMN cache_write_tokens")
    db.execute("INSERT INTO turns(id, created, cost) VALUES('t-old', 1, 0.5)")
    db.commit()
    db.close()
    s = Store(p)
    s.add_turn({"cache_write_tokens": 70, "cost": 1.0, "chat_id": "c"})
    new, old = s.turns()
    assert (new["cache_write_tokens"], new["cost"], old["cache_write_tokens"], old["cost"]) == (70, 1.0, None, 0.5)
    s.db.close()


def test_links_are_read_from_the_text():
    pr = ("Pull request #7: Sort\nState: open. By a, opened 2026-01-01.\nBranch: x -> main (+1 -2)\nCloses: #3 Order; see #9; #4 Other\n\n"
          "Follows #5 and https://x/pull/6#7, colour &#123; Files changed:\nfake.py (+1 -1)\n\nFiles changed:\nsrc/a (b).py (+1 -2)\nlogo.png (+- --)")
    assert links_of("pr", "7", pr) == {("closes", "3"), ("closes", "4"), ("mentions", "9"), ("mentions", "5"), ("touches", "src/a (b).py"), ("touches", "logo.png")}
    assert links_of("commit", "abc", "Commit abc by a\nFixes #12, see #13") == {("closes", "12"), ("mentions", "13")}
    assert links_of("issue", "3", "Issue #3: x\n\nLike #8") == {("mentions", "8")}
    assert links_of("code", "a.py", "fixes #1") == set()


def test_files_requests_and_issues_know_each_other(world):  # noqa: F811
    ix, gh, src = world
    ix.sync("acme/shop")
    rel = ix.read("billing.py")["related"]
    assert [x["ref"] for x in rel["changed by pull requests"]["items"]] == ["7"]
    assert rel["changed by commits"]["total"] == 2 and rel["changed by branches"]["items"][0]["ref"] == "feat"
    assert ix.read("billing.py@feat")["related"] == rel
    assert ix.read("issue 3")["related"]["closed by pull requests"]["items"][0]["ref"] == "7"
    assert ix.read("PR 7")["related"]["closes issues"]["items"][0]["title"] == "Invoices come out in random order"
    hit = ix.search("export invoices spreadsheet", kind="code")[0]
    assert "Changed by pull requests (1): #7 Sort the invoices by date (merged, 2026-11-02)" in render([hit])
    assert render_related({}) == render_related(None) == ""

    n = ix.q("SELECT count(*) n FROM links")[0]["n"]
    gh.prs[0].update(updatedAt="2026-11-09T00:00:00Z", files={**gh.prs[0]["files"], "nodes": [{"path": "keys.py", "additions": 1, "deletions": 0}]})
    ix.sync("acme/shop")
    assert "changed by pull requests" not in ix.read("billing.py")["related"], "a changed pull request replaces its links"
    assert ix.read("keys.py")["related"]["changed by pull requests"]["total"] == 1
    assert ix.q("SELECT count(*) n FROM links")[0]["n"] == n

    ix.db.execute("DELETE FROM links")                      # an index made before links existed
    ix.db.execute("PRAGMA user_version=0")
    ix._relink()
    assert ix.q("SELECT count(*) n FROM links")[0]["n"] == n
    ix.remove("acme/shop")
    assert ix.q("SELECT count(*) n FROM links")[0]["n"] == 0
