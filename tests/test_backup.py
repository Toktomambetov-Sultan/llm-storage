"""The notes' own git history: made after sleep, brings a note back, and really forgets what the user deletes."""
import subprocess

import pytest

from brain import notes as N
from tests.test_api import client  # noqa: F401


@pytest.fixture
def app(client):  # noqa: F811
    from brain.server import S
    client.S = S
    return client


def note(app, text):
    n = N.Note(id=N.new_id(), content=text, title=text[:20])
    app.S.memory.save(n)
    return n.id


def everything(repo):
    """All text in every object of the repository, reachable or not."""
    ids = subprocess.run(["git", "--git-dir", str(repo), "cat-file", "--batch-all-objects", "--batch-check=%(objectname)"],
                         capture_output=True, text=True).stdout.split()
    return "".join(subprocess.run(["git", "--git-dir", str(repo), "cat-file", "-p", i], capture_output=True).stdout.decode("utf-8", "replace") for i in ids)


def test_sleep_commits_and_a_note_can_be_brought_back(app):
    i = note(app, "The kiosk runs Debian. Ключ в сейфе.")
    r = app.post("/api/memory/consolidate", json={}).json()
    assert r["backup"]["changed"] == 1
    app.patch(f"/api/memory/notes/{i}", json={"content": "The kiosk runs Alpine."})
    app.post("/api/memory/backup")
    st = app.get("/api/memory/backup").json()
    assert len(st["commits"]) == 2 and "sleep" in st["commits"][1]["what"]
    back = app.post("/api/memory/backup/restore", json={"id": i, "commit": st["commits"][1]["id"]}).json()
    assert back["note"]["content"] == "The kiosk runs Debian. Ключ в сейфе."
    assert app.S.store.get_note(i).content.startswith("The kiosk runs Debian")
    assert app.post("/api/memory/backup").json()["changed"] == 1 and app.post("/api/memory/backup").json()["changed"] == 0


def test_a_deleted_note_leaves_the_history_and_the_rest_stays(app):
    a, b = note(app, "Forget the zanzibar plan"), note(app, "Keep the lighthouse plan")
    app.post("/api/memory/backup")
    app.patch(f"/api/memory/notes/{b}", json={"content": "Keep the lighthouse plan, version two"})
    app.post("/api/memory/backup")
    assert app.delete(f"/api/memory/notes/{a}").json() == {"ok": True}
    text = everything(app.S.backup.repo)
    assert "zanzibar" not in text and "lighthouse" in text and "version two" in text
    assert len(app.get("/api/memory/backup").json()["commits"]) == 2
    assert app.post("/api/memory/backup").json()["changed"] == 0, "the rewritten history matches the folder"
    assert app.post("/api/memory/backup/restore", json={"id": a}).status_code == 400


def test_deleting_the_only_note_and_erasing_all_leave_nothing(app):
    a = note(app, "Only zanzibar")
    app.post("/api/memory/backup")
    app.delete(f"/api/memory/notes/{a}")
    assert "zanzibar" not in everything(app.S.backup.repo)
    assert app.get("/api/memory/backup").json()["commits"] == []
    note(app, "Another zanzibar")
    assert app.post("/api/memory/backup").json()["changed"] == 1
    app.post("/api/memory/reset")
    assert not app.S.backup.repo.exists()


def test_it_can_be_off_and_never_fails_a_sleep(app, monkeypatch):
    note(app, "x y z")
    monkeypatch.setenv("BRAIN_BACKUP", "off")
    assert app.post("/api/memory/consolidate", json={}).json()["backup"] == {"off": True}
    monkeypatch.setenv("BRAIN_BACKUP", str(app.S.memory.notes_dir / "none"))
    monkeypatch.setattr(app.S.backup, "git", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no git")))
    assert app.post("/api/memory/consolidate", json={}).json()["backup"] == {"error": "no git"}


@pytest.mark.parametrize("body", [{"id": "../../x"}, {"id": "n-20260101-abcdef", "commit": "--all"}])
def test_restore_takes_only_ids_and_commits(app, body):
    assert app.post("/api/memory/backup/restore", json=body).status_code == 400
