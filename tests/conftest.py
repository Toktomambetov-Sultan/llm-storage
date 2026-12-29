import pytest


@pytest.fixture(autouse=True)
def no_real_claude_code(monkeypatch, tmp_path_factory):
    """Tests never use the developer's own Claude Code login (that would spend their subscription)
    and never read their real Claude Code transcripts."""
    monkeypatch.setenv("BRAIN_CLAUDE_BIN", "__no_claude_code_in_tests__")
    monkeypatch.setenv("BRAIN_CLAUDE_PROJECTS", str(tmp_path_factory.mktemp("no-projects") / "none"))


@pytest.fixture(autouse=True)
def no_real_backup(monkeypatch, tmp_path_factory):
    """Tests never write to ~/.brain-backup."""
    monkeypatch.setenv("BRAIN_BACKUP", str(tmp_path_factory.mktemp("backup")))


@pytest.fixture(autouse=True)
def test_client_host(monkeypatch):
    """Starlette's TestClient calls itself "testserver"."""
    monkeypatch.setenv("BRAIN_ALLOWED_HOSTS", "testserver")


@pytest.fixture(autouse=True)
def no_real_troubleshooting(monkeypatch, tmp_path_factory):
    """Tests never read the real troubleshooting cases of the Agents platform."""
    monkeypatch.setenv("BRAIN_TROUBLE_ROOT", str(tmp_path_factory.mktemp("no-trouble") / "none"))
