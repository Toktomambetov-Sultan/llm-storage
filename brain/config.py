"""Settings, paths and the API key.

Settings live in data/settings.json; the API key, when typed into the app, in
data/secrets.json (never sent back to the browser). ANTHROPIC_API_KEY in the environment
wins over a saved key.
"""
from __future__ import annotations

import json
import os
import threading
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# Run from a clone (or an editable install): data/ and web/ sit next to brain/. Installed as a package:
# the web app ships inside it and the data goes to ~/.brain.
IN_CLONE = (ROOT / "pyproject.toml").exists() and (ROOT / "web").is_dir()
WEB_DIR = ROOT / "web" if IN_CLONE else Path(__file__).resolve().parent / "web"
DATA_DIR = Path(os.environ.get("BRAIN_DATA", ROOT / "data" if IN_CLONE else Path.home() / ".brain")).resolve()
NOTES_DIR = DATA_DIR / "memory" / "notes"
DB_PATH = DATA_DIR / "brain.db"
SETTINGS_PATH = DATA_DIR / "settings.json"
SECRETS_PATH = DATA_DIR / "secrets.json"

ANSWER_MODELS = [
    {"id": "claude-opus-5-6", "name": "Opus 5.6", "desc": "Most capable for everyday work"},
    {"id": "claude-sonnet-5-6", "name": "Sonnet 5.6", "desc": "Fast and capable, half the price"},
    {"id": "claude-haiku-5-5", "name": "Haiku 5.5", "desc": "Fastest and cheapest"},
]
MEMORY_MODELS = [
    {"id": "claude-haiku-5-5", "name": "Haiku 5.5", "desc": "Cheap memory operations"},
    {"id": "claude-sonnet-5-6", "name": "Sonnet 5.6", "desc": "Better notes, higher cost"},
]
# $ per million tokens (input, output), first-party API rates
PRICES = {
    "claude-opus-5-6": (4.0, 20.0),
    "claude-sonnet-5-6": (2.0, 10.0),
    "claude-haiku-5-5": (0.10, 0.50),
    # models a server-side fallback may answer with ($ per million tokens, input / output)
    "claude-opus-5-5": (4.0, 20.0),
    "claude-opus-5": (5.0, 25.0),
    "claude-opus-4-8": (5.0, 25.0),
    "claude-sonnet-5-5": (2.0, 10.0),
    "claude-sonnet-5": (2.0, 10.0),
}
# what reading a cached prompt costs, as a part of the input price; writing one costs 1.25 of it (5 minutes)
CACHE_READ = {m: 0.05 for m in ("claude-opus-5-6", "claude-opus-5-5", "claude-sonnet-5-6", "claude-sonnet-5-5")}
CACHE_READ_OTHER, CACHE_WRITE = 0.1, 1.25
EFFORTS = ["low", "medium", "high", "xhigh", "max"]
BACKENDS = ["auto", "subscription", "api", "demo"]


@dataclass
class Settings:
    answer_model: str = "claude-opus-5-6"
    memory_model: str = "claude-haiku-5-5"
    effort: str = "medium"
    short_term_messages: int = 6      # last N messages kept verbatim in context (working memory)
    recall_k: int = 6                 # memories brought into context per turn
    link_k: int = 5                   # neighbours offered to the linker for a new note
    hops: int = 2                     # how far recall spreads along links
    evolution: bool = True            # a new note may update the notes it links to
    half_life_days: float = 30.0      # forgetting curve: strength halves without use
    force_demo: bool = False          # use the offline engine even with a key
    backend: str = "auto"             # auto | subscription (Claude Code login) | api (API key) | demo
    agent_recall: bool = True         # Claude Code sessions (the hook) get relevant notes with each prompt
    agent_learn: bool = True          # ...and their conversations are learned once they go quiet
    agent_idle_min: float = 10.0      # minutes a session must be quiet before it is learned
    auto_sleep: bool = True           # sleep on its own once a day while the app is idle
    auto_deep_sleep: bool = True      # ...and then also fold episodes into facts and catch contradictions
    auto_reflect: bool = True         # ...and look back at how memory did, and learn from it (reflect.py)
    daily_calls: int = 30             # model calls a day for second thoughts, practice and checking notes; 0: off

    @classmethod
    def from_dict(cls, d: dict) -> "Settings":
        names = {f.name for f in fields(cls)}
        s = cls(**{k: v for k, v in d.items() if k in names})
        return s.validated()

    def validated(self) -> "Settings":
        ids = {m["id"] for m in ANSWER_MODELS}
        if self.answer_model not in ids:
            self.answer_model = "claude-opus-5-6"
        if self.memory_model not in {m["id"] for m in MEMORY_MODELS}:
            self.memory_model = "claude-haiku-5-5"
        if self.effort not in EFFORTS:
            self.effort = "medium"
        self.short_term_messages = _clamp(self.short_term_messages, 0, 40)
        self.recall_k = _clamp(self.recall_k, 0, 20)
        self.link_k = _clamp(self.link_k, 0, 15)
        self.hops = _clamp(self.hops, 0, 3)
        try:
            self.half_life_days = float(min(max(float(self.half_life_days), 1.0), 3650.0))
        except (TypeError, ValueError):
            self.half_life_days = 30.0
        self.evolution = bool(self.evolution)
        self.force_demo = bool(self.force_demo)
        if self.backend not in BACKENDS:
            self.backend = "auto"
        self.agent_recall = bool(self.agent_recall)
        self.agent_learn = bool(self.agent_learn)
        self.auto_sleep = bool(self.auto_sleep)
        self.auto_deep_sleep = bool(self.auto_deep_sleep)
        self.auto_reflect = bool(self.auto_reflect)
        self.daily_calls = _clamp(self.daily_calls, 0, 500)
        try:
            self.agent_idle_min = float(min(max(float(self.agent_idle_min), 0.0), 1440.0))
        except (TypeError, ValueError):
            self.agent_idle_min = 10.0
        return self


def _clamp(v, lo, hi) -> int:
    try:
        return int(min(max(int(v), lo), hi))
    except (TypeError, ValueError):
        return lo


_lock = threading.Lock()


def ensure_dirs() -> None:
    NOTES_DIR.mkdir(parents=True, exist_ok=True)


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def load_settings() -> Settings:
    with _lock:
        try:
            return Settings.from_dict(json.loads(SETTINGS_PATH.read_text(encoding="utf-8")))
        except (FileNotFoundError, json.JSONDecodeError, TypeError):
            return Settings()


def save_settings(s: Settings) -> Settings:
    s = s.validated()
    with _lock:
        _atomic_write(SETTINGS_PATH, json.dumps(asdict(s), indent=2))
    return s


def saved_api_key() -> str:
    try:
        return json.loads(SECRETS_PATH.read_text(encoding="utf-8")).get("anthropic_api_key", "")
    except (FileNotFoundError, json.JSONDecodeError, AttributeError):
        return ""


def save_api_key(key: str) -> None:
    with _lock:
        if key:
            _atomic_write(SECRETS_PATH, json.dumps({"anthropic_api_key": key}))
        elif SECRETS_PATH.exists():
            SECRETS_PATH.unlink()


def api_key() -> str:
    return os.environ.get("ANTHROPIC_API_KEY", "") or saved_api_key()


def key_source() -> str:
    if os.environ.get("ANTHROPIC_API_KEY"):
        return "env"
    return "saved" if saved_api_key() else ""
