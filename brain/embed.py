"""Text embeddings for similarity search.

Runs a small local model through fastembed (MODELS below; $BRAIN_EMBED_MODEL picks one). Until it has
loaded, or if it cannot load (no internet on first run), a hashed bag-of-words embedder
stands in, so the app always works; vectors record which embedder made them and are
re-made when it changes.
"""
from __future__ import annotations

import hashlib
import logging
import os
import re
import threading

import numpy as np

log = logging.getLogger("brain.embed")

# label -> fastembed id, vector size, the similarity above which two notes are worth linking, and
# above which they say the same thing (each model has its own scale: bge scores everything higher).
# hook_t: the similarity a note needs before the hook adds it on this score alone.
# habit_t, choice_t: how alike a prompt and a situation must be for a preference, or an earlier decision, to come
# up on that alone. Measured on 70 real and made-up prompts: 57 of 64 such preferences and 29 of 33 decisions were of use.
MODELS = {
    "all-MiniLM-L6-v2": {"id": "sentence-transformers/all-MiniLM-L6-v2", "dim": 384, "link_t": 0.45, "dup_t": 0.95, "hook_t": 0.40},
    "bge-small-en-v1.5": {"id": "BAAI/bge-small-en-v1.5", "dim": 384, "link_t": 0.72, "dup_t": 0.97},
    "paraphrase-multilingual-MiniLM-L12-v2": {"id": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", "dim": 384, "link_t": 0.55, "dup_t": 0.95, "hook_t": 0.54, "habit_t": 0.55, "choice_t": 0.50},
    "snowflake-arctic-embed-s": {"id": "snowflake/snowflake-arctic-embed-s", "dim": 384, "link_t": 0.6, "dup_t": 0.96},
}
# ONNX runtime starts a thread per core for each model by default, and idle threads keep spinning for a
# while: the embedder, run just before the re-ranker in every recall, then slowed it from 0.2 s to 1 s.
# A few threads each are as fast for one query, and leave the cores to each other.
THREADS = max(1, min(4, os.cpu_count() or 1))
ENGLISH_MODEL = "all-MiniLM-L6-v2"
DEFAULT_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"     # a prompt in Russian finds a note in English


def model_label() -> str:
    m = os.environ.get("BRAIN_EMBED_MODEL", DEFAULT_MODEL)
    return m if m in MODELS else DEFAULT_MODEL

WORD_RE = re.compile(r"[a-zA-Z0-9\u00C0-\u024F\u0400-\u04FF']+")
STOP = set("""a an the and or but if then else of to in on at by for with from as is are was were be been being
i me my mine we our you your he she it its they them their this that these those there here what which who whom
whose when where why how do does did done have has had having not no yes so too very can could will would shall
should may might must just also about into over under than up down out off again once all any both each few more
most other some such only own same s t don now am pm ok okay hi hello hey please thanks thank""".split())


POSSESSIVE = re.compile(r"(?:'s|s')$")


def tokens(text: str) -> list[str]:
    """Lower-case words; possessives are folded ("dog's" -> "dog", "users'" -> "user")."""
    out = []
    for w in WORD_RE.findall((text or "").replace("\u2019", "'")):
        w = POSSESSIVE.sub(lambda m: "" if m.group(0) == "'s" else "s", w.lower()).strip("'")
        if w:
            out.append(w)
    return out


def content_words(text: str) -> list[str]:
    return [w for w in tokens(text) if w not in STOP and len(w) > 1]


class HashEmbedder:
    name = "hash-256"
    dim = 256

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            words = content_words(t)
            feats = words + [a + "_" + b for a, b in zip(words, words[1:])]
            for f in feats:
                h = int(hashlib.md5(f.encode()).hexdigest(), 16)
                out[i, h % self.dim] += 1.0 if (h >> 8) & 1 else -1.0
            # light stemming signal: shared 5-letter prefixes count too
            for w in words:
                if len(w) > 5:
                    h = int(hashlib.md5(("p:" + w[:5]).encode()).hexdigest(), 16)
                    out[i, h % self.dim] += 0.5
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return out / norms


class Embedder:
    """The real model once loaded, the hash embedder until then."""

    def __init__(self, load_model: bool = True, model: str | None = None):
        self.label = model if model in MODELS else model_label()
        self.info = MODELS[self.label]
        self._fallback = HashEmbedder()
        self._model = None
        self.status = "loading" if load_model else "off"
        self.error = ""
        self._lock = threading.Lock()
        self._listeners = []
        if load_model:
            threading.Thread(target=self._load, daemon=True).start()

    def on_ready(self, fn):
        """Run fn once the model is ready, or right away (in the background) if it already is."""
        with self._lock:
            ready = self._model is not None
            if not ready:
                self._listeners.append(fn)
        if ready:
            threading.Thread(target=fn, daemon=True).start()

    def _load(self):
        try:
            from fastembed import TextEmbedding

            m = TextEmbedding(self.info["id"], threads=THREADS)
            list(m.embed(["warm up"]))
            with self._lock:
                self._model = m
                self.status = "ready"
                listeners, self._listeners = self._listeners, []
            for fn in listeners:
                try:
                    fn()
                except Exception as e:  # noqa: BLE001
                    log.warning("after the embedding model loaded, a task failed: %s", e)
        except Exception as e:  # noqa: BLE001
            self.status = "fallback"
            self.error = str(e)[:300]
            log.warning("embedding model could not load, using the hash embedder: %s", self.error)

    @property
    def name(self) -> str:
        return self.label if self._model is not None else self._fallback.name

    @property
    def dim(self) -> int:
        return self.info["dim"] if self._model is not None else self._fallback.dim

    @property
    def link_threshold(self) -> float:
        return self.info["link_t"] if self._model is not None else 0.3

    @property
    def hook_threshold(self) -> float | None:
        """None: no measured limit for this model (the stand-in embedder has another scale)."""
        return self.info.get("hook_t", self.info["link_t"]) if self._model is not None else None

    @property
    def situation_thresholds(self) -> tuple[float, float] | None:
        """(habit_t, choice_t). None: not measured for this model, so nothing comes up that way."""
        return (self.info["habit_t"], self.info["choice_t"]) if self._model is not None and "habit_t" in self.info else None

    @property
    def dup_threshold(self) -> float:
        return self.info["dup_t"] if self._model is not None else 0.9

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        with self._lock:
            m = self._model
        if m is None:
            return self._fallback.embed(texts)
        vecs = np.array(list(m.embed([t or " " for t in texts])), dtype=np.float32)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return vecs / norms

    def name_for(self, vec: np.ndarray) -> str:
        """Which embedder made a vector, told by its size (the model's, or the stand-in's 256)."""
        return self.label if vec.shape[-1] == self.info["dim"] else self._fallback.name

    def embed_one(self, text: str) -> np.ndarray:
        return self.embed([text])[0]

    def embed_query(self, text: str) -> np.ndarray:
        """A search query. Some models (bge) embed queries with an instruction prefix."""
        with self._lock:
            m = self._model
        if m is None or not hasattr(m, "query_embed"):
            return self.embed_one(text)
        v = np.array(list(m.query_embed(text or " "))[0], dtype=np.float32)
        return v / (np.linalg.norm(v) or 1.0)
