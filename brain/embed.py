"""Text embeddings for similarity search.

Uses all-MiniLM-L6-v2 (the model A-MEM uses) through fastembed, run locally. Until it has
loaded, or if it cannot load (no internet on first run), a hashed bag-of-words embedder
stands in, so the app always works; vectors record which embedder made them and are
re-made when it changes.
"""
from __future__ import annotations

import hashlib
import logging
import re
import threading

import numpy as np

log = logging.getLogger("brain.embed")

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

    def __init__(self, load_model: bool = True):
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

            m = TextEmbedding("sentence-transformers/all-MiniLM-L6-v2")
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
        return "all-MiniLM-L6-v2" if self._model is not None else self._fallback.name

    @property
    def dim(self) -> int:
        return 384 if self._model is not None else self._fallback.dim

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
        """Which embedder made a vector, told by its size (the model's 384, the stand-in's 256)."""
        return "all-MiniLM-L6-v2" if vec.shape[-1] == 384 else self._fallback.name

    def embed_one(self, text: str) -> np.ndarray:
        return self.embed([text])[0]
