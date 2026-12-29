"""A local cross-encoder that re-scores recalled notes against the query.

Recall finds candidates by meaning (vectors), words (full-text search) and links. That casts a
wide net: a note can rank high for sharing one common word with the prompt. A cross-encoder
reads the query and the note together and scores how well the note answers it, which removes
most of that noise. It runs locally through fastembed (~80 MB, a few ms per note).

Loads in the background like the embedder; until it is ready (or if it cannot load) recall
works as before, without re-ranking.
"""
from __future__ import annotations

import logging
import math
import os
import threading

log = logging.getLogger("brain.rerank")

MODEL = os.environ.get("BRAIN_RERANK_MODEL", "Xenova/ms-marco-MiniLM-L-6-v2")
THREADS = max(1, min(8, os.cpu_count() or 1))      # see embed.THREADS


def sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-max(-30.0, min(30.0, x))))


class Reranker:
    def __init__(self, load: bool = True, model: str = MODEL):
        self.model_id = model
        self._m = None
        self._lock = threading.Lock()
        self.status = "loading" if load else "off"
        if load:
            threading.Thread(target=self._load, daemon=True).start()

    def _load(self):
        try:
            from fastembed.rerank.cross_encoder import TextCrossEncoder

            m = TextCrossEncoder(self.model_id, threads=THREADS)
            list(m.rerank("warm up", ["warm up"]))
            with self._lock:
                self._m = m
                self.status = "ready"
        except Exception as e:  # noqa: BLE001
            self.status = "off"
            log.warning("re-ranker could not load, recall goes on without it: %s", str(e)[:300])

    @property
    def ready(self) -> bool:
        return self._m is not None

    def scores(self, query: str, texts: list[str]) -> list[float] | None:
        """Relevance of each text to the query, 0..1, or None when the model isn't loaded."""
        with self._lock:
            m = self._m
        if m is None or not texts:
            return None
        return [sigmoid(float(s)) for s in m.rerank(query[:1000], [t[:1500] for t in texts])]
