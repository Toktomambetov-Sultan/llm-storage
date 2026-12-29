"""A local cross-encoder that re-scores recalled notes against the query.

Recall finds candidates by meaning (vectors), words (full-text search) and links. That casts a
wide net: a note can rank high for sharing one common word with the prompt. A cross-encoder
reads the query and the note together and scores how well the note answers it, which removes
most of that noise. It runs locally through fastembed (MODELS below; $BRAIN_RERANK_MODEL picks one).

Loads in the background like the embedder; until it is ready (or if it cannot load) recall
works as before, without re-ranking.
"""
from __future__ import annotations

import logging
import math
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as OutOfTime

log = logging.getLogger("brain.rerank")

# pool: how many candidates it reads (the multilingual model takes about 60 ms per note, the English one 8 ms);
# hook_t: the relevance a note needs before the hook adds it (python -m brain.retrieval_eval run)
ENGLISH_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"
MULTILINGUAL_MODEL = "BAAI/bge-reranker-v2-m3-int8"
MODELS = {
    ENGLISH_MODEL: {"pool": 18, "hook_t": 0.15},
    MULTILINGUAL_MODEL: {"pool": 8, "hook_t": 0.15},
}
MODEL = os.environ.get("BRAIN_RERANK_MODEL", MULTILINGUAL_MODEL)
THREADS = max(1, min(8, os.cpu_count() or 1))      # see embed.THREADS
# the multilingual model is large enough to gain from more: 8 notes took 1.29 s on 8 threads, 0.68 s on 16 (24 cores)
THREADS_LARGE = max(1, min(16, (os.cpu_count() or 1) * 2 // 3))


def sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-max(-30.0, min(30.0, x))))


class Reranker:
    def __init__(self, load: bool = True, model: str = MODEL):
        self.model_id = model
        info = MODELS.get(model, MODELS[ENGLISH_MODEL])
        self.pool, self.hook_threshold = info["pool"], info["hook_t"]
        self._worker = ThreadPoolExecutor(1, "rerank")
        self._m = None
        self._lock = threading.Lock()
        self.status = "loading" if load else "off"
        if load:
            threading.Thread(target=self._load, daemon=True).start()

    def _load(self):
        try:
            from fastembed.rerank.cross_encoder import TextCrossEncoder

            m = TextCrossEncoder(self.model_id, threads=THREADS_LARGE if self.model_id == MULTILINGUAL_MODEL else THREADS)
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

    def scores(self, query: str, texts: list[str], budget: float | None = None) -> list[float] | None:
        """Relevance of each text to the query, 0..1, or None when the model isn't loaded or needs longer
        than `budget` seconds (a busy computer): the hook must answer in time, with the vector scores if need be."""
        with self._lock:
            m = self._m
        if m is None or not texts:
            return None
        job = self._worker.submit(lambda: [sigmoid(float(s)) for s in m.rerank(query[:1000], [t[:1500] for t in texts])])
        try:
            return job.result(budget)
        except OutOfTime:
            job.cancel()                  # if it has not started; a started one ends on its own
            return None
