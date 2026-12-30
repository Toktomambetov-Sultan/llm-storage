"""Vectors in memory, for search by meaning.

Up to EXACT_MAX vectors every search compares the query with all of them, exactly. Above that each vector
is kept in two smaller forms, 0.4 GB for a million instead of 1.5 GB: one bit per dimension, to pick
candidates, and one byte per dimension, to put those in order. On 91,000 real pieces the best 25 found that
way were 99.5% the same as the exact ones. A vector is added, replaced or removed in place: a write never
means reading them all again.
"""
from __future__ import annotations

import threading

import numpy as np

EXACT_MAX = 200_000
CANDIDATES = 1600             # at least this many are checked again with the byte form, or 1 in CAND_PART
CAND_PART = 250
BLOCK = 50_000


class VectorIndex:
    """key -> unit vector, with an optional number per vector (`group`) that a search can be limited to."""

    def __init__(self, dim: int, room: int = 1024, exact_max: int | None = None):
        self.dim = dim
        self.exact_max = EXACT_MAX if exact_max is None else exact_max
        self.lock = threading.RLock()
        self.keys: list = []
        self.pos: dict = {}
        self.compact = room > self.exact_max
        self._alloc(max(room, 16))

    def __len__(self) -> int:
        return len(self.keys)

    def __contains__(self, key) -> bool:
        return key in self.pos

    def _alloc(self, room: int) -> None:
        self.group = np.zeros(room, dtype=np.int64)
        if self.compact:
            self.bytes = np.zeros((room, self.dim), dtype=np.int8)
            self.bits = np.zeros((room, (self.dim + 63) // 64), dtype=np.uint64)
            self.scale = np.zeros(room, dtype=np.float32)
        else:
            self.mat = np.zeros((room, self.dim), dtype=np.float32)

    def _arrays(self) -> list[str]:
        return ["group", "bytes", "bits", "scale"] if self.compact else ["group", "mat"]

    def _grow(self) -> None:
        for a in self._arrays():
            old = getattr(self, a)
            new = np.zeros((len(old) + max(1024, len(old) // 4), *old.shape[1:]), dtype=old.dtype)
            new[: len(old)] = old
            setattr(self, a, new)

    def _to_compact(self) -> None:
        old, group, n = self.mat, self.group, len(self.keys)
        self.compact = True
        self._alloc(n + n // 4 + 1024)
        self.group[:n] = group[:n]
        for s in range(0, n, BLOCK):
            e = min(n, s + BLOCK)
            self._write(slice(s, e), old[s:e])
        del self.mat

    def _bits(self, vecs: np.ndarray) -> np.ndarray:
        b = np.packbits(vecs > 0, axis=1)
        pad = self.bits.shape[1] * 8 - b.shape[1]
        return np.ascontiguousarray(np.pad(b, ((0, 0), (0, pad))) if pad else b).view(np.uint64)

    def _write(self, at, vecs: np.ndarray) -> None:
        if not self.compact:
            self.mat[at] = vecs
            return
        top = np.abs(vecs).max(axis=1)
        top[top == 0] = 1.0
        self.bytes[at] = np.rint(vecs / top[:, None] * 127).astype(np.int8)
        self.scale[at] = top / 127
        self.bits[at] = self._bits(vecs)

    def _read(self, at) -> np.ndarray:
        """Rows as float vectors (rebuilt from the byte form when compact)."""
        if not self.compact:
            return self.mat[at]
        return self.bytes[at].astype(np.float32) * self.scale[at][:, None]

    # ---- changes ----
    def put(self, key, vec: np.ndarray, group: int = 0) -> None:
        self.put_many([key], np.asarray(vec, dtype=np.float32)[None], [group])

    def put_many(self, keys: list, vecs: np.ndarray, groups=None) -> None:
        if not len(keys):
            return
        with self.lock:
            at = []
            for k in keys:
                i = self.pos.get(k)
                if i is None:
                    i = self.pos[k] = len(self.keys)
                    self.keys.append(k)
                at.append(i)
            while len(self.keys) > len(self.group):
                self._grow()
            self._write(np.array(at), np.asarray(vecs, dtype=np.float32))
            if groups is not None:
                self.group[at] = groups
            if not self.compact and len(self.keys) > self.exact_max:
                self._to_compact()

    def remove(self, key) -> None:
        with self.lock:
            i = self.pos.pop(key, None)
            if i is None:
                return
            last = len(self.keys) - 1
            if i != last:                        # the last row takes the free place
                for a in self._arrays():
                    arr = getattr(self, a)
                    arr[i] = arr[last]
                self.keys[i] = self.keys[last]
                self.pos[self.keys[i]] = i
            self.keys.pop()

    def regroup(self, key, group: int) -> None:
        with self.lock:
            i = self.pos.get(key)
            if i is not None:
                self.group[i] = group

    # ---- questions ----
    def get(self, keys: list) -> np.ndarray:
        """The vectors of these keys, which must all be there."""
        with self.lock:
            return np.array(self._read(np.array([self.pos[k] for k in keys], dtype=np.int64)))

    def search(self, q: np.ndarray, k: int, groups=None) -> list[tuple]:
        """The k nearest, best first, as (key, similarity). groups: only vectors of these groups."""
        with self.lock:
            n = len(self.keys)
            if not n or k <= 0 or q.shape[0] != self.dim:
                return []
            rows = None if groups is None else np.flatnonzero(np.isin(self.group[:n], groups))
            if rows is not None and not len(rows):
                return []
            size = n if rows is None else len(rows)
            many = max(CANDIDATES, k * 10, size // CAND_PART)
            if not self.compact:
                sims = self.mat[:n] @ q
                if rows is not None:
                    sims = sims[rows]
            else:
                if size > many:
                    bits = self.bits[:n] if rows is None else self.bits[rows]
                    away = np.bitwise_count(bits ^ self._bits(q[None])).sum(axis=1, dtype=np.uint16)
                    near = np.argpartition(away, many)[:many]
                    rows = near if rows is None else rows[near]
                elif rows is None:
                    rows = np.arange(n)
                sims = self._read(rows) @ q
            k = min(k, len(sims))
            best = np.argpartition(-sims, k - 1)[:k]
            best = best[np.argsort(-sims[best], kind="stable")]
            return [(self.keys[i if rows is None else rows[i]], float(sims[i])) for i in best]

    def near(self, keys: list, at_least: float, cap: int = 50, step: int = 1000):
        """For each of these keys, its nearest others with a similarity of at_least or more: yields
        (key, [(other, similarity), ...]), best first, at most cap. Compares in blocks, and lets go of
        the lock between them, so searches go on meanwhile."""
        for s in range(0, len(keys), step):
            with self.lock:
                ask = [k for k in keys[s:s + step] if k in self.pos]
                if not ask:
                    continue
                q = self.get(ask)
                found: list[list] = [[] for _ in ask]
                n = len(self.keys)
                for a in range(0, n, BLOCK):
                    sims = q @ self._read(slice(a, min(n, a + BLOCK))).T
                    r, c = np.nonzero(sims >= at_least)
                    if not len(r):
                        continue
                    order = np.lexsort((-sims[r, c], r))
                    r, c = r[order], c[order]
                    first = np.searchsorted(r, np.arange(len(ask) + 1))
                    for i in np.unique(r):
                        # one more than cap: the vector itself is among them
                        js = c[first[i]:min(first[i + 1], first[i] + cap + 1)]
                        found[i] += [(self.keys[a + j], float(sims[i, j])) for j in js]
            for key, f in zip(ask, found):
                f = [x for x in f if x[0] != key]
                f.sort(key=lambda x: -x[1])
                yield key, f[:cap]

    def matrix(self) -> tuple[list, np.ndarray]:
        with self.lock:
            return list(self.keys), np.array(self._read(slice(0, len(self.keys))))
