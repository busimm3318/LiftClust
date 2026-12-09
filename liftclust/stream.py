"""Incremental lift clustering for data that keeps arriving (and, with a window, leaving).

At every batch: the new points are searched among the current points (FAISS, exact); an existing point takes a
new point into its m neighbours when it is nearer than its farthest one; points leaving the window are dropped
from the lists and the lists left short are searched again; heights start from the previous ones (a new point
from its neighbours' mean) and take a few lifting steps; persistence merge to k; then shaving from the top (a
point whose kNN density is below alpha of its basin's peak density is noise).

The update costs O(b n) for a batch of b points in a window of n, against O(n^2) for a recomputation, so it pays
only for large windows (docs/results.md, stream section).
"""
from __future__ import annotations

import numpy as np
from numba import njit

from .core import DEFAULTS, M, _near_share, merge, reference_radius, shave

ALPHA, T_WARM = 0.2, 5


@njit(cache=True)
def _reverse(I, D, new_rows, cand_I, cand_D, n_old):
    """Existing point j takes new point q into its list when q is nearer than j's farthest neighbour."""
    for a in range(len(new_rows)):
        q = new_rows[a]
        for b in range(cand_I.shape[1]):
            j = cand_I[a, b]
            if j < 0 or j >= n_old:
                continue
            w = 0
            for c in range(1, I.shape[1]):
                if D[j, c] > D[j, w]:
                    w = c
            if cand_D[a, b] < D[j, w]:
                dup = False
                for c in range(I.shape[1]):
                    if I[j, c] == q:
                        dup = True
                if not dup:
                    I[j, w] = q
                    D[j, w] = cand_D[a, b]


def _search(P, rows, m):
    import faiss

    idx = faiss.IndexFlatL2(P.shape[1])
    idx.add(np.ascontiguousarray(P, dtype=np.float32))
    Dq, Iq = idx.search(np.ascontiguousarray(P[rows], dtype=np.float32), m + 1)
    out_I = np.full((len(rows), m), -1, dtype=np.int64)
    out_D = np.full((len(rows), m), np.inf)
    for a, r in enumerate(rows):
        keep = Iq[a] != r
        ii, dd = Iq[a][keep][:m], Dq[a][keep][:m]
        out_I[a, :len(ii)] = ii
        out_D[a, :len(dd)] = np.sqrt(np.maximum(dd, 0))
    return out_I, out_D


def _labels(P, D, I, z, k, alpha):
    labels, reps = merge(z, I, k, tie=D.mean(1))
    return shave(labels, reps, D, alpha)


class LiftStream:
    """Incremental lift clustering.

        s = LiftStream()
        for t, Xb in enumerate(batches):
            labels = s.update(Xb, t, k, expire_before=t - window + 1)   # labels of s.P, the points in the window

    ``expire_before`` drops the points that arrived before that batch (None keeps everything).
    """

    def __init__(self, m=M, alpha=ALPHA, steps=T_WARM):
        self.m, self.alpha, self.steps = m, alpha, steps
        self.P = None

    def update(self, Xb, t, k, expire_before=None):
        m = self.m
        if self.P is None:                                       # first batch: from scratch
            self.P, self.birth = Xb.copy(), np.full(len(Xb), t)
            self.I, self.D = _search(self.P, np.arange(len(Xb)), m)
            self.z = np.zeros(len(Xb))
            steps = DEFAULTS["T"]
        else:
            steps = self.steps
            if expire_before is not None:                        # points leaving the window
                keep = self.birth >= expire_before
                if not keep.all():
                    new_id = np.cumsum(keep) - 1
                    I = np.where(self.I >= 0, self.I, 0)
                    valid = (self.I >= 0) & keep[I]
                    self.I = np.where(valid, new_id[I], -1)[keep]
                    self.D = np.where(valid, self.D, np.inf)[keep]
                    self.P, self.birth, self.z = self.P[keep], self.birth[keep], self.z[keep]
            n_old = len(self.P)
            self.P = np.vstack([self.P, Xb])
            self.birth = np.concatenate([self.birth, np.full(len(Xb), t)])
            new_rows = np.arange(n_old, len(self.P))
            cI, cD = _search(self.P, new_rows, m)
            self.I = np.vstack([self.I, cI])
            self.D = np.vstack([self.D, cD])
            _reverse(self.I, self.D, new_rows, cI, cD, n_old)
            short = np.flatnonzero((self.I[:n_old] < 0).any(1))   # lists that lost neighbours
            if len(short):
                sI, sD = _search(self.P, short, m)
                self.I[short], self.D[short] = sI, sD
            zn = np.array([self.z[[j for j in row if 0 <= j < n_old]].mean() if (row[(row >= 0) & (row < n_old)]).size
                           else 0.0 for row in cI])
            self.z = np.concatenate([self.z, zn])
        r = reference_radius(self.D)
        D2 = np.ascontiguousarray(self.D * self.D)
        f = np.empty(len(self.P))
        for _ in range(steps):
            _near_share(D2, np.ascontiguousarray(self.I), self.z, r * r, f)
            self.z += DEFAULTS["eta"] * r * (1.0 - 2.0 * f)
            self.z -= self.z.mean()
        return _labels(self.P, self.D, self.I, self.z, k, self.alpha)
