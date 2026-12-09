"""Exponential sinking (the author's proposal): an element that has gone below 0 has its height multiplied by e^t at
every later step, t growing with the steps, so basins deepen faster and faster.

Operationalisation (fixed before the runs)
    reference   0 is the starting plane (z = 0) and heights are not centred. Centring is a uniform shift: it changes
                neither the height differences (so neither the near shares f nor the merge) nor the order, so the
                plain lift is the same without it; but with multiplied heights the mean would move 0 itself.
    step        f from the current heights; z += eta r (1 - 2 f) for every element; then the sinking:
    element-global   an element is "sunk" from the first step its height is below 0; every sunk element gets
                     z *= e^t, t = the global step (1 .. T)
    element-since    the same with t = steps since it sank (1, 2, ...)
    basin-global     the other reading of the proposal: an element is sunk from the first step the basin it runs
                     down to (downhill on the current heights) has its minimum below 0; z *= e^t, t = global step
    lift T=20 / T=1  the plain rule (references; T=20 equals section 3, which this run checks)
    saturating       (added before any run, at the author's request: deepen fast at first, then more and more slowly,
                     and finally not at all) an element sunk tau steps ago (tau = 1 at the step it sank) has been
                     multiplied in all by S(tau) = 1 + A (1 - exp(-tau / kappa)), i.e. z *= S(tau) / S(tau - 1) at
                     each step: the factor starts at 1 + A (1 - e^(-1/kappa)) and tends to 1, the total depth
                     factor to 1 + A. A in {1, 3} (at most 2x / 4x deeper), kappa in {1, 3} (about 95 % of the
                     deepening within 3 / 9 steps); element reading. The pair with the largest mean ARI on the three
                     development mixtures is the one reported as "saturating"; all four are listed.
    Everything else as in section 3: m = 32, r rule, eta = 0.05, T = 20, persistence merge to the true k.
Data: the three development mixtures and the seven evaluation sets of section 3 (exact neighbour graph).
Measures: ARI, basins before merging, clusters, largest cluster share, share sunk at step 1, sunk elements whose
height ended above 0 (the multiplication then pushes them up), non-finite heights.

Expected before the run (from the algorithm)
    1. Multiplying by e^t >= e makes height gaps among sunk elements exceed r within a few steps, so they stop
       counting each other as near; the rule then only shifts them uniformly and their order is frozen at the order
       they had when they sank. About half the elements sink at step 1 (f > 1/2, which r makes the typical case),
       so the dense half keeps the step-1 (ball-count density) landscape: results move toward "lift T=1".
    2. Depth grows with how early an element sank, so the persistence of a basin is dominated by when its minimum
       sank, i.e. by its peak density: spurious minima of a dense cluster outrank the true minimum of a sparse one,
       and clusters of lower density are merged away (expected to hurt "varied" most).
    3. basin-global: every basin minimum is below 0 after step 1, so every element is sunk at step 1 and all heights
       are scaled together; the landscape freezes at step 1 and the labels should equal "lift T=1".
    4. The number of basins cannot grow beyond the step-1 landscape's, so the shortfall of basins for IVF / PQ
       (sections 5 and 7) is not addressed.
    5. saturating: the total factor is bounded by 1 + A and is about the same for every element sunk more than ~3
       kappa steps before the end, so the re-ranking of persistence by sinking time (2) is bounded; positive factors
       keep the order, so the effect comes only from fewer near pairs between sunk elements. Expected close to the
       plain lift (ARI within about 0.05 on most sets), less harmful than the exponential on uneven densities, not
       better in high dimension, and the same basin shortfall.

    python -m experiments.lift_sink run | report
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

from experiments import lift_cluster as lc
from liftclust.core import _near_share, _symmetric, _tomato_tree

OUT = os.path.join(os.path.dirname(__file__), "results", "lift_sink.csv")
SATURATING = tuple(f"saturating A={A} kappa={k}" for A in (1, 3) for k in (1, 3))
MODES = ("lift T=20", "lift T=1", "element-global", "element-since", "basin-global") + SATURATING


def lift_sink(D, I, r, T, eta, mode):
    """Heights after T steps with the sinking rule; returns (z, step at which each element sank, -1 = never)."""
    n = len(D)
    D2, r2 = np.ascontiguousarray(D * D), r * r
    I = np.ascontiguousarray(I)
    z = np.zeros(n)
    f = np.empty(n)
    first = np.full(n, -1)
    tie = D.mean(1)
    off, adj = _symmetric(I)
    for t in range(1, T + 1):
        _near_share(D2, I, z, r2, f)
        z += eta * r * (1.0 - 2.0 * f)
        if mode in ("lift T=20", "lift T=1"):
            continue
        if mode.startswith("saturating"):
            A, kappa = (float(v.split("=")[1]) for v in mode.split()[1:])
            newly = (first < 0) & (z < 0)
            first[newly] = t
            tau = (t - first + 1).astype(np.float64)
            S = lambda x: 1.0 + A * (1.0 - np.exp(-x / kappa))      # noqa: E731
            z = np.where(first > 0, z * S(tau) / S(tau - 1), z)
            continue
        if mode.startswith("element"):
            newly = (first < 0) & (z < 0)
        else:
            basin, _, _ = _tomato_tree(z, np.lexsort((tie, z)), off, adj)
            newly = (first < 0) & (z[basin] < 0)
        first[newly] = t
        sunk = first > 0
        power = np.where(sunk, t if mode.endswith("global") else t - first + 1, 0)
        z = np.where(sunk, z * np.exp(power.astype(np.float64)), z)
    return z, first


def run(out=OUT):
    rows = []
    for name in lc.DEV_SETS + lc.EVAL_SETS:
        X, y = lc.dataset(name)
        X = np.ascontiguousarray(X, dtype=np.float64)
        k = len(np.unique(y))
        D, I = lc.knn_graph(X)
        r = lc.reference_radius(D)
        tie = D.mean(1)
        base = None
        for mode in MODES:
            T = 1 if mode == "lift T=1" else lc.DEFAULTS["T"]
            z, first = lift_sink(D, I, r, T, lc.DEFAULTS["eta"], mode)
            finite = bool(np.isfinite(z).all())
            labels, reps = lc.merge(z, I, k, tie=tie) if finite else (np.zeros(len(z), dtype=int), np.array([0]))
            if mode == "lift T=20":                     # must equal the centred lift of section 3
                ref, _, _ = lc.lift_cluster(X, k, graph=(D, I))
                base = bool(np.array_equal(ref, labels))
            rows.append(dict(data=name, n=len(X), d=X.shape[1], k=k, mode=mode, ari=lc.scores(y, labels)[0],
                             basins=lc.n_minima(z, I, tie) if finite else -1, clusters=len(reps),
                             largest_share=float(np.bincount(labels).max() / len(labels)),
                             sunk_step1=float((first == 1).mean()), sunk_ever=float((first > 0).mean()),
                             sunk_ended_above_0=int(((first > 0) & (z > 0)).sum()), finite=finite,
                             same_as_section3=base if mode == "lift T=20" else np.nan))
        print(pd.DataFrame([q for q in rows if q["data"] == name]).round(3).to_string(index=False), flush=True)
        pd.DataFrame(rows).to_csv(out, index=False)
    return report(out)


def report(out=OUT):
    df = pd.read_csv(out)
    pd.set_option("display.width", 250)
    for col in ("ari", "basins", "largest_share", "sunk_step1"):
        print(col)
        print(df.pivot_table(index="data", columns="mode", values=col).round(3)[list(MODES)].to_string())
    print("lift T=20 without centring equals section 3:", df[df["mode"] == "lift T=20"].same_as_section3.all())
    dev = df[df.data.isin(lc.DEV_SETS) & df["mode"].isin(SATURATING)].groupby("mode").ari.mean()
    print("saturating, mean ARI on the development mixtures:", dev.round(4).to_dict(), "-> chosen:", dev.idxmax())
    return df


if __name__ == "__main__":
    {"run": run, "report": report}[sys.argv[1] if len(sys.argv) > 1 else "report"]()
