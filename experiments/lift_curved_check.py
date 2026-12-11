"""Does the curved blade with lambda = 0.5 hold on data it was not seen on? (pre-registered; section 10.1 chose
lambda = 0.5 on its own synthetic set, so that set is not used here)

Rules (as in section 10.1; lambda fixed at 0.5, no other choice made): flat cut (lambda = 0), curved blade lambda =
0.5 (the candidate), curved blade lambda = 1, tilted plane (minimum-norm least squares through the floors), height
above the element's own basin floor, and the kNN density ratio to the basin's peak (the incumbent: the shaving
LiftStream uses, alpha = 0.2).
Budget: every rule keeps the same number of elements, the number the density ratio keeps at its own threshold
alpha = 0.2, chosen by rank (ties broken by the smaller mean neighbour distance, as the merge does). Reported
alongside, not judged: the budget equal to the true number of cluster points (an oracle budget).

Held-out settings (merge to the true number of clusters, lift defaults)
    uneven-2d, uneven-5d     the sets of section 8: five Gaussian clusters of 20000, 5000, 1000, 500 and 200 points
                             (unit sd, means uniform in [-10, 10]^d) plus 10 % uniform noise over the bounding box,
                             seeds 0 and 1
    uneven-10d, uneven-20d   the same generator in 10 and 20 dimensions, seeds 0 and 1
    synth-2d, synth-5d       the streams of section 9 (window of 5 batches, k_t at every batch, seeds 0 and 1); the
                             landscape at every batch is LiftStream's (incremental heights, FAISS engine)
    mnist-umap5              the MNIST stream of section 9 (cumulative, no noise label)
Measure: J = (share kept of the worst-kept cluster) - (share of the noise kept), clusters with at least 20 points in
the set or window; for the streams the mean over batches. Settings with two seeds are averaged over the seeds.

Criterion (fixed before the run): the curved blade with lambda = 0.5 holds when its J is at least the density
ratio's in at least 5 of the 7 settings.
Expected (from section 10.1): the blade protects a cluster only when the merge leaves it a floor, so it should lose
where the merge misplaces floors (2-D, where section 8 already found lift at ARI 0.75 on uneven-2d) and win in 5
dimensions and more. Reported alongside: the share of clusters that got a floor.

    python -m experiments.lift_curved_check run | report
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

from experiments import lift_cluster as lc
from experiments.lift_curved import dents, surface

RESULTS = os.path.join(os.path.dirname(__file__), "results")
OUT = os.path.join(RESULTS, "lift_curved_check.csv")
ALPHA = 0.2
RULES = ("flat (lambda=0)", "curved lambda=0.5", "curved lambda=1", "tilted plane", "above own floor", "density ratio")


def uneven(d, seed):
    """The generator of section 8 (experiments/lift_fair.py, uneven), in any dimension."""
    rng = np.random.default_rng(seed)
    sizes = (20000, 5000, 1000, 500, 200)
    means = rng.uniform(-10, 10, size=(len(sizes), d))
    X = np.vstack([means[c] + rng.normal(size=(s, d)) for c, s in enumerate(sizes)])
    y = np.repeat(np.arange(len(sizes)), sizes)
    lo, hi = X.min(0), X.max(0)
    noise = rng.uniform(lo, hi, size=(int(0.1 * len(X)), d))
    return np.vstack([X, noise]), np.concatenate([y, np.full(len(noise), -1)])


def keep_n(h, tie, n):
    keep = np.zeros(len(h), dtype=bool)
    keep[np.lexsort((tie, h))[:n]] = True
    return keep


def judge(X, y, D, z, labels, reps):
    """Rows (one per rule and budget) for one landscape."""
    tie = D.mean(1)
    dens = 1.0 / (D.mean(1) + 1e-300)
    ratio = dens / dens[reps][labels]
    a, s = dents(X, z, labels, reps)
    u = surface(X, X[reps], a, s)
    A = np.c_[np.ones(len(reps)), X[reps]]
    coef = np.linalg.lstsq(A, z[reps], rcond=None)[0]
    h = {"flat (lambda=0)": z, "curved lambda=0.5": z - 0.5 * u, "curved lambda=1": z - u,
         "tilted plane": z - np.c_[np.ones(len(X)), X] @ coef, "above own floor": z - z[reps][labels],
         "density ratio": -ratio}
    clusters = [c for c in np.unique(y[y >= 0]) if (y == c).sum() >= 20]
    floors = float(np.mean([c in set(y[reps]) for c in clusters]))
    rows = []
    for budget, n in (("alpha=0.2", int((ratio >= ALPHA).sum())), ("oracle", int((y >= 0).sum()))):
        for rule in RULES:
            keep = keep_n(h[rule], tie, n)
            kept = [float(keep[y == c].mean()) for c in clusters]
            noise = float(keep[y < 0].mean()) if (y < 0).any() else 0.0
            rows.append(dict(budget=budget, rule=rule, keep_share=n / len(X), worst=min(kept), noise=noise,
                             J=min(kept) - noise, floors=floors))
    return rows


def run(out=OUT):
    from experiments import lift_stream as ls
    from liftclust.stream import LiftStream

    rows = []

    def save():
        pd.DataFrame(rows).to_csv(out, index=False)

    for d in (2, 5, 10, 20):
        for seed in (0, 1):
            X, y = uneven(d, seed)
            D, I = lc.knn_graph(X)
            z = lc.lift(D, I, lc.reference_radius(D), lc.DEFAULTS["T"], lc.DEFAULTS["eta"])
            labels, reps = lc.merge(z, I, 5, tie=D.mean(1))
            for r in judge(X, y, D, z, labels, reps):
                rows.append(dict(setting=f"uneven-{d}d", seed=seed, batch=-1, **r))
            print(pd.DataFrame([q for q in rows if q["setting"] == f"uneven-{d}d" and q["seed"] == seed
                                and q["budget"] == "alpha=0.2"])[["rule", "keep_share", "worst", "noise", "J", "floors"]]
                  .round(3).to_string(index=False), flush=True)
            save()
    streams = [(f"synth-{d}d", s, ls.synth(d, s)) for d in (2, 5) for s in (0, 1)] + [("mnist-umap5", 0, ls.mnist_stream())]
    for name, seed, (batches, emerging, window) in streams:
        st = LiftStream(alpha=0.0)
        for t in range(len(batches)):
            lo = 0 if window is None else max(0, t - window + 1)
            yw = np.concatenate([b[1] for b in batches[lo:t + 1]])
            k = len(np.unique(yw[yw >= 0]))
            lab0 = st.update(batches[t][0], t, k, expire_before=lo)
            labels, reps = lc.merge(st.z, st.I, k, tie=st.D.mean(1))
            assert np.array_equal(lab0, labels)
            for r in judge(st.P, yw, st.D, st.z, labels, reps):
                rows.append(dict(setting=name, seed=seed, batch=t, **r))
        g = pd.DataFrame([q for q in rows if q["setting"] == name and q["seed"] == seed and q["budget"] == "alpha=0.2"])
        print(name, seed, g.groupby("rule")[["J", "floors"]].mean().round(3).to_dict(), flush=True)
        save()
    save()
    return report(out)


def report(out=OUT):
    df = pd.read_csv(out)
    pd.set_option("display.width", 250)
    for budget in ("alpha=0.2", "oracle"):
        g = (df[df.budget == budget].groupby(["setting", "seed", "rule"])[["J", "worst", "noise", "floors", "keep_share"]]
             .mean().groupby(["setting", "rule"]).mean())
        print(f"budget {budget}: J")
        print(g.J.unstack()[list(RULES)].round(3).to_string())
        if budget == "alpha=0.2":
            print(g[["floors", "keep_share"]].xs("density ratio", level="rule").round(3).to_string())
            J = g.J.unstack()
            wins = int((J["curved lambda=0.5"] >= J["density ratio"]).sum())
            print(f"curved lambda=0.5 >= density ratio in {wins} of {len(J)} settings (need 5) -> holds: {wins >= 5}")
    return df


if __name__ == "__main__":
    {"run": run, "report": report}[sys.argv[1] if len(sys.argv) > 1 else "report"]()
