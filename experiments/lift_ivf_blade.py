"""LiftClust for IVF with the curved blade as the remedy for too few cells (the author's choice; pre-registered).

Section 5: lift's basins give 55 (SIFT) and about 200 (GloVe) IVF cells for 1,024 requested, and 3-9x more vectors
scanned at the same recall. Remedy here (instead of splitting the basins with k-means, which the author stopped):
the curved blade of section 10.1. A smooth surface u with one Gaussian dent through every basin floor (depth solved so
that u passes through every floor height; width = the median distance of the basin's members to its floor / sqrt(2),
at least the reference radius r) is flattened by lambda and subtracted, and the basins are found again on the height
above the blade, h = z - lambda u: the bowl of every large basin is taken away and the minima inside it show. The
merge keeps exactly the 1,024 most persistent of them; the IVF centroids are the means of the cells.

    lambda = 0.5 is the judged value, fixed in advance (the value section 10.1 found; not chosen on IVF data);
    0.25, 0.75 and 1 are reported alongside.
    A probe on the seed-0 SIFT and GloVe samples before this was written (exact graph) gave 1,024 cells for every
    lambda >= 0.25, the largest holding 7-8 % of the sample (plain lift: 26.6 % and 11.9 %); no search was run.

Methods (the training samples of section 5: 262,144 vectors of SIFT1M and GloVe-1.2M, seeds 0 and 1; k = 1024; same
process, 4 threads, one after the other; build time from the raw sample to the 1,024 centroids)
    kmeans              FAISS k-means, 25 iterations, from the shared initial centroids (the reference)
    lift                plain lift on the NN-descent graph (section 11.1; the cells are its basins)
    lift + blade (l)    the same graph and heights, the blade, the merge on h to 1,024 cells
Search as in section 5 (IVF-Flat, nprobe 1 .. 256): vectors scanned per query at recall@10 = 0.90 and 0.95.

Criterion (fixed before the run)
    replaces k-means    lift + blade (0.5)'s costs at recall 0.90 and 0.95 are at most 1.01x kmeans's on both data
                        sets (the criterion of section 5), means over the two seeds
    the blade helps     its costs are below plain lift's at both recalls on both data sets
Expected: the blade fixes the number of cells but they stay uneven (largest 7-8 % against 0.3 % for k-means), so the
cost should fall far below plain lift's and stay well above k-means's: the blade helps, it does not replace k-means.

    python -m experiments.lift_ivf_blade run | report
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import pandas as pd

from experiments import lift_cluster as lc

RESULTS = os.path.join(os.path.dirname(__file__), "results")
OUT = os.path.join(RESULTS, "lift_ivf_blade.csv")
K = 1024
LAMBDAS = (0.25, 0.5, 0.75, 1.0)


def _sq(Q, F):
    return np.maximum((Q * Q).sum(1)[:, None] + (F * F).sum(1)[None, :] - 2 * Q @ F.T, 0)


def blade(X, z, labels, reps, r, chunk=50_000):
    """u at every element: one Gaussian dent per basin floor, passing through every floor height."""
    F = X[reps]
    s = np.array([np.median(np.sqrt(_sq(X[labels == i], F[i:i + 1])[:, 0])) / np.sqrt(2) for i in range(len(reps))])
    s = np.maximum(s, r)
    a = np.linalg.solve(np.exp(-_sq(F, F) / (2 * s[None, :] ** 2)), z[reps])
    u = np.empty(len(X))
    for c0 in range(0, len(X), chunk):
        u[c0:c0 + chunk] = (a[None, :] * np.exp(-_sq(X[c0:c0 + chunk], F) / (2 * s[None, :] ** 2))).sum(1)
    return u


def means(X, labels):
    kk = labels.max() + 1
    C = np.zeros((kk, X.shape[1]))
    np.add.at(C, labels, X)
    return (C / np.bincount(labels, minlength=kk)[:, None]).astype(np.float32)


def run(out=OUT):
    import faiss

    from experiments.common import evaluate, load, prefix

    X = np.random.default_rng(0).normal(size=(3000, 8))          # load the compiled kernels first
    lc.lift_cluster(X, 5, graph=lc.knn_graph(X, method="nndescent"))
    rows = []
    for name in ("sift", "glove"):
        xb, xq, gt = load(name)
        for seed in (0, 1):
            p = prefix(name, seed)
            xt, C0 = np.load(p + "-xt.npy"), np.load(p + "-C0.npy").astype(np.float32)
            built = {}
            t0 = time.perf_counter()
            km = faiss.Kmeans(xt.shape[1], K, niter=25, seed=seed, max_points_per_centroid=10 ** 9, verbose=False)
            km.train(xt, init_centroids=C0)
            built["kmeans"] = (km.centroids, time.perf_counter() - t0, {})
            t0 = time.perf_counter()
            X64 = np.ascontiguousarray(xt, dtype=np.float64)
            D, I = lc.knn_graph(X64, method="nndescent")
            t_graph = time.perf_counter() - t0
            r = lc.reference_radius(D)
            z = lc.lift(D, I, r, lc.DEFAULTS["T"], lc.DEFAULTS["eta"])
            tie = D.mean(1)
            labels, reps = lc.merge(z, I, K, tie=tie)
            t_lift = time.perf_counter() - t0
            built["lift"] = (means(X64, labels), t_lift, dict(graph_seconds=t_graph))
            t1 = time.perf_counter()
            u = blade(X64, z, labels, reps, r)
            t_blade = time.perf_counter() - t1
            for lam in LAMBDAS:
                t2 = time.perf_counter()
                lab, rep = lc.merge(z - lam * u, I, K, tie=tie)
                C = means(X64, lab)
                built[f"lift + blade ({lam:g})"] = (C, t_lift + t_blade + time.perf_counter() - t2,
                                                    dict(graph_seconds=t_graph,
                                                         largest=float(np.bincount(lab).max() / len(lab))))
            for method, (C, secs, info) in built.items():
                for row in evaluate(xb, xq, gt, np.ascontiguousarray(C, dtype=np.float32)):
                    rows.append(dict(dataset=name, seed=seed, method=method, train_seconds=secs, lists=len(C), **info,
                                     **row))
                print(name, seed, f"{method:22s} {secs:6.1f}s, {len(C)} lists", flush=True)
                pd.DataFrame(rows).to_csv(out, index=False)
    return report(out)


def report(out=OUT):
    from experiments.common import cost_at

    df = pd.read_csv(out)
    res = []
    for (name, m), g in df.groupby(["dataset", "method"]):
        c = [np.mean([cost_at(h, t) for _, h in g.groupby("seed")]) for t in (0.90, 0.95)]
        first = g.groupby("seed").first()
        res.append(dict(dataset=name, method=m, build=first.train_seconds.mean(), lists=first.lists.mean(),
                        largest_list=first.max_list.mean(), imbalance=first.imbalance.mean(), cost90=c[0], cost95=c[1]))
    r = pd.DataFrame(res).set_index(["dataset", "method"])
    ds = r.index.get_level_values("dataset")
    r["x kmeans 0.90"] = r.cost90.values / r.cost90.xs("kmeans", level="method").reindex(ds).values
    r["x kmeans 0.95"] = r.cost95.values / r.cost95.xs("kmeans", level="method").reindex(ds).values
    pd.set_option("display.width", 250)
    print(r.round(3).to_string())
    cand = "lift + blade (0.5)"
    replaces = all(r.loc[(n, cand), "x kmeans 0.90"] <= 1.01 and r.loc[(n, cand), "x kmeans 0.95"] <= 1.01
                   for n in ("sift", "glove"))
    helps = all(r.loc[(n, cand)].cost90 < r.loc[(n, "lift")].cost90 and r.loc[(n, cand)].cost95 < r.loc[(n, "lift")].cost95
                for n in ("sift", "glove"))
    print(f"replaces k-means: {replaces}; the blade helps plain lift: {helps}")
    return r


if __name__ == "__main__":
    {"run": run, "report": report}[sys.argv[1] if len(sys.argv) > 1 else "report"]()
