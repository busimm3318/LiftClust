"""LiftClust for IVF, with the classic remedy for too few cells: split the basins (pre-registered).

Section 5 found lift's basins unusable as IVF cells: 55 (SIFT) and about 200 (GloVe) cells for 1,024 requested,
and 3-9x more vectors scanned at the same recall. Section 14 traced that to the few density minima in high dimension
and listed the classic remedy: split (LBG, bisecting / two-level k-means). Here the basins become the first level of
a two-level partition, and each basin is split by k-means into cells in proportion to its size, so that the index
has exactly 1,024 balanced cells.

Methods (all on the same training samples as section 5: 262,144 vectors of SIFT1M and GloVe-1.2M, seeds 0 and 1;
k = 1024; same process, 4 threads, one after the other; build time from the raw sample to the 1,024 centroids)
    kmeans             FAISS k-means, 25 iterations, from the shared initial centroids (the reference of section 5)
    two-level kmeans   control: coarse FAISS k-means with as many clusters as lift has basins on that sample (25
                       iterations), then every coarse cluster split by FAISS k-means (25 iterations) into a number
                       of cells proportional to its size (FAISS's two_level_clustering allocation: cumulative sums,
                       exactly 1,024 in all). The same as the candidate except the first level
    two-level kmeans 32   control: the usual two-level setting, sqrt(k) = 32 coarse clusters
    lift + split       candidate: lift on the NN-descent graph with the defaults and the merge with k = 1024, which keeps
                       every basin it can make (55 on SIFT, about 200 on GloVe in section 5), as the first level,
                       then the same split
Search as in section 5: IVF-Flat, nprobe 1 .. 256, vectors scanned per query at recall@10 = 0.90 and 0.95.

Criterion (fixed before the run)
    replaces k-means   lift + split's cost at recall 0.90 and at 0.95 are at most 1.01x kmeans's on both data
                       sets (the criterion of section 5), means over the two seeds
    lift adds          lift + split's costs are both at least 1 % below two-level kmeans (same number of coarse
                       clusters) on both data sets, or equal within 1 % with a build time at least 20 % lower
Build times are reported for all; the build criterion of section 19 of the k-means study is not used.
Expected: splitting fixes the number of cells, so the cost should come close to two-level k-means; whether the
lift basins are a better first level than k-means's own coarse clusters is open (they follow density, which may put
whole dense regions in one basin and give it many cells).

Not completed: the author stopped the run after the seed-0 SIFT builds and searches and chose the curved blade as the
remedy instead (experiments/lift_ivf_blade.py). The partial rows are in results/lift_ivf_split_partial.csv; no
criterion was judged.

    python -m experiments.lift_ivf_split run | report
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import pandas as pd

from experiments import lift_cluster as lc

RESULTS = os.path.join(os.path.dirname(__file__), "results")
OUT = os.path.join(RESULTS, "lift_ivf_split.csv")
K = 1024
METHODS = ("kmeans", "two-level kmeans", "two-level kmeans 32", "lift + split")


def allocation(sizes, total):
    """FAISS two_level_clustering's rebalanced allocation: cumulative sums, exactly `total` in all."""
    c = np.cumsum(sizes) * total // np.sum(sizes)
    out = c.copy()
    out[1:] -= c[:-1]
    return out


def split(xt, assign, n1, seed):
    """Every first-level group split by FAISS k-means into cells in proportion to its size."""
    import faiss

    sizes = np.bincount(assign, minlength=n1)
    alloc = allocation(sizes, K)
    cents = []
    for g in range(n1):
        k = int(min(alloc[g], sizes[g]))
        if k == 0:
            continue
        sub = np.ascontiguousarray(xt[assign == g])
        if k == 1:
            cents.append(sub.mean(0, keepdims=True))
            continue
        km = faiss.Kmeans(xt.shape[1], k, niter=25, seed=seed, verbose=False)
        km.train(sub)
        cents.append(km.centroids)
    return np.vstack(cents).astype(np.float32)


def build(method, xt, C0, seed, n_basins=None):
    import faiss

    t0 = time.perf_counter()
    info = {}
    if method == "kmeans":
        km = faiss.Kmeans(xt.shape[1], K, niter=25, seed=seed, max_points_per_centroid=10 ** 9, verbose=False)
        km.train(xt, init_centroids=C0)
        C = km.centroids
    elif method.startswith("two-level"):
        n1 = 32 if method.endswith("32") else n_basins
        km = faiss.Kmeans(xt.shape[1], n1, niter=25, seed=seed, max_points_per_centroid=2000, verbose=False)
        km.train(xt)
        assign = km.index.search(xt, 1)[1][:, 0]
        C = split(xt, assign, n1, seed)
        info["first_level"] = n1
    else:
        X64 = np.ascontiguousarray(xt, dtype=np.float64)
        D, I = lc.knn_graph(X64, method="nndescent")
        info["graph_seconds"] = time.perf_counter() - t0
        labels, reps, _ = lc.lift_cluster(X64, K, graph=(D, I))
        n1 = int(labels.max() + 1)
        C = split(xt, labels, n1, seed)
        info["first_level"] = n1
    return np.ascontiguousarray(C, dtype=np.float32), time.perf_counter() - t0, info


def run(out=OUT):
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
            for method in ("lift + split", "kmeans", "two-level kmeans", "two-level kmeans 32"):
                n_basins = built["lift + split"][2]["first_level"] if method == "two-level kmeans" else None
                built[method] = build(method, xt, C0, seed, n_basins)
                C, secs, info = built[method]
                for r in evaluate(xb, xq, gt, C):
                    rows.append(dict(dataset=name, seed=seed, method=method, train_seconds=secs, lists=len(C), **info, **r))
                print(name, seed, f"{method:20s} {secs:6.1f}s, {len(C)} lists, first level {info.get('first_level', '-')}",
                      flush=True)
                pd.DataFrame(rows).to_csv(out, index=False)
    return report(out)


def report(out=OUT):
    from experiments.common import cost_at

    df = pd.read_csv(out)
    res = []
    for (name, m), g in df.groupby(["dataset", "method"]):
        c = [np.mean([cost_at(h, t) for _, h in g.groupby("seed")]) for t in (0.90, 0.95)]
        res.append(dict(dataset=name, method=m, build=g.groupby("seed").train_seconds.first().mean(), cost90=c[0],
                        cost95=c[1], imbalance=g.groupby("seed").imbalance.first().mean(),
                        first_level=g.groupby("seed").first_level.first().mean() if "first_level" in g else np.nan))
    r = pd.DataFrame(res).set_index(["dataset", "method"])
    pd.set_option("display.width", 250)
    print(r.round(3).to_string())
    replaces, adds = True, True
    for name in ("sift", "glove"):
        a, k, t = r.loc[(name, "lift + split")], r.loc[(name, "kmeans")], r.loc[(name, "two-level kmeans")]
        replaces &= a.cost90 <= 1.01 * k.cost90 and a.cost95 <= 1.01 * k.cost95
        better = a.cost90 <= 0.99 * t.cost90 and a.cost95 <= 0.99 * t.cost95
        equal_faster = (abs(a.cost90 / t.cost90 - 1) <= 0.01 and abs(a.cost95 / t.cost95 - 1) <= 0.01
                        and a.build <= 0.8 * t.build)
        adds &= better or equal_faster
        print(f"{name}: lift + split vs kmeans cost {a.cost90 / k.cost90:.3f}x / {a.cost95 / k.cost95:.3f}x, "
              f"build {a.build:.1f}s vs {k.build:.1f}s; vs two-level kmeans {a.cost90 / t.cost90:.3f}x / "
              f"{a.cost95 / t.cost95:.3f}x, build {t.build:.1f}s")
    print(f"replaces k-means: {bool(replaces)}; lift adds over two-level k-means: {bool(adds)}")
    return r


if __name__ == "__main__":
    {"run": run, "report": report}[sys.argv[1] if len(sys.argv) > 1 else "report"]()
