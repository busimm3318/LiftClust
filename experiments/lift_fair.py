"""Lift clustering on an equal footing with its controls, and where it should be at home.

Part A: same engine. The first runs (lift_cluster, lift_tasks) gave lift an exact all-pairs neighbour graph (O(n^2 d), 185 s on
a 262k SIFT sample) and a slow graph symmetrisation, while k-means ran on FAISS's optimised GEMM. Here the
neighbour graph is FAISS's approximate HNSW search (M 32, efSearch 128; 0.99 neighbour recall on the SIFT
sample), the lifting step and the symmetrisation are numba kernels (results identical to the first runs on the
exact graph), and every method runs in the same process, with the same 4 threads, one after the other on the
same data; times include everything from the raw vectors to the centers.
    ivf       SIFT1M and GloVe-1.2M, nlist 1024, the reference training samples (seeds 0 and 1): FAISS k-means
              (25 iterations) against lift; build time, vectors scanned at recall 0.90 and 0.95
    pq        SIFT1M, 16 x 256: FAISS PQ training against lift; time, MSE, recall@10
    cluster   the seven sets of docs/results.md section 3: k-means (scikit-learn, 3 starts) against lift on the HNSW graph;
              time and ARI
The criteria of lift_tasks are re-applied to ivf and pq.

Part B: settings that favour density-based clustering (written before the runs; lift defaults unchanged).
    embed     clustering of 2-D and 5-D UMAP embeddings (n_neighbors 15, min_dist 0, as BERTopic and single-cell
              pipelines use them before HDBSCAN) of MNIST, Fashion-MNIST and 20 Newsgroups (LSA 100)
    uneven    five Gaussian clusters in 2-D and 5-D with sizes 20000, 5000, 1000, 500, 200 plus 10 % uniform
              background noise (ARI on the cluster points)
    shapes    non-convex shapes beyond 2-D: two moons and two circles embedded in 10-D (8 extra dimensions of
              small noise, sd 0.05), and nested spheres in 3-D (radii 1 and 2, noise 0.1)
    methods   lift, ToMATo with a kNN density (same graph and merge), k-means, HDBSCAN (defaults and
              min_cluster_size n / (2k)); k-based methods get the true k
Lift is called favoured in a setting family when its mean ARI is at least k-means's.

    python -m experiments.lift_fair ivf | pq | cluster | embed | uneven | shapes | report
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import pandas as pd

from experiments import lift_cluster as lc

RESULTS = os.path.join(os.path.dirname(__file__), "results")
OUT = {t: os.path.join(RESULTS, f"lift_fair_{t}.csv") for t in ("ivf", "pq", "cluster", "embed", "uneven", "shapes")}


def lift_fast(X, k):
    """Lift clustering on the HNSW graph; (centers, labels, seconds, number of clusters)."""
    t0 = time.perf_counter()
    X64 = np.ascontiguousarray(X, dtype=np.float64)
    D, I = lc.knn_graph(X64, method="hnsw")
    z = lc.lift(D, I, lc.reference_radius(D), lc.DEFAULTS["T"], lc.DEFAULTS["eta"])
    labels, _ = lc.merge(z, I, k, tie=D.mean(1))
    kk = labels.max() + 1
    from scipy.sparse import csr_matrix

    A = csr_matrix((np.ones(len(labels)), (labels, np.arange(len(labels)))), shape=(kk, len(labels)))
    C = np.asarray(A @ X64) / np.bincount(labels, minlength=kk)[:, None]
    return C, labels, time.perf_counter() - t0, kk


def _save(rows, key):
    df = pd.DataFrame(rows)
    df.to_csv(OUT[key], index=False)
    pd.set_option("display.width", 250)
    print(df.round(4).to_string(index=False), flush=True)
    return df


# --------------------------------------------------------------------------------------------- part A

def ivf():
    import faiss

    from experiments.common import evaluate, load, prefix

    rows = []
    for name in ("sift", "glove"):
        xb, xq, gt = load(name)
        for seed in (0, 1):
            xt = np.load(prefix(name, seed) + "-xt.npy")
            C0 = np.load(prefix(name, seed) + "-C0.npy").astype(np.float32)
            km = faiss.Kmeans(xt.shape[1], 1024, niter=25, seed=seed, max_points_per_centroid=10 ** 9, verbose=False)
            t0 = time.perf_counter()
            km.train(xt, init_centroids=C0)
            t_km = time.perf_counter() - t0
            C, labels, t_lift, kk = lift_fast(xt, 1024)
            for method, cent, secs, lists in (("kmeans", km.centroids, t_km, 1024), ("lift", C.astype(np.float32), t_lift, kk)):
                for r in evaluate(xb, xq, gt, cent):
                    rows.append(dict(dataset=name, seed=seed, method=method, train_seconds=secs, lists=lists, **r))
            print(name, seed, f"k-means {t_km:.1f}s, lift {t_lift:.1f}s ({kk} lists)", flush=True)
            _save(rows, "ivf")
    return rows


def pq():
    import faiss

    from experiments.common import load, prefix

    xb, xq, gt = load("sift")
    xt = np.load(prefix("sift", 0) + "-xt.npy")[:65_536]
    M, d = 16, xb.shape[1]
    ds = d // M
    rows = []
    for method in ("kmeans", "lift"):
        index = faiss.IndexPQ(d, M, 8)
        t0 = time.perf_counter()
        if method == "kmeans":
            index.train(xt)
        else:
            cents = np.zeros((M, 256, ds), dtype=np.float32)
            for s in range(M):
                C, _, _, kk = lift_fast(xt[:, s * ds:(s + 1) * ds], 256)
                cents[s, :kk] = C
                cents[s, kk:] = C[-1]
            faiss.copy_array_to_vector(cents.ravel(), index.pq.centroids)
            index.is_trained = True
        secs = time.perf_counter() - t0
        index.add(xb)
        mse = float(((index.pq.decode(index.pq.compute_codes(xb)) - xb) ** 2).sum(1).mean())
        _, I = index.search(xq, 10)
        recall = float(np.mean([len(np.intersect1d(I[i], gt[i])) for i in range(len(xq))]) / 10)
        rows.append(dict(method=method, train_seconds=secs, mse=mse, recall_at_10=recall))
    return _save(rows, "pq")


def cluster():
    from sklearn.cluster import KMeans

    rows = []
    for name in lc.EVAL_SETS:
        X, y = lc.dataset(name)
        X = np.ascontiguousarray(X, dtype=np.float64)
        k = len(np.unique(y))
        t0 = time.perf_counter()
        lab = KMeans(k, n_init=3, random_state=0).fit_predict(X)
        rows.append(dict(data=name, n=len(X), d=X.shape[1], method="kmeans", seconds=time.perf_counter() - t0,
                         ari=lc.scores(y, lab)[0]))
        _, lab, secs, _ = lift_fast(X, k)
        rows.append(dict(data=name, n=len(X), d=X.shape[1], method="lift (HNSW graph)", seconds=secs, ari=lc.scores(y, lab)[0]))
    return _save(rows, "cluster")


# --------------------------------------------------------------------------------------------- part B

def _methods(X, y, k, mask=None):
    """ARI (on the rows in mask) and seconds of every method."""
    from sklearn.cluster import HDBSCAN, KMeans

    mask = np.ones(len(X), bool) if mask is None else mask
    out = []
    X64 = np.ascontiguousarray(X, dtype=np.float64)
    t0 = time.perf_counter()
    D, I = lc.knn_graph(X64)                    # low dimension: the exact graph is cheap
    tg = time.perf_counter() - t0
    t0 = time.perf_counter()
    z = lc.lift(D, I, lc.reference_radius(D), lc.DEFAULTS["T"], lc.DEFAULTS["eta"])
    lab, _ = lc.merge(z, I, k, tie=D.mean(1))
    out.append(("lift", lab, tg + time.perf_counter() - t0))
    t0 = time.perf_counter()
    lab, _ = lc.merge(np.log(D.mean(1) + 1e-300), I, k)
    out.append(("ToMATo, kNN density", lab, tg + time.perf_counter() - t0))
    t0 = time.perf_counter()
    out.append(("kmeans", KMeans(k, n_init=3, random_state=0).fit_predict(X64), time.perf_counter() - t0))
    for name, mcs in (("hdbscan (default)", 5), ("hdbscan (n/2k)", max(5, len(X) // (2 * k)))):
        t0 = time.perf_counter()
        out.append((name, HDBSCAN(min_cluster_size=mcs, copy=True).fit_predict(X64), time.perf_counter() - t0))
    return [dict(method=m, ari=lc.scores(y[mask], lab[mask])[0], nmi=lc.scores(y[mask], lab[mask])[1], seconds=s,
                 clusters=len(np.unique(lab))) for m, lab, s in out]


def embed():
    import umap

    from experiments.lift_tasks import _split_data

    rows = []
    for name in ("mnist", "fashion", "news"):
        Xtr, ytr, Xte, yte = _split_data(name)
        X, y = np.vstack([Xtr, Xte]), np.concatenate([ytr, yte])
        k = len(np.unique(y))
        for dim in (2, 5):
            t0 = time.perf_counter()
            E = umap.UMAP(n_neighbors=15, min_dist=0.0, n_components=dim, random_state=0).fit_transform(X)
            t_umap = time.perf_counter() - t0
            for r in _methods(E, y, k):
                rows.append(dict(data=name, dim=dim, umap_seconds=t_umap, **r))
            print(name, dim, "done", flush=True)
            _save(rows, "embed")
    return rows


def uneven():
    rows = []
    rng = np.random.default_rng(0)
    sizes = (20000, 5000, 1000, 500, 200)
    for d in (2, 5):
        for seed in (0, 1):
            rng = np.random.default_rng(seed)
            means = rng.uniform(-10, 10, size=(len(sizes), d))
            X = np.vstack([means[c] + rng.normal(size=(s, d)) for c, s in enumerate(sizes)])
            y = np.repeat(np.arange(len(sizes)), sizes)
            lo, hi = X.min(0), X.max(0)
            noise = rng.uniform(lo, hi, size=(int(0.1 * len(X)), d))
            X = np.vstack([X, noise])
            y = np.concatenate([y, np.full(len(noise), -1)])
            for r in _methods(X, y, len(sizes), mask=y >= 0):
                rows.append(dict(dim=d, seed=seed, **r))
            _save(rows, "uneven")
    return rows


def shapes():
    from sklearn import datasets as skd

    rows = []
    rng = np.random.default_rng(0)
    for name in ("moons10", "circles10", "spheres3"):
        if name == "moons10":
            X2, y = skd.make_moons(10_000, noise=0.08, random_state=0)
            X = np.hstack([X2, 0.05 * rng.normal(size=(len(X2), 8))])
        elif name == "circles10":
            X2, y = skd.make_circles(10_000, factor=0.5, noise=0.05, random_state=0)
            X = np.hstack([X2, 0.05 * rng.normal(size=(len(X2), 8))])
        else:
            v = rng.normal(size=(10_000, 3))
            v /= np.linalg.norm(v, axis=1, keepdims=True)
            y = rng.integers(0, 2, 10_000)
            X = v * (1.0 + y)[:, None] + 0.1 * rng.normal(size=v.shape)
        for r in _methods(X, y, len(np.unique(y))):
            rows.append(dict(data=name, **r))
        _save(rows, "shapes")
    return rows


def report():
    from experiments.common import cost_at

    pd.set_option("display.width", 250)
    if os.path.exists(OUT["ivf"]):
        v = pd.read_csv(OUT["ivf"])
        ok = True
        for name in ("sift", "glove"):
            g = v[v.dataset == name]
            t = g.groupby("method").train_seconds.mean()
            line = [f"build: k-means {t['kmeans']:.1f}s, lift {t['lift']:.1f}s"]
            for target in (0.90, 0.95):
                c = {m: np.mean([cost_at(h, target) for _, h in g[g.method == m].groupby("seed")]) for m in ("kmeans", "lift")}
                ok &= c["lift"] <= 1.01 * c["kmeans"]
                line.append(f"recall {target}: {c['lift'] / c['kmeans']:.2f}x")
            print(f"ivf {name}: " + "; ".join(line))
        print("ivf criterion:", bool(ok))
    for key in ("pq", "cluster"):
        if os.path.exists(OUT[key]):
            print(pd.read_csv(OUT[key]).round(4).to_string(index=False))
    for key, idx in (("embed", ["data", "dim"]), ("uneven", ["dim", "seed"]), ("shapes", ["data"])):
        if os.path.exists(OUT[key]):
            df = pd.read_csv(OUT[key])
            print(df.pivot_table(index=idx, columns="method", values="ari").round(3).to_string())
            m = df.groupby("method").ari.mean()
            print(f"{key}: mean ARI lift {m['lift']:.3f}, k-means {m['kmeans']:.3f} -> favoured: {m['lift'] >= m['kmeans']}")


if __name__ == "__main__":
    {"ivf": ivf, "pq": pq, "cluster": cluster, "embed": embed, "uneven": uneven, "shapes": shapes,
     "report": report}[sys.argv[1] if len(sys.argv) > 1 else "report"]()
