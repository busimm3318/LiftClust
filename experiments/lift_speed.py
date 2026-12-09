"""Speed of lift clustering after the engine work.

Changes to the code (what it computes is unchanged; checked bit for bit against the previous code on the four
synthetic streams of section 9: neighbour lists, distances, heights and labels at every batch)
    symmetrisation   each element's sorted own list is merged with the list of elements pointing at it (sorted by
                     construction) instead of sorting every combined list (2.4x at 5,000 points, 1.8x at 100,000)
    LiftStream       the self-exclusion of the neighbour search and the new points' starting heights are vectorised
                     (numba, summing in numpy's pairwise order) instead of a Python loop per point
New options (exact neighbours, but distances in float64, so results can differ from the FAISS engine in the last
bits and in the order of ties)
    knn_graph(method="kdtree"), LiftStream(engine="kdtree")   scipy's cKDTree on all threads, for low dimensions

Measured (same process, 4 threads, methods one after the other on the same data; compiled kernels warmed up on a
small slice first)
    ivf      the SIFT1M and GloVe-1.2M training samples (262,144 vectors, seeds 0 and 1), k = 1024: FAISS k-means
             (25 iterations, from the shared initial centroids) against lift on the NN-descent graph; build time
             from the raw vectors to the centers, number of lists, vectors scanned per query at recall 0.90 and
             0.95. The search-cost verdict of section 5 is not revisited.
    stream   the three streams of section 9 with k_t as there. lift-inc and lift-recompute on the FAISS engine of
             section 9 (labels identical to section 9, checked against its ARIs; so ARI, churn and detection are
             unchanged) and both again on the kdtree engine; update time per batch. Criterion (i) of section 9
             (lift-inc at most 0.5x lift-recompute) is re-checked for information. The section-9 verdict cannot
             change: synth-5d was the only stream that failed on time alone, so at most 1 of 3 streams can pass
             (2 needed).
    cluster  the seven sets of section 3 with the true k: lift on the exact, kdtree (d <= 8), HNSW and NN-descent
             graphs, time and ARI, against scikit-learn k-means (3 starts).

    python -m experiments.lift_speed ivf | stream | cluster | report
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import pandas as pd

from experiments import lift_cluster as lc

RESULTS = os.path.join(os.path.dirname(__file__), "results")
OUT = {t: os.path.join(RESULTS, f"lift_speed_{t}.csv") for t in ("ivf", "stream", "cluster")}


def _save(rows, key):
    df = pd.DataFrame(rows)
    df.to_csv(OUT[key], index=False)
    return df


def _warmup():
    """Load the compiled kernels (numba caches, pynndescent's first-call compilation) on a small slice."""
    X = np.random.default_rng(0).normal(size=(3000, 8))
    for method in ("exact", "kdtree", "hnsw", "nndescent"):
        lc.lift_cluster(X, 5, graph=lc.knn_graph(X, method=method))


def _centers(X, labels):
    from scipy.sparse import csr_matrix

    kk = labels.max() + 1
    A = csr_matrix((np.ones(len(labels)), (labels, np.arange(len(labels)))), shape=(kk, len(labels)))
    return np.asarray(A @ X) / np.bincount(labels, minlength=kk)[:, None], kk


# --------------------------------------------------------------------------------------------- ivf

def ivf():
    import faiss

    from experiments.common import evaluate, load, prefix

    _warmup()
    rows = []
    for name in ("sift", "glove"):
        xb, xq, gt = load(name)
        for seed in (0, 1):
            p = prefix(name, seed)
            xt = np.load(p + "-xt.npy")
            C0 = np.load(p + "-C0.npy").astype(np.float32)
            km = faiss.Kmeans(xt.shape[1], 1024, niter=25, seed=seed, max_points_per_centroid=10 ** 9, verbose=False)
            t0 = time.perf_counter()
            km.train(xt, init_centroids=C0)
            t_km = time.perf_counter() - t0
            t0 = time.perf_counter()
            X64 = np.ascontiguousarray(xt, dtype=np.float64)
            D, I = lc.knn_graph(X64, method="nndescent")
            t_graph = time.perf_counter() - t0
            labels, _, _ = lc.lift_cluster(X64, 1024, graph=(D, I))
            C, kk = _centers(X64, labels)
            t_lift = time.perf_counter() - t0
            for method, cent, secs, lists, tg in (("kmeans", km.centroids, t_km, 1024, np.nan),
                                                  ("lift (NN-descent)", C.astype(np.float32), t_lift, kk, t_graph)):
                for r in evaluate(xb, xq, gt, cent):
                    rows.append(dict(dataset=name, seed=seed, method=method, train_seconds=secs, graph_seconds=tg,
                                     lists=lists, **r))
            print(name, seed, f"k-means {t_km:.1f}s | lift {t_lift:.1f}s (graph {t_graph:.1f}s), {kk} lists", flush=True)
            _save(rows, "ivf")
    return rows


# --------------------------------------------------------------------------------------------- stream

def stream():
    from experiments import lift_stream as ls
    from liftclust.stream import LiftStream

    _warmup()
    ref = pd.read_csv(ls.OUT)
    rows = []
    streams = [(f"synth-{d}d-s{s}", ls.synth(d, s)) for d in (2, 5) for s in (0, 1)] + [("mnist-umap5", ls.mnist_stream())]
    for name, (batches, emerging, window) in streams:
        for engine, method in (("faiss", "exact"), ("kdtree", "kdtree")):
            inc = LiftStream(engine=engine)
            for t in range(len(batches)):
                lo = 0 if window is None else max(0, t - window + 1)
                Xw = np.vstack([b[0] for b in batches[lo:t + 1]])
                yw = np.concatenate([b[1] for b in batches[lo:t + 1]])
                k = len(np.unique(yw[yw >= 0]))
                sel = yw >= 0
                t0 = time.perf_counter()
                p_inc = inc.update(batches[t][0], t, k, expire_before=lo)
                s_inc = time.perf_counter() - t0
                t0 = time.perf_counter()
                p_rec = ls.lift_recompute(Xw, k, method=method)
                s_rec = time.perf_counter() - t0
                for m_, p_, s_ in (("lift-inc", p_inc, s_inc), ("lift-recompute", p_rec, s_rec)):
                    rows.append(dict(stream=name, engine=engine, batch=t, method=m_, n=len(Xw), seconds=s_,
                                     ari=lc.scores(yw[sel], p_[sel])[0]))
            df = pd.DataFrame(rows)
            g = df[(df.stream == name) & (df.engine == engine)].groupby("method")[["seconds", "ari"]].mean()
            print(name, engine, g.round(4).to_dict(), flush=True)
            _save(rows, "stream")
    df = pd.DataFrame(rows)
    chk = df[df.engine == "faiss"].merge(ref[["stream", "batch", "method", "ari"]], on=["stream", "batch", "method"],
                                         suffixes=("", "_s9"))
    print("FAISS engine: largest |ARI - section 9 ARI| over", len(chk), "batches:", float((chk.ari - chk.ari_s9).abs().max()))
    return df


# --------------------------------------------------------------------------------------------- cluster

def cluster():
    from sklearn.cluster import KMeans

    _warmup()
    rows = []
    for name in lc.EVAL_SETS:
        X, y = lc.dataset(name)
        X = np.ascontiguousarray(X, dtype=np.float64)
        n, d, k = len(X), X.shape[1], len(np.unique(y))
        t0 = time.perf_counter()
        labels = KMeans(k, n_init=3, random_state=0).fit_predict(X)
        rows.append(dict(data=name, n=n, d=d, method="kmeans", seconds=time.perf_counter() - t0, ari=lc.scores(y, labels)[0]))
        for method in ("exact", "kdtree", "hnsw", "nndescent"):
            if method == "kdtree" and d > 8:
                continue
            t0 = time.perf_counter()
            graph = lc.knn_graph(X, method=method)
            tg = time.perf_counter() - t0
            labels, reps, _ = lc.lift_cluster(X, k, graph=graph)
            rows.append(dict(data=name, n=n, d=d, method=f"lift ({method})", seconds=time.perf_counter() - t0,
                             graph_seconds=tg, clusters=len(reps), ari=lc.scores(y, labels)[0]))
        print(pd.DataFrame(rows[-5:]).round(3).to_string(index=False), flush=True)
        _save(rows, "cluster")
    return rows


# --------------------------------------------------------------------------------------------- report

def report():
    from experiments.common import cost_at

    pd.set_option("display.width", 250)
    if os.path.exists(OUT["ivf"]):
        v = pd.read_csv(OUT["ivf"])
        for name in ("sift", "glove"):
            g = v[v.dataset == name]
            t = g.groupby("method")[["train_seconds", "graph_seconds", "lists"]].mean()
            c = {m: [np.mean([cost_at(h, target) for _, h in g[g.method == m].groupby("seed")]) for target in (0.90, 0.95)]
                 for m in t.index}
            print(f"ivf {name}:", "; ".join(f"{m}: build {t.loc[m, 'train_seconds']:.1f}s, {t.loc[m, 'lists']:.0f} lists, "
                                            f"cost {c[m][0]:,.0f} / {c[m][1]:,.0f}" for m in t.index))
    if os.path.exists(OUT["stream"]):
        s = pd.read_csv(OUT["stream"])
        s["family"] = s.stream.str.replace(r"-s\d$", "", regex=True)
        g = s.groupby(["family", "engine", "method"])[["seconds", "ari"]].mean().unstack("method")
        g[("ratio", "inc / recompute")] = g[("seconds", "lift-inc")] / g[("seconds", "lift-recompute")]
        print(g.round(4).to_string())
        print("criterion (i), lift-inc <= 0.5 x lift-recompute:",
              (g[("ratio", "inc / recompute")] <= 0.5).to_dict())
    if os.path.exists(OUT["cluster"]):
        c = pd.read_csv(OUT["cluster"])
        print(c.pivot_table(index="data", columns="method", values="seconds").round(3).to_string())
        print(c.pivot_table(index="data", columns="method", values="ari").round(3).to_string())


if __name__ == "__main__":
    {"ivf": ivf, "stream": stream, "cluster": cluster, "report": report}[sys.argv[1] if len(sys.argv) > 1 else "report"]()
