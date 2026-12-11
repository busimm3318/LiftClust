"""Downhill on a smaller neighbourhood, and how many lifting steps a task needs (the author's direction; pre-registered).

Two findings led here. (1) The shortage of IVF cells is decided before the persistence merge: an element is a floor
only if it is lower than all of its 32 neighbours (and the elements that list it), so small hollows drain into big
basins during the downhill (55 SIFT basins before any merge; section 14). (2) T = 20 lifting steps was chosen on three
development mixtures, but its mean ARI there differs little from other T (0.433-0.480), and the best number of steps
may depend on the task.

Change: the heights are lifted on the m = 32 graph as before, but the downhill and the merge run on the m_d nearest
neighbours only (the first m_d columns of the same graph, symmetrised); the tie-break stays the mean distance to the 32
neighbours. eta = 0.05 throughout. Grid: m_d in {4, 8, 16, 32} x T in {1, 2, 3, 5, 7, 10, 15, 20, 30, 40}; current =
(32, 20).

A label-free choice of T per task ("adaptive", for clustering with k given): after every step t = 1 .. 40, the
persistence diagram on the m_d graph gives the depth of the weakest basin the merge keeps (the k-th) and of the
strongest one it drops (the (k+1)-th); T is the step with the largest ratio of the two, i.e. where the landscape shows
k basins most distinctly (ties to the smaller t; 0 when there are not more than k basins). A first rule, "stop when
the number of floors has not changed for three steps", was dropped before any run: in a smoke test on a 2-D mixture
the floors do not change during the first steps (heights grow in proportion to the first step until their differences
reach the radius), so it stopped at t = 4 everywhere.

Q1 general clustering (k given; exact graph): the 3 development mixtures and the 7 evaluation sets of section 3.
    The configuration (m_d, T) with the largest mean ARI on the development mixtures is chosen; criterion: its mean ARI
    on the evaluation sets is at least the current one's + 0.02.
Q2 does the best T depend on the task: for the chosen m_d, the best fixed T on every evaluation set is reported with
    the set's n, d and k, and the adaptive T per set. Criterion: the adaptive rule's mean ARI on the evaluation sets is
    at least that of the best single fixed T (chosen on the development mixtures) - 0.005, with its T differing across
    the sets.
Q3 IVF (SIFT1M, GloVe-1.2M training samples of section 5, seeds 0 and 1, k = 1024, NN-descent graph, merge to 1,024):
    m_d in {4, 8, 16} x T in {1, 5, 20}, against FAISS k-means (25 iterations) and the current lift (32, 20).
    Criterion (section 5): some configuration has costs at recall 0.90 and 0.95 at most 1.01x k-means's on both data
    sets (means over the seeds). The adaptive rule does not apply (fewer basins than k).
Expected: smaller m_d gives more floors (section 12 changed m for both the heights and the downhill; here the heights
stay smooth). Whether that fills 1,024 IVF cells, and whether the extra basins are real or noise for clustering, is
open; T and eta act together (eta T is the total lift in units of r), so the best T should move with how far the
heights must spread before hollows fill.

    python -m experiments.lift_downhill cluster | ivf | report
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import pandas as pd

from experiments import lift_cluster as lc
from liftclust.core import _near_share, _symmetric, _tomato_tree

RESULTS = os.path.join(os.path.dirname(__file__), "results")
OUT = {t: os.path.join(RESULTS, f"lift_downhill_{t}.csv") for t in ("cluster", "ivf")}
MDS = (4, 8, 16, 32)
TS = (1, 2, 3, 5, 7, 10, 15, 20, 30, 40)
T_MAX = 40


def gap_ratio(z, tie, off, adj, k):
    """Depth of the weakest kept basin / depth of the strongest dropped one, for a merge to k (0 if <= k basins)."""
    basin, _, pers = _tomato_tree(z, np.lexsort((tie, z)), off, adj)
    minima = np.flatnonzero(basin == np.arange(len(z)))
    p = np.sort(pers[minima][np.isfinite(pers[minima])])[::-1]
    n_keep = k - int((~np.isfinite(pers[minima])).sum())
    if n_keep <= 0 or n_keep >= len(p):
        return 0.0, len(minima)
    return float(p[n_keep - 1] / max(p[n_keep], 1e-300)), len(minima)


def lift_path(D, I, r, eta, steps=T_MAX):
    """Heights after every step 1 .. steps on the 32-NN graph (a list; element t - 1 is after step t)."""
    n = len(D)
    D2, r2 = np.ascontiguousarray(D * D), r * r
    I = np.ascontiguousarray(I)
    z = np.zeros(n)
    f = np.empty(n)
    out = []
    for _ in range(steps):
        _near_share(D2, I, z, r2, f)
        z += eta * r * (1.0 - 2.0 * f)
        z -= z.mean()
        out.append(z.copy())
    return out


def cluster(out=OUT["cluster"]):
    rows = []
    for name in lc.DEV_SETS + lc.EVAL_SETS:
        X, y = lc.dataset(name)
        X = np.ascontiguousarray(X, dtype=np.float64)
        k = len(np.unique(y))
        D, I = lc.knn_graph(X)
        r, tie = lc.reference_radius(D), D.mean(1)
        path = lift_path(D, I, r, lc.DEFAULTS["eta"])
        for md in MDS:
            Id = np.ascontiguousarray(I[:, :md])
            off, adj = _symmetric(Id)
            g = [gap_ratio(z, tie, off, adj, k) for z in path]
            t_ad = int(np.argmax([q[0] for q in g])) + 1
            for T in TS + ("adaptive",):
                Tn = t_ad if T == "adaptive" else T
                labels, reps = lc.merge(path[Tn - 1], Id, k, tie=tie)
                a, nmi = lc.scores(y, labels)
                rows.append(dict(data=name, n=len(X), d=X.shape[1], k=k, md=md, T=str(T), steps=Tn, floors=g[Tn - 1][1],
                                 gap=g[Tn - 1][0], clusters=len(reps), ari=a, nmi=nmi,
                                 largest=float(np.bincount(labels).max() / len(labels))))
            print(name, f"m_d {md:2d}: adaptive T {t_ad}, floors {g[0][1]} -> {g[19][1]} (T 20); ARI",
                  {r_["T"]: round(r_["ari"], 3) for r_ in rows if r_["data"] == name and r_["md"] == md}, flush=True)
        pd.DataFrame(rows).to_csv(out, index=False)
    return rows


CONFIGS = [(md, T) for md in (4, 8, 16) for T in (1, 5, 20)] + [(32, 20)]


def _label(md, T):
    return "lift (current)" if md == 32 else f"lift m_d={md}, T={T}"


def ivf(out=OUT["ivf"], datasets=("sift", "glove")):
    """Resumable: (dataset, seed, method) rows already in `out` are kept and not run again (the first run was stopped
    by the 2-hour limit of a background job after the SIFT seeds and 7 GloVe seed-0 methods)."""
    import faiss

    from experiments.common import evaluate, load, prefix

    X = np.random.default_rng(0).normal(size=(3000, 8))
    lc.lift_cluster(X, 5, graph=lc.knn_graph(X, method="nndescent"))
    old = pd.read_csv(out) if os.path.exists(out) else None
    done = set(zip(old.dataset, old.seed, old.method)) if old is not None else set()
    rows = old.to_dict("records") if old is not None else []
    for name in datasets:
        xb, xq, gt = load(name)
        for seed in (0, 1):
            todo = [c for c in CONFIGS if (name, seed, _label(*c)) not in done]
            if not todo and (name, seed, "kmeans") in done:
                continue
            p = prefix(name, seed)
            xt, C0 = np.load(p + "-xt.npy"), np.load(p + "-C0.npy").astype(np.float32)
            built = {}
            if (name, seed, "kmeans") not in done:
                t0 = time.perf_counter()
                km = faiss.Kmeans(xt.shape[1], 1024, niter=25, seed=seed, max_points_per_centroid=10 ** 9,
                                  verbose=False)
                km.train(xt, init_centroids=C0)
                built["kmeans"] = (km.centroids, time.perf_counter() - t0, {})
            if todo:
                t0 = time.perf_counter()
                X64 = np.ascontiguousarray(xt, dtype=np.float64)
                D, I = lc.knn_graph(X64, method="nndescent")
                t_graph = time.perf_counter() - t0
                r, tie = lc.reference_radius(D), D.mean(1)
                t1 = time.perf_counter()
                path = lift_path(D, I, r, lc.DEFAULTS["eta"], steps=20)
                t_step = (time.perf_counter() - t1) / 20
            for md, T in todo:
                Id = np.ascontiguousarray(I[:, :md])
                t2 = time.perf_counter()
                labels, reps = lc.merge(path[T - 1], Id, 1024, tie=tie)
                kk = labels.max() + 1
                C = np.zeros((kk, X64.shape[1]))
                np.add.at(C, labels, X64)
                C = (C / np.bincount(labels, minlength=kk)[:, None]).astype(np.float32)
                secs = t_graph + t_step * T + time.perf_counter() - t2        # graph, T lifting steps, merge, means
                label = _label(md, T)
                built[label] = (C, secs, dict(md=md, steps=T, largest=float(np.bincount(labels).max() / len(labels))))
            for method, (C, secs, info) in built.items():
                for row in evaluate(xb, xq, gt, np.ascontiguousarray(C, dtype=np.float32)):
                    rows.append(dict(dataset=name, seed=seed, method=method, train_seconds=secs, lists=len(C), **info,
                                     **row))
                print(name, seed, f"{method:22s} {secs:6.1f}s, {len(C)} lists {info}", flush=True)
                pd.DataFrame(rows).to_csv(out, index=False)
    return rows


def report():
    from experiments.common import cost_at

    pd.set_option("display.width", 250)
    if os.path.exists(OUT["cluster"]):
        df = pd.read_csv(OUT["cluster"])
        df["T"] = df["T"].astype(str)
        cols = [str(t) for t in TS] + ["adaptive"]
        dev = df[df.data.isin(lc.DEV_SETS)].groupby(["md", "T"]).ari.mean()
        ev = df[df.data.isin(lc.EVAL_SETS)].groupby(["md", "T"]).ari.mean()
        print("mean ARI, development mixtures")
        print(dev.unstack()[cols].round(3).to_string())
        print("mean ARI, evaluation sets")
        print(ev.unstack()[cols].round(3).to_string())
        md, T = dev.idxmax()
        cur = ev.loc[(32, "20")]
        print(f"Q1: chosen on development (m_d {md}, T {T}): evaluation {ev.loc[(md, T)]:.3f} vs current {cur:.3f} "
              f"-> {ev.loc[(md, T)] >= cur + 0.02}")
        e = df[df.data.isin(lc.EVAL_SETS) & (df.md == md)]
        fixed = e[e["T"] != "adaptive"]
        best = fixed.loc[fixed.groupby("data").ari.idxmax(), ["data", "n", "d", "k", "T", "ari"]]
        ad = e[e["T"] == "adaptive"].set_index("data")[["steps", "ari"]].rename(columns={"steps": "T adaptive",
                                                                                      "ari": "ari adaptive"})
        print(best.set_index("data").rename(columns={"T": "best T", "ari": "ari best T"}).join(ad).round(3).to_string())
        T_dev = dev.loc[md].drop("adaptive").idxmax()
        a_mean, f_mean = ev.loc[(md, "adaptive")], ev.loc[(md, T_dev)]
        print(f"Q2: adaptive {a_mean:.3f} vs best fixed T on development ({T_dev}) {f_mean:.3f}; adaptive T per set "
              f"{ad['T adaptive'].tolist()} -> {a_mean >= f_mean - 0.005 and ad['T adaptive'].nunique() > 1}")
    if os.path.exists(OUT["ivf"]):
        v = pd.read_csv(OUT["ivf"])
        res = []
        for (name, m), g in v.groupby(["dataset", "method"]):
            c = [np.mean([cost_at(h, t) for _, h in g.groupby("seed")]) for t in (0.90, 0.95)]
            first = g.groupby("seed").first()
            res.append(dict(dataset=name, method=m, build=first.train_seconds.mean(), lists=first.lists.mean(),
                            largest=first.largest.mean() if "largest" in first else np.nan, cost90=c[0], cost95=c[1]))
        r = pd.DataFrame(res).set_index(["dataset", "method"])
        ds = r.index.get_level_values("dataset")
        r["x kmeans 0.90"] = r.cost90.values / r.cost90.xs("kmeans", level="method").reindex(ds).values
        r["x kmeans 0.95"] = r.cost95.values / r.cost95.xs("kmeans", level="method").reindex(ds).values
        print(r.round(3).to_string())
        ok = [m for m in r.xs("sift", level="dataset").index if m not in ("kmeans",) and
              all(r.loc[(n, m), "x kmeans 0.90"] <= 1.01 and r.loc[(n, m), "x kmeans 0.95"] <= 1.01 for n in ("sift", "glove"))]
        print(f"Q3: configurations meeting the IVF criterion: {ok}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "report"
    if cmd == "ivf" and len(sys.argv) > 2:
        ivf(datasets=tuple(sys.argv[2:]))
    else:
        {"cluster": cluster, "ivf": ivf, "report": report}[cmd]()
