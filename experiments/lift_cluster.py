"""Lift clustering: give every element a height, push it up when its neighbours are far and down when they
are near, and let the elements run downhill to the lowest points (the author's idea, developed).

The idea (author): add one axis to the data (n dimensions -> n + 1). For every pair of elements, if their
distance in the lifted space is above a reference r, push up; below r, push down. Dense regions sink,
sparse regions rise, and the lowest (locally convex) points become the representatives.

Algorithm
    1. neighbour graph   the m nearest neighbours of every element (FAISS, exact; m = 32). A pair closer
                         than r in the lifted space is closer than r in the plane too, so as long as fewer
                         than m elements lie within r the graph sees every "near" pair: O(n m) per step
                         instead of the O(n^2) of all pairs
    2. reference r       the median distance to the (m/2)-th neighbour (scale-free: the radius that holds
                         half of the neighbour list of a typical element)
    3. lifting           z = 0; for T steps: near_i = #{j in N(i): |x_i - x_j|^2 + (z_i - z_j)^2 < r^2};
                         z_i += eta r (far_i - near_i) / m  (far_i = m - near_i); z centred.
                         Step 1 ranks the elements by local density (z ~ -density); later steps stop counting
                         neighbours at a different height as near, which fills small hollows and deepens
                         the main basins
    4. downhill + merge  elements are taken from the lowest up (ToMATo, Chazal et al. 2013, on the
                         symmetrised graph): an element with no lower neighbour starts a basin (a
                         representative); otherwise it joins the basin of its lowest neighbour, and two
                         basins meeting at it merge when the higher one is less persistent (its depth
                         below this saddle) than tau. With k given, tau keeps exactly the k most persistent
                         basins; without k, tau is set at the largest gap of the persistence diagram

    lift_cluster(X, k=None, m=32, eta=..., T=...) -> labels, representatives (element indices), heights

Development (design choices) on three data sets only; eta in {0.05, 0.1, 0.25} and T in {1, 5, 10, 20, 40}
are fixed to the pair with the largest mean ARI over them with k given (ties to the smaller T): 2-D mixtures of 6 components, well apart (sep 6)
and overlapping (sep 3), and an 8-D mixture of 20 components (10^4 elements). Evaluation with the
defaults fixed, on data not used for the choices: scikit-learn's shape benchmarks (two moons, two
circles, anisotropic blobs, blobs of unequal spread), an 8-D mixture of 10^5 elements, the 8x8 digits
(1797 x 64), MNIST (70000, PCA to 50 dimensions); against k-means (k-means++, 3 starts), HDBSCAN
(min_cluster_size n / (2k)), agglomerative Ward on the same neighbour graph (n <= 20000), mean shift
(n <= 20000), the lifting without its iterations (T = 1: ball-count density + the same merge) and ToMATo
with a continuous kNN density (log mean distance to the m neighbours) + the same merge, all given the true
k where they take one; ARI and NMI against the
true classes, and wall time.

Amendments: (1) after the first evaluation pass reached the 8-D mixture, the merge was found to return more
than k clusters when many minima tie in persistence (the lifted heights move in equal increments); it now
builds the merge tree once and keeps exactly the k - 1 most persistent minima besides the deepest, with equal
heights ordered by the mean neighbour distance, and the development grid was re-run with it. (2) HDBSCAN with
scikit-learn's default min_cluster_size (5) was added after min_cluster_size n / (2k) put both shape sets in
one cluster.

    python -m experiments.lift_cluster develop      # choose m-independent eta, T on the development data
    python -m experiments.lift_cluster evaluate     # -> results/lift_cluster.csv
    python -m experiments.lift_cluster scaling      # time against n (8-D mixtures, 10^4 .. 10^6)
    python -m experiments.lift_cluster figure
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import pandas as pd
from numba import njit, prange

RESULTS = os.path.join(os.path.dirname(__file__), "results")
OUT = os.path.join(RESULTS, "lift_cluster.csv")
DEV = os.path.join(RESULTS, "lift_cluster_dev.csv")
DATA = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
M = 32
# fixed after develop(); None until then
DEFAULTS = dict(eta=0.05, T=20)               # develop() after the merge fix: largest mean ARI with k given (0.480)


# --------------------------------------------------------------------------------------------- algorithm

def knn_graph(X, m=M, method="exact"):
    """(distances, indices) of the m nearest neighbours of every element, itself excluded.

    method "exact": FAISS IndexFlatL2 (all pairs, O(n^2 d)); "hnsw": FAISS IndexHNSWFlat (M = 32,
    efConstruction 80, efSearch 128), the approximate search graph-based clustering uses at scale;
    "nndescent": pynndescent's NN-descent, which builds the graph directly (0.988 neighbour recall, 6 s against
    HNSW's 28 s on the 262k SIFT sample)."""
    import faiss

    X32 = np.ascontiguousarray(X, dtype=np.float32)
    if method == "nndescent":                       # NN-descent (pynndescent): builds the kNN graph directly
        from pynndescent import NNDescent

        I, D = NNDescent(X32, n_neighbors=m + 1, random_state=0, n_jobs=-1).neighbor_graph
        return D[:, 1:].astype(np.float64), I[:, 1:].astype(np.int64)
    if method == "hnsw":
        index = faiss.IndexHNSWFlat(X32.shape[1], 32)
        index.hnsw.efConstruction = 80
        index.add(X32)
        index.hnsw.efSearch = 128
    else:
        index = faiss.IndexFlatL2(X32.shape[1])
        index.add(X32)
    D, I = index.search(X32, m + 1)
    self_first = I[:, 0] == np.arange(len(X32))
    D = np.where(self_first[:, None], D[:, 1:], D[:, :-1])
    I = np.where(self_first[:, None], I[:, 1:], I[:, :-1])
    return np.sqrt(np.maximum(D, 0)).astype(np.float64), I.astype(np.int64)


def reference_radius(D):
    """Median distance to the (m/2)-th neighbour."""
    return float(np.median(D[:, D.shape[1] // 2 - 1]))


@njit(cache=True, parallel=True)
def _near_share(D2, I, z, r2, out):
    n, m = D2.shape
    for i in prange(n):
        c = 0
        for j in range(m):
            dz = z[i] - z[I[i, j]]
            if D2[i, j] + dz * dz < r2:
                c += 1
        out[i] = c / m


def lift(D, I, r, T, eta, beta=0.0):
    """Heights after T lifting steps on the neighbour graph.

    The descent of an element grows with the share f of its neighbours that are near in the lifted space:
    linearly (beta = 0: z += eta r (1 - 2 f), the rule above) or exponentially (beta > 0: f is replaced by
    (exp(beta f) - 1) / (exp(beta) - 1), so dense elements sink disproportionately; the author's variant)."""
    n, m = D.shape
    D2, r2 = np.ascontiguousarray(D * D), r * r
    I = np.ascontiguousarray(I)
    z = np.zeros(n)
    f = np.empty(n)
    for _ in range(T):
        _near_share(D2, I, z, r2, f)
        if beta > 0:
            f = np.expm1(beta * f) / np.expm1(beta)
        z += eta * r * (1.0 - 2.0 * f)
        z -= z.mean()
    return z


def n_minima(z, I, tie):
    """Number of basins (local minima on the symmetrised graph) before any merge."""
    order = np.lexsort((tie, z))
    off, adj = _symmetric(I)
    basin, _, _ = _tomato_tree(z, order, off, adj)
    return int((basin == np.arange(len(z))).sum())


@njit(cache=True)
def _find(parent, a):
    root = a
    while parent[root] != root:
        root = parent[root]
    while parent[a] != root:
        nxt = parent[a]
        parent[a] = root
        a = nxt
    return root


@njit(cache=True)
def _tomato_tree(z, order, off, adj):
    """ToMATo's merge tree on heights z (minima = modes), elements taken from the lowest up.

    Returns basin (the local minimum each element runs down to: the basin of its lowest already-processed
    neighbour), up (for a merged minimum, the minimum of the set it joined) and pers (the depth of a merged
    minimum below the saddle where it joined; inf for minima never merged).
    """
    n = len(z)
    parent = np.full(n, -1, dtype=np.int64)
    basin = np.full(n, -1, dtype=np.int64)
    up = np.full(n, -1, dtype=np.int64)
    pers = np.full(n, np.inf)
    for v in order:
        best = -1
        for e in range(off[v], off[v + 1]):
            u = adj[e]
            if parent[u] >= 0 and (best < 0 or z[u] < z[best]):
                best = u
        if best < 0:
            parent[v] = v
            basin[v] = v
            continue
        basin[v] = basin[best]
        ri = _find(parent, best)
        parent[v] = ri
        for e in range(off[v], off[v + 1]):
            u = adj[e]
            if parent[u] < 0:
                continue
            ru = _find(parent, u)
            ri = _find(parent, ri)
            if ru == ri:
                continue
            hi, lo = (ru, ri) if z[ru] > z[ri] else (ri, ru)
            parent[hi] = lo
            up[hi] = lo
            pers[hi] = z[v] - z[hi]
    return basin, up, pers


@njit(cache=True)
def _symmetric_nb(I):
    n, m = I.shape
    deg = np.zeros(n + 1, dtype=np.int64)
    for i in range(n):
        for j in range(m):
            deg[i + 1] += 1
            deg[I[i, j] + 1] += 1
    off = np.cumsum(deg)
    pos = off[:-1].copy()
    adj = np.empty(off[-1], dtype=np.int64)
    for i in range(n):
        for j in range(m):
            u = I[i, j]
            adj[pos[i]] = u
            pos[i] += 1
            adj[pos[u]] = i
            pos[u] += 1
    # sort every list and drop repeated edges (the same lists, in the same order, as np.unique gave)
    off2 = np.zeros(n + 1, dtype=np.int64)
    for i in range(n):
        seg = np.sort(adj[off[i]:off[i + 1]])
        w = 0
        for t in range(len(seg)):
            if t == 0 or seg[t] != seg[t - 1]:
                adj[off[i] + w] = seg[t]
                w += 1
        off2[i + 1] = w
    off2 = np.cumsum(off2)
    out = np.empty(off2[-1], dtype=np.int64)
    for i in range(n):
        out[off2[i]:off2[i + 1]] = adj[off[i]:off[i] + off2[i + 1] - off2[i]]
    return off2, out


def _symmetric(I):
    """CSR adjacency of the symmetrised neighbour graph, each list sorted and without repeats (O(n m log m))."""
    return _symmetric_nb(np.ascontiguousarray(I, dtype=np.int64))


def merge(z, I, k=None, tie=None):
    """Basins of z on the neighbour graph, merged by persistence: exactly k clusters (the k - 1 most persistent
    minima besides the deepest), or, without k, the minima above the largest gap of the persistence diagram.
    Equal heights are taken in the order of ``tie`` (smaller first; the mean neighbour distance by default)."""
    tie = np.zeros(len(z)) if tie is None else tie
    order = np.lexsort((tie, z))
    off, adj = _symmetric(I)
    basin, up, pers = _tomato_tree(z, order, off, adj)
    minima = np.flatnonzero(basin == np.arange(len(z)))
    merged = minima[np.isfinite(pers[minima])]
    p = pers[merged]
    rank = merged[np.lexsort((z[merged], -p))]          # most persistent first, ties to the deeper minimum
    if k is None:
        ps = np.sort(p)[::-1]
        n_keep = int(np.argmax(ps[:-1] - ps[1:])) + 1 if len(ps) > 1 else len(ps)
    else:
        n_keep = max(k - int((~np.isfinite(pers[minima])).sum()), 0)
    keep = np.zeros(len(z), dtype=bool)
    keep[minima[~np.isfinite(pers[minima])]] = True
    keep[rank[:n_keep]] = True
    top = minima.copy()                                 # the surviving minimum each minimum ends up in
    lookup = np.full(len(z), -1, dtype=np.int64)
    lookup[minima] = np.arange(len(minima))
    for i, mnm in enumerate(minima):
        r = mnm
        while not keep[r]:
            r = up[r]
        top[i] = r
    roots = top[lookup[basin]]
    reps, labels = np.unique(roots, return_inverse=True)
    return labels, reps


def lift_cluster(X, k=None, m=M, eta=None, T=None, graph=None, beta=0.0):
    eta = DEFAULTS["eta"] if eta is None else eta
    T = DEFAULTS["T"] if T is None else T
    D, I = graph if graph is not None else knn_graph(X, m)
    r = reference_radius(D)
    z = lift(D, I, r, T, eta, beta)
    labels, reps = merge(z, I, k, tie=D.mean(1))
    return labels, reps, z


# --------------------------------------------------------------------------------------------- data

def dataset(name):
    from sklearn import datasets as skd
    from kmeans_accel import datasets

    if name.startswith("gmm"):                                  # gmm-n-d-k-sep-seed
        _, n, d, k, sep, seed = name.split("-")
        X, y, _ = datasets.gmm(int(n), int(d), int(k), sep=float(sep), seed=int(seed))
        return X, y
    if name == "moons":
        return skd.make_moons(10_000, noise=0.08, random_state=0)
    if name == "circles":
        return skd.make_circles(10_000, factor=0.5, noise=0.05, random_state=0)
    if name == "aniso":
        X, y = skd.make_blobs(10_000, centers=3, random_state=170)
        return X @ np.array([[0.6, -0.6], [-0.4, 0.8]]), y
    if name == "varied":
        return skd.make_blobs(10_000, centers=3, cluster_std=[1.0, 2.5, 0.5], random_state=170)
    if name == "digits":
        d = skd.load_digits()
        return d.data.astype(np.float64), d.target
    if name == "mnist50":
        from sklearn.decomposition import PCA

        m = skd.fetch_openml("mnist_784", version=1, data_home=os.path.join(DATA, "sklearn"), as_frame=False,
                             parser="liac-arff")
        X = PCA(50, random_state=0).fit_transform(m.data.astype(np.float64) / 255.0)
        return X, m.target.astype(int)
    raise ValueError(name)


DEV_SETS = ("gmm-4000-2-6-6.0-1", "gmm-4000-2-6-3.0-1", "gmm-10000-8-20-1.5-3")
EVAL_SETS = ("moons", "circles", "aniso", "varied", "gmm-100000-8-20-1.5-5", "digits", "mnist50")


# --------------------------------------------------------------------------------------------- baselines

def baseline(method, X, k, graph):
    from sklearn import cluster

    n = len(X)
    if method == "kmeans":
        return cluster.KMeans(k, n_init=3, random_state=0).fit_predict(X)
    if method == "hdbscan":
        return cluster.HDBSCAN(min_cluster_size=max(5, n // (2 * k))).fit_predict(X)
    if method == "hdbscan (default)":
        return cluster.HDBSCAN().fit_predict(X)
    if method == "ward":
        from scipy.sparse import csr_matrix

        D, I = graph
        conn = csr_matrix((np.ones(I.size), (np.repeat(np.arange(n), I.shape[1]), I.ravel())), shape=(n, n))
        return cluster.AgglomerativeClustering(k, linkage="ward", connectivity=conn).fit_predict(X)
    if method == "meanshift":
        bw = cluster.estimate_bandwidth(X, quantile=0.1, n_samples=min(n, 3000), random_state=0)
        try:
            return cluster.MeanShift(bandwidth=bw, bin_seeding=True).fit_predict(X)
        except ValueError:                              # no point near a binned seed: seed at every element
            return cluster.MeanShift(bandwidth=bw).fit_predict(X)
    raise ValueError(method)


def scores(y, labels):
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

    return float(adjusted_rand_score(y, labels)), float(normalized_mutual_info_score(y, labels))


# --------------------------------------------------------------------------------------------- experiments

DEV_GRID = [(eta, T) for eta in (0.05, 0.1, 0.25) for T in (1, 5, 10, 20, 40)]


def develop(out=DEV):
    rows = []
    for name in DEV_SETS:
        X, y = dataset(name)
        k = len(np.unique(y))
        graph = knn_graph(X)
        r = reference_radius(graph[0])
        for eta, T in DEV_GRID:
            for kk in (k, None):
                labels, reps, _ = lift_cluster(X, kk, eta=eta, T=T, graph=graph)
                a, nmi = scores(y, labels)
                rows.append(dict(data=name, eta=eta, T=T, k_given=kk is not None, clusters=len(reps), ari=a, nmi=nmi, r=r))
        print(name, "done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    g = df[df.k_given].groupby(["eta", "T"]).ari.agg(["mean", "min"])
    print(df.pivot_table(index=["eta", "T"], columns=["data", "k_given"], values="ari").round(3).to_string())
    print(g.sort_values("mean", ascending=False).round(3).head(8).to_string())
    return df


def evaluate(out=OUT, sets=EVAL_SETS):
    if DEFAULTS["eta"] is None:
        raise SystemExit("fix DEFAULTS from develop() first")
    old = pd.read_csv(out) if os.path.exists(out) else None
    done = set(old.data) if old is not None else set()
    for name in sets:
        if name in done:
            continue
        X, y = dataset(name)
        X = np.ascontiguousarray(X, dtype=np.float64)
        n, k = len(X), len(np.unique(y))
        t0 = time.perf_counter()
        graph = knn_graph(X)
        t_graph = time.perf_counter() - t0
        rows = []
        runs = [("lift", dict()), ("lift, no k", dict(k=None)), ("lift T=1 (density + merge)", dict(T=1))]
        for label, kw in runs:
            t0 = time.perf_counter()
            labels, reps, _ = lift_cluster(X, kw.get("k", k), T=kw.get("T"), graph=graph)
            secs = time.perf_counter() - t0 + t_graph
            a, nmi = scores(y, labels)
            rows.append(dict(data=name, n=n, d=X.shape[1], k=k, method=label, clusters=len(reps), ari=a, nmi=nmi, seconds=secs))
        # ToMATo with a continuous density (log mean distance to the m neighbours) and the same merge: what the
        # lifting iterations add beyond a smooth density estimate
        t0 = time.perf_counter()
        labels, reps = merge(np.log(graph[0].mean(1) + 1e-300), graph[1], k)
        a, nmi = scores(y, labels)
        rows.append(dict(data=name, n=n, d=X.shape[1], k=k, method="ToMATo, kNN density", clusters=len(reps), ari=a,
                         nmi=nmi, seconds=time.perf_counter() - t0 + t_graph))
        for method in ("kmeans", "hdbscan", "hdbscan (default)", "ward", "meanshift"):
            if method in ("ward", "meanshift") and n > 20_000:
                continue
            t0 = time.perf_counter()
            labels = baseline(method, X, k, graph)
            secs = time.perf_counter() - t0 + (t_graph if method == "ward" else 0.0)
            a, nmi = scores(y, labels)
            rows.append(dict(data=name, n=n, d=X.shape[1], k=k, method=method, clusters=len(np.unique(labels)), ari=a,
                             nmi=nmi, seconds=secs))
        df = pd.DataFrame(rows)
        old = df if old is None else pd.concat([old, df], ignore_index=True)
        old.to_csv(out, index=False)
        print(df.round(3).to_string(index=False), flush=True)
    return old


def scaling(ns=(10_000, 100_000, 1_000_000), out=os.path.join(RESULTS, "lift_cluster_scaling.csv")):
    rows = []
    for n in ns:
        X, y = dataset(f"gmm-{n}-8-20-1.5-7")
        X = np.ascontiguousarray(X, dtype=np.float64)
        t0 = time.perf_counter()
        graph = knn_graph(X)
        tg = time.perf_counter() - t0
        t0 = time.perf_counter()
        labels, reps, _ = lift_cluster(X, 20, graph=graph)
        tl = time.perf_counter() - t0
        rows.append(dict(n=n, method="lift (graph + lifting + merge)", seconds=tg + tl, graph_seconds=tg,
                         ari=scores(y, labels)[0]))
        t0 = time.perf_counter()
        labels = baseline("kmeans", X, 20, None)
        rows.append(dict(n=n, method="kmeans", seconds=time.perf_counter() - t0, ari=scores(y, labels)[0]))
        if n <= 100_000:
            t0 = time.perf_counter()
            labels = baseline("hdbscan", X, 20, None)
            rows.append(dict(n=n, method="hdbscan", seconds=time.perf_counter() - t0, ari=scores(y, labels)[0]))
        print(pd.DataFrame(rows).round(3).to_string(index=False), flush=True)
    pd.DataFrame(rows).to_csv(out, index=False)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "evaluate"
    {"develop": develop, "evaluate": evaluate, "scaling": scaling}[cmd]()
