"""Lift clustering: give every element a height, push it up when its neighbours are far and down when they
are near, and let the elements run downhill to the lowest points.

Algorithm
    1. neighbour graph   the m nearest neighbours of every element (m = 32; FAISS exact, FAISS HNSW, or
                         NN-descent). A pair closer than r in the lifted space is closer than r in the plane too,
                         so as long as fewer than m elements lie within r the graph sees every "near" pair:
                         O(n m) per step instead of the O(n^2) of all pairs
    2. reference r       the median distance to the (m/2)-th neighbour (scale-free: the radius that holds
                         half of the neighbour list of a typical element)
    3. lifting           z = 0; for T steps: f_i = #{j in N(i): |x_i - x_j|^2 + (z_i - z_j)^2 < r^2} / m;
                         z_i += eta r (1 - 2 g(f_i)); z centred. g is the identity (beta = 0) or the exponential
                         g(f) = (exp(beta f) - 1) / (exp(beta) - 1). Step 1 ranks the elements by local density
                         (z ~ -density); later steps stop counting neighbours at a different height as near,
                         which fills small hollows and deepens the main basins
    4. downhill + merge  elements are taken from the lowest up (ToMATo, Chazal et al. 2013, on the
                         symmetrised graph): an element with no lower neighbour starts a basin (a
                         representative); otherwise it joins the basin of its lowest neighbour, and two basins
                         meeting at it merge by persistence. With k given, exactly the k most persistent basins
                         are kept; without k, the cut is at the largest gap of the persistence diagram
    5. shaving           (optional) an element whose kNN density is below alpha times its basin's peak density
                         is labelled noise (-1)

Defaults (eta = 0.05, T = 20) were fixed once on three development mixtures (see docs/results.md).
"""
from __future__ import annotations

import numpy as np
from numba import njit, prange

M = 32
DEFAULTS = dict(eta=0.05, T=20)


# --------------------------------------------------------------------------------------------- graph

def knn_graph(X, m=M, method="exact"):
    """(distances, indices) of the m nearest neighbours of every element, itself excluded.

    method "exact": FAISS IndexFlatL2 (all pairs, O(n^2 d)); "hnsw": FAISS IndexHNSWFlat (M = 32,
    efConstruction 80, efSearch 128), the approximate search graph-based clustering uses at scale;
    "nndescent": pynndescent's NN-descent, which builds the graph directly (0.988 neighbour recall, 6 s against
    HNSW's 28 s on a 262k SIFT sample); "kdtree": scipy's cKDTree on all threads, exact neighbours with float64
    distances, for low dimensions (the FAISS paths compute distances in float32, so the two exact graphs can
    differ in the last bits and in the order of ties)."""
    if method == "kdtree":
        from scipy.spatial import cKDTree

        X64 = np.ascontiguousarray(X, dtype=np.float64)
        D, I = cKDTree(X64).query(X64, m + 1, workers=-1)
        self_first = I[:, 0] == np.arange(len(X64))
        D = np.where(self_first[:, None], D[:, 1:], D[:, :-1])
        I = np.where(self_first[:, None], I[:, 1:], I[:, :-1])
        return np.ascontiguousarray(D, dtype=np.float64), np.ascontiguousarray(I, dtype=np.int64)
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
    elif method == "exact":
        index = faiss.IndexFlatL2(X32.shape[1])
        index.add(X32)
    else:
        raise ValueError(f"unknown graph method {method!r}")
    D, I = index.search(X32, m + 1)
    self_first = I[:, 0] == np.arange(len(X32))
    D = np.where(self_first[:, None], D[:, 1:], D[:, :-1])
    I = np.where(self_first[:, None], I[:, 1:], I[:, :-1])
    return np.sqrt(np.maximum(D, 0)).astype(np.float64), I.astype(np.int64)


def reference_radius(D):
    """Median distance to the (m/2)-th neighbour."""
    return float(np.median(D[:, D.shape[1] // 2 - 1]))


# --------------------------------------------------------------------------------------------- lifting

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
    linearly (beta = 0: z += eta r (1 - 2 f)) or exponentially (beta > 0: f is replaced by
    (exp(beta f) - 1) / (exp(beta) - 1), so dense elements sink disproportionately)."""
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


# --------------------------------------------------------------------------------------------- merge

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
    """CSR lists of the symmetrised graph, every list sorted ascending without repeats: each element's own list
    (sorted) merged with the list of elements pointing at it (ascending by construction)."""
    n, m = I.shape
    F = I.copy()
    for i in range(n):                              # insertion sort of each own list (m entries)
        for t in range(1, m):
            v = F[i, t]
            q = t - 1
            while q >= 0 and F[i, q] > v:
                F[i, q + 1] = F[i, q]
                q -= 1
            F[i, q + 1] = v
    roff = np.zeros(n + 1, dtype=np.int64)
    for i in range(n):
        for j in range(m):
            roff[I[i, j] + 1] += 1
    roff = np.cumsum(roff)
    rpos = roff[:-1].copy()
    radj = np.empty(n * m, dtype=np.int64)
    for i in range(n):                              # sources in increasing order: reverse lists come out sorted
        for j in range(m):
            u = I[i, j]
            radj[rpos[u]] = i
            rpos[u] += 1
    off = np.zeros(n + 1, dtype=np.int64)
    out = np.empty(2 * n * m, dtype=np.int64)
    w = 0
    for i in range(n):
        a, b, bend = 0, roff[i], roff[i + 1]
        last = -1
        while a < m or b < bend:
            if b >= bend or (a < m and F[i, a] <= radj[b]):
                v = F[i, a]
                a += 1
            else:
                v = radj[b]
                b += 1
            if w == off[i] or v != last:
                out[w] = v
                w += 1
                last = v
        off[i + 1] = w
    return off, out[:w].copy()


def _symmetric(I):
    """CSR adjacency of the symmetrised neighbour graph, each list sorted and without repeats (O(n m log m))."""
    return _symmetric_nb(np.ascontiguousarray(I, dtype=np.int64))


def n_minima(z, I, tie):
    """Number of basins (local minima on the symmetrised graph) before any merge."""
    order = np.lexsort((tie, z))
    off, adj = _symmetric(I)
    basin, _, _ = _tomato_tree(z, order, off, adj)
    return int((basin == np.arange(len(z))).sum())


def merge(z, I, k=None, tie=None):
    """Basins of z on the neighbour graph, merged by persistence: exactly k clusters (the k - 1 most persistent
    minima besides the deepest), or, without k, the minima above the largest gap of the persistence diagram.
    Equal heights are taken in the order of ``tie`` (smaller first).

    Returns (labels, representatives): labels in 0 .. K-1 and, for every cluster, the index of its lowest element.
    Fewer than k clusters come back when the graph has fewer basins than k."""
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


def shave(labels, reps, D, alpha):
    """Noise by density ratio: an element whose kNN density (1 / mean neighbour distance) is below alpha times
    the density at its cluster's representative is labelled -1."""
    if alpha <= 0:
        return labels
    dens = 1.0 / (D.mean(1) + 1e-300)
    return np.where(dens < alpha * dens[reps][labels], -1, labels)


# --------------------------------------------------------------------------------------------- entry points

def lift_cluster(X, k=None, m=M, eta=None, T=None, graph=None, beta=0.0):
    """Functional entry point: (labels, representatives, heights). ``graph`` = (D, I) skips the neighbour search."""
    eta = DEFAULTS["eta"] if eta is None else eta
    T = DEFAULTS["T"] if T is None else T
    D, I = graph if graph is not None else knn_graph(X, m)
    r = reference_radius(D)
    z = lift(D, I, r, T, eta, beta)
    labels, reps = merge(z, I, k, tie=D.mean(1))
    return labels, reps, z


class LiftClust:
    """Lift clustering with a scikit-learn style interface.

    Parameters
    ----------
    n_clusters : int or None
        Number of clusters to keep (exactly this many when the graph has at least as many basins). None cuts the
        persistence diagram at its largest gap.
    n_neighbors : int
        Size m of the neighbour lists (32).
    eta, n_steps : float, int
        Step size (in units of r) and number of lifting steps (0.05, 20).
    beta : float
        0 for the linear descent; > 0 for the exponential one.
    graph : {"exact", "kdtree", "hnsw", "nndescent"}
        How the neighbour graph is built ("kdtree": exact, for low dimensions).
    shave : float
        alpha of the density-ratio shaving; 0 (default) labels every element.

    Attributes
    ----------
    labels_ : (n,) int; -1 marks noise when shaving is on
    representatives_ : (K,) indices of each cluster's lowest element
    heights_ : (n,) lifted heights
    radius_ : the reference radius r
    neighbors_ : (D, I), the neighbour graph
    """

    def __init__(self, n_clusters=None, n_neighbors=M, eta=DEFAULTS["eta"], n_steps=DEFAULTS["T"], beta=0.0,
                 graph="exact", shave=0.0):
        self.n_clusters = n_clusters
        self.n_neighbors = n_neighbors
        self.eta = eta
        self.n_steps = n_steps
        self.beta = beta
        self.graph = graph
        self.shave = shave

    def fit(self, X, y=None, neighbors=None):
        X = np.asarray(X)
        if neighbors is None:
            neighbors = knn_graph(X, self.n_neighbors, method=self.graph)
        D, I = neighbors
        self.radius_ = reference_radius(D)
        self.heights_ = lift(D, I, self.radius_, self.n_steps, self.eta, self.beta)
        labels, reps = merge(self.heights_, I, self.n_clusters, tie=D.mean(1))
        self.labels_ = shave(labels, reps, D, self.shave)
        self.representatives_ = reps
        self.neighbors_ = (D, I)
        return self

    def fit_predict(self, X, y=None, neighbors=None):
        return self.fit(X, neighbors=neighbors).labels_

    def cluster_centers(self, X):
        """Mean of each cluster's members (noise excluded), as k-means centers would be used."""
        X = np.asarray(X, dtype=np.float64)
        lab = self.labels_
        K = len(self.representatives_)
        sel = lab >= 0
        C = np.zeros((K, X.shape[1]))
        np.add.at(C, lab[sel], X[sel])
        return C / np.maximum(np.bincount(lab[sel], minlength=K), 1)[:, None]
