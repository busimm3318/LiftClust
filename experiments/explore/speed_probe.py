"""Where lift clustering's time goes, and three cheaper ways to get its neighbour graph."""
import os
import sys
import time
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
import numpy as np, faiss
from experiments.ivf_markov import prefix
from experiments import lift_cluster as lc
from sklearn.metrics import adjusted_rand_score as ari


def topm_from_candidates(X, cand, m):
    """The m nearest among candidate lists (-1 = empty), exact distances, in chunks."""
    n = len(X)
    I = np.full((n, m), -1, dtype=np.int64); D = np.full((n, m), np.inf)
    for a in range(0, n, 20000):
        b = min(n, a + 20000)
        C = cand[a:b]
        valid = C >= 0
        Cz = np.where(valid, C, 0)
        d = ((X[a:b, None, :] - X[Cz]) ** 2).sum(2)
        d = np.where(valid & (Cz != np.arange(a, b)[:, None]), d, np.inf)
        o = np.argsort(d, 1)[:, :m]
        I[a:b] = np.take_along_axis(Cz, o, 1); D[a:b] = np.sqrt(np.take_along_axis(d, o, 1))
    return D, I


def lift_labels(D, I, k):
    z = lc.lift(D, I, lc.reference_radius(D), 20, 0.05)
    return lc.merge(z, I, k, tie=D.mean(1))[0]


xt = np.load(prefix("sift", 0) + "-xt.npy"); X = xt.astype(np.float32); n, d = X.shape
ex = np.load(os.path.join(ROOT, "data", "ivf_cache", "sift-s0-knn32.npz")); De, Ie = ex["D"], ex["I"]
ref = lift_labels(De, Ie, 1024)
print(f"SIFT sample n={n} d={d}; reference = lift on the exact graph ({ref.max() + 1} basins)")

t0 = time.perf_counter(); idx = faiss.IndexHNSWFlat(d, 32); idx.hnsw.efConstruction = 80; idx.add(X); tb = time.perf_counter() - t0
idx.hnsw.efSearch = 128
t0 = time.perf_counter(); Ds, Is = idx.search(X, 33); ts = time.perf_counter() - t0
# (1) reuse HNSW's own layer-0 links (2M = 64 per node) as candidates instead of searching every point again
t0 = time.perf_counter()
nb = faiss.vector_to_array(idx.hnsw.neighbors); off = faiss.vector_to_array(idx.hnsw.offsets)
cand = np.stack([nb[off[i]:off[i] + 64] for i in range(n)])
D1, I1 = topm_from_candidates(xt.astype(np.float64), cand, 32)
tl = time.perf_counter() - t0
rec1 = np.mean([len(np.intersect1d(I1[i], Ie[i])) for i in range(0, n, 13)]) / 32
lab1 = lift_labels(D1, I1, 1024)
# (2) graph search on a PCA-64 projection, exact distances on the candidates
t0 = time.perf_counter()
pca = faiss.PCAMatrix(d, 64); pca.train(X); Xp = pca.apply(X)
ip = faiss.IndexHNSWFlat(64, 32); ip.hnsw.efConstruction = 80; ip.add(Xp); ip.hnsw.efSearch = 128
_, Ip = ip.search(Xp, 48)
D2, I2 = topm_from_candidates(xt.astype(np.float64), Ip, 32)
tp = time.perf_counter() - t0
rec2 = np.mean([len(np.intersect1d(I2[i], Ie[i])) for i in range(0, n, 13)]) / 32
lab2 = lift_labels(D2, I2, 1024)
# (3) build on a quarter sample
t0 = time.perf_counter(); sub = np.random.default_rng(0).choice(n, n // 4, replace=False)
Dq, Iq = lc.knn_graph(xt[sub], method="hnsw"); lq = lift_labels(Dq, Iq, 1024); tq = time.perf_counter() - t0
# the rest of the pipeline
Ds_ = np.sqrt(np.maximum(Ds[:, 1:], 0)).astype(np.float64); Is_ = Is[:, 1:].astype(np.int64)
t0 = time.perf_counter(); z = lc.lift(Ds_, Is_, lc.reference_radius(Ds_), 20, 0.05); tz = time.perf_counter() - t0
t0 = time.perf_counter(); lc.merge(z, Is_, 1024, tie=Ds_.mean(1)); tm = time.perf_counter() - t0
print(f"HNSW build {tb:.1f}s + search all points {ts:.1f}s")
print(f"(1) reuse HNSW layer-0 links: {tl:.1f}s instead of the search; neighbour recall {rec1:.3f}; ARI with reference {ari(ref, lab1):.3f} ({lab1.max() + 1} basins)")
print(f"(2) PCA-64 graph + exact top-32: {tp:.1f}s in all; recall {rec2:.3f}; ARI with reference {ari(ref, lab2):.3f}")
print(f"(3) quarter sample, graph + lift + merge: {tq:.1f}s ({lq.max() + 1} basins)")
print(f"lifting 20 steps {tz:.2f}s, merge {tm:.2f}s; FAISS k-means 25 it on the same sample ~14 s")
# low dimension: kNN by KD-tree instead of all pairs
from sklearn.neighbors import NearestNeighbors
E = np.random.default_rng(0).normal(size=(40000, 5))
t0 = time.perf_counter(); lc.knn_graph(E); tf = time.perf_counter() - t0
t0 = time.perf_counter(); NearestNeighbors(n_neighbors=33, algorithm="kd_tree").fit(E).kneighbors(E); tk = time.perf_counter() - t0
t0 = time.perf_counter(); lc.knn_graph(E, method="hnsw"); th = time.perf_counter() - t0
print(f"5-D, 40,000 points: exact all-pairs {tf:.2f}s, KD-tree {tk:.2f}s, HNSW {th:.2f}s")
