"""Cheaper settings for the neighbour graph of lift clustering (SIFT sample): HNSW parameters, NN-descent, m."""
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

xt = np.load(prefix("sift", 0) + "-xt.npy"); X = xt.astype(np.float32); n, d = X.shape
ex = np.load(os.path.join(ROOT, "data", "ivf_cache", "sift-s0-knn32.npz")); De, Ie = ex["D"], ex["I"]


def labels(D, I, k=1024):
    z = lc.lift(D, I, lc.reference_radius(D), 20, 0.05)
    return lc.merge(z, I, k, tie=D.mean(1))[0]


ref = labels(De, Ie)
rows = []
for M_, efc, efs, m in [(32, 80, 128, 32), (16, 40, 64, 32), (16, 40, 48, 32), (16, 40, 32, 16), (8, 20, 24, 16)]:
    t0 = time.perf_counter()
    idx = faiss.IndexHNSWFlat(d, M_); idx.hnsw.efConstruction = efc; idx.add(X); idx.hnsw.efSearch = efs
    Ds, Is = idx.search(X, m + 1)
    t = time.perf_counter() - t0
    D = np.sqrt(np.maximum(Ds[:, 1:], 0)).astype(np.float64); I = Is[:, 1:].astype(np.int64)
    rec = np.mean([len(np.intersect1d(I[i], Ie[i, :m])) for i in range(0, n, 13)]) / m
    lab = labels(D, I)
    print(f"HNSW M {M_:2d} efC {efc:3d} efS {efs:3d} m {m}: graph {t:5.1f}s, recall {rec:.3f}, "
          f"ARI with exact-graph lift {ari(ref, lab):.3f}, basins {lab.max() + 1}", flush=True)
try:
    from pynndescent import NNDescent
    t0 = time.perf_counter()
    nnd = NNDescent(X, n_neighbors=33, random_state=0, n_jobs=-1)
    I, Ds = nnd.neighbor_graph
    t = time.perf_counter() - t0
    D = Ds[:, 1:].astype(np.float64); I = I[:, 1:].astype(np.int64)
    rec = np.mean([len(np.intersect1d(I[i], Ie[i])) for i in range(0, n, 13)]) / 32
    lab = labels(D, I)
    print(f"NN-descent (pynndescent, incl. numba compile): graph {t:5.1f}s, recall {rec:.3f}, ARI {ari(ref, lab):.3f}, basins {lab.max() + 1}")
except Exception as e:
    print("pynndescent failed:", e)
