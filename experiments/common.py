"""Shared helpers for the experiments: vector-search data and IVF evaluation, the k-means reference runs, and
the figure style.

    python -m experiments.common fetch          # -> data/ann/*.hdf5 (SIFT1M, GloVe-1.2M from ann-benchmarks)
    python -m experiments.common reference      # FAISS k-means IVF reference -> results/ivf_kmeans_reference.csv

IVF setup (used by lift_tasks, lift_exp and lift_fair): nlist = 1024; training sample 256 x nlist = 262,144 base
vectors (FAISS's default max_points_per_centroid), drawn with seed s; initial centroids 1024 random sample points
(FAISS's default initialisation, seed s + 100); seeds 0 and 1. The reference is faiss.Kmeans with 25 iterations
(FAISS's default) from those centroids. Search: nprobe = 1, 2, 4, ..., 256; recall@10 against the exact top-10;
cost = vectors scanned per query (FAISS's ndis), interpolated in log scale at a target recall.
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
CACHE = os.path.join(DATA, "ivf_cache")
RESULTS = os.path.join(ROOT, "experiments", "results")
FIG = os.path.join(ROOT, "docs", "figures")
IVF_REF = os.path.join(RESULTS, "ivf_kmeans_reference.csv")
NLIST = 1024
NPROBES = (1, 2, 4, 8, 16, 32, 64, 128, 256)
VAL_Q = 1000
ANN_URL = "http://ann-benchmarks.com/{}.hdf5"

# figure style: validated categorical palette, ink, grid, surface
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
FONT_URL = "https://raw.githubusercontent.com/google/fonts/main/ofl/nanumgothic/NanumGothic-{}.ttf"


def korean_font():
    """NanumGothic (OFL) for the Korean labels, fetched into data/fonts on first use."""
    import urllib.request

    from matplotlib import font_manager

    os.makedirs(os.path.join(DATA, "fonts"), exist_ok=True)
    for w in ("Regular", "Bold"):
        f = os.path.join(DATA, "fonts", f"NanumGothic-{w}.ttf")
        if not os.path.exists(f):
            urllib.request.urlretrieve(FONT_URL.format(w), f)
        font_manager.fontManager.addfont(f)
    return "NanumGothic"


# --------------------------------------------------------------------------------------------- vector-search data

def fetch():
    """Download SIFT1M and GloVe-1.2M (about 1 GB; needs h5py)."""
    import shutil
    import urllib.request

    for f in ("sift-128-euclidean", "glove-100-angular"):
        path = os.path.join(DATA, "ann", f"{f}.hdf5")
        if not os.path.exists(path):
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with urllib.request.urlopen(ANN_URL.format(f)) as r, open(path + ".part", "wb") as fh:
                shutil.copyfileobj(r, fh)
            os.replace(path + ".part", path)


def load(name):
    """(base, queries, exact top-10) as float32 / int64; GloVe rows unit-normalised."""
    import h5py

    f = {"sift": "sift-128-euclidean", "glove": "glove-100-angular"}[name]
    with h5py.File(os.path.join(DATA, "ann", f"{f}.hdf5")) as h:
        xb, xq, gt = np.asarray(h["train"], dtype=np.float32), np.asarray(h["test"], dtype=np.float32), \
            np.asarray(h["neighbors"][:, :10], dtype=np.int64)
    if name == "glove":
        xb /= np.linalg.norm(xb, axis=1, keepdims=True) + 1e-12
        xq /= np.linalg.norm(xq, axis=1, keepdims=True) + 1e-12
    return np.ascontiguousarray(xb), np.ascontiguousarray(xq), gt


def prefix(name, seed):
    """Cache path prefix of a training sample; prepares it on first use."""
    p = os.path.join(CACHE, f"{name}-s{seed}")
    if not os.path.exists(p + "-xt.npy"):
        prepare(name, seed)
    return p


def prepare(name, seed):
    """Training sample and the shared initial centroids (same draws as the reference k-means runs)."""
    p = os.path.join(CACHE, f"{name}-s{seed}")
    os.makedirs(CACHE, exist_ok=True)
    xb, _, _ = load(name)
    k = NLIST
    rng = np.random.default_rng(seed)
    n_train = min(256 * k, len(xb) - VAL_Q)
    perm = rng.permutation(len(xb))
    xt = np.ascontiguousarray(xb[np.sort(perm[:n_train])])
    C0 = xt[np.random.default_rng(seed + 100).choice(n_train, k, replace=False)].copy()
    np.save(p + "-xt.npy", xt)
    np.save(p + "-C0.npy", C0)


def evaluate(xb, xq, gt, C):
    """IVF-Flat with centroids C: one row per nprobe (recall@10, vectors scanned, query time) plus list stats."""
    import faiss

    k, d = C.shape
    quantizer = faiss.IndexFlatL2(d)
    quantizer.add(np.ascontiguousarray(C, dtype=np.float32))
    index = faiss.IndexIVFFlat(quantizer, d, k)
    index.is_trained = True
    t0 = time.perf_counter()
    index.add(xb)
    add_s = time.perf_counter() - t0
    D, _ = quantizer.search(xb, 1)
    sizes = np.array([index.invlists.list_size(i) for i in range(k)])
    base = dict(add_seconds=add_s, mse=float(D.mean()), imbalance=float(index.invlists.imbalance_factor()),
                empty_lists=int((sizes == 0).sum()), max_list=int(sizes.max()))
    rows = []
    for nprobe in NPROBES:
        if nprobe > k:
            continue
        index.nprobe = nprobe
        faiss.cvar.indexIVF_stats.reset()
        t0 = time.perf_counter()
        _, I = index.search(xq, 10)
        secs = time.perf_counter() - t0
        ndis = faiss.cvar.indexIVF_stats.ndis / len(xq)
        recall = float(np.mean([len(np.intersect1d(I[i], gt[i])) for i in range(len(xq))]) / 10)
        rows.append(dict(base, nprobe=nprobe, recall=recall, ndis=ndis, query_ms=1e3 * secs / len(xq)))
    return rows


def cost_at(g, target, col="ndis"):
    """Vectors scanned (or ms) per query at a target recall@10, log-interpolated between nprobe values."""
    g = g.sort_values("nprobe")
    r, c = g.recall.to_numpy(), g[col].to_numpy()
    i = np.flatnonzero(r >= target)
    if not len(i):
        return np.inf
    i = i[0]
    if i == 0:
        return float(c[0])
    f = (target - r[i - 1]) / (r[i] - r[i - 1])
    return float(np.exp(np.log(c[i - 1]) + f * (np.log(c[i]) - np.log(c[i - 1]))))


def reference(out=IVF_REF):
    """FAISS k-means (25 iterations) IVF reference on SIFT and GloVe, seeds 0 and 1."""
    import faiss

    rows = []
    for name in ("sift", "glove"):
        xb, xq, gt = load(name)
        for seed in (0, 1):
            p = prefix(name, seed)
            xt, C0 = np.load(p + "-xt.npy"), np.load(p + "-C0.npy").astype(np.float32)
            km = faiss.Kmeans(xt.shape[1], NLIST, niter=25, seed=seed, max_points_per_centroid=10 ** 9, verbose=False)
            t0 = time.perf_counter()
            km.train(xt, init_centroids=C0)
            secs = time.perf_counter() - t0
            for r in evaluate(xb, xq, gt, km.centroids):
                rows.append(dict(dataset=name, seed=seed, **r, method="faiss25", train_seconds=secs,
                                 train_iterations=25))
            pd.DataFrame(rows).to_csv(out, index=False)
            print(name, seed, f"k-means {secs:.1f}s", flush=True)


if __name__ == "__main__":
    {"fetch": fetch, "reference": reference}[sys.argv[1]]()
