"""The author's lifting idea: give every element a height z (an extra axis); at every step, for every pair, if
their distance in the lifted space sqrt(|x_i - x_j|^2 + (z_i - z_j)^2) is above r, push the element up, below r
push it down (z_i += eta * mean_j sign(D_ij - r)); the lowest (locally convex) points become the representatives,
and every element runs downhill over its neighbours to one of them."""
import os
import sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
os.makedirs(os.path.join(HERE, "out"), exist_ok=True)
import sys, time, numpy as np, faiss, pandas as pd
sys.path.insert(0, ROOT)
from sklearn.metrics import adjusted_rand_score as ari
from kmeans_accel import datasets

def lift(X, r, steps=40, eta=None, block=2000):
    n = len(X); z = np.zeros(n); eta = r if eta is None else eta
    sq = (X * X).sum(1)
    hist = []
    for s in range(steps):
        g = np.zeros(n)
        for a in range(0, n, block):
            b = min(n, a + block)
            d2 = sq[a:b, None] + sq[None, :] - 2 * X[a:b] @ X.T
            D2 = np.maximum(d2, 0) + (z[a:b, None] - z[None, :]) ** 2
            near = (D2 < r * r).sum(1) - 1                     # the element itself excluded
            g[a:b] = ((n - 1 - near) - near) / (n - 1)         # mean of sign(D - r) over the others
        z = z + eta * g
        z -= z.mean()
        hist.append(z.copy())
    return z, hist

def basins(X, z, m=16):
    """Each element moves to its lowest neighbour (m nearest in the plane, itself included) until it stays."""
    idx = faiss.IndexFlatL2(X.shape[1]); idx.add(X.astype(np.float32))
    _, I = idx.search(X.astype(np.float32), m + 1)
    nxt = I[np.arange(len(X)), np.argmin(z[I], 1)]
    root = nxt.copy()
    for _ in range(200):
        r2 = nxt[root]
        if (r2 == root).all():
            break
        root = r2
    reps = np.unique(root)
    lab = np.searchsorted(reps, root)
    return lab, reps

def kmeans_ari(X, y, k, seed=0):
    km = faiss.Kmeans(X.shape[1], k, niter=100, seed=seed, verbose=False); km.train(X.astype(np.float32))
    return ari(y, km.index.search(X.astype(np.float32), 1)[1][:, 0])

if __name__ == "__main__":
    rows = []
    for (n, d, k, sep, seed) in [(4000, 2, 6, 3.0, 1), (4000, 2, 6, 1.5, 1), (10000, 8, 20, 1.5, 3)]:
        X, y, _ = datasets.gmm(n, d, k, sep=sep, seed=seed); X = np.ascontiguousarray(X, dtype=np.float64)
        nn = np.sqrt(faiss.IndexFlatL2(d).search if False else 0)
        idx = faiss.IndexFlatL2(d); idx.add(X.astype(np.float32))
        nnd = float(np.sqrt(idx.search(X.astype(np.float32), 2)[0][:, 1]).mean())
        rows.append(dict(data=f"GMM {n}x{d} k={k} sep {sep}", method="k-means (true k)", r=np.nan, reps=k,
                         ari=kmeans_ari(X, y, k), secs=np.nan))
        for r in (0.25, 0.5, 1.0, 2.0):
            t0 = time.perf_counter()
            z, _ = lift(X, r)
            lab, reps = basins(X, z)
            rows.append(dict(data=f"GMM {n}x{d} k={k} sep {sep}", method="lifting + downhill", r=r, reps=len(reps),
                             ari=ari(y, lab), secs=time.perf_counter() - t0))
        print(f"mean nearest-neighbour distance {nnd:.3f}", flush=True)
    df = pd.DataFrame(rows)
    print(df.round(3).to_string(index=False))
