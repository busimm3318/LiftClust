import os
import sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
os.makedirs(os.path.join(HERE, "out"), exist_ok=True)
import sys, time, numpy as np, faiss, pandas as pd
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
from lift import lift, basins, kmeans_ari
from sklearn.metrics import adjusted_rand_score as ari
from kmeans_accel import datasets
OUT = os.path.join(HERE, "out") + os.sep
cases = [("2D, 6 blobs, well apart (sep 6)", (4000, 2, 6, 6.0, 1), (0.3, 0.5, 1.0, 2.0)),
         ("2D, 6 blobs, overlapping (sep 3)", (4000, 2, 6, 3.0, 1), (0.3, 0.5, 1.0, 2.0)),
         ("8D, 20 blobs (sep 1.5)", (10000, 8, 20, 1.5, 3), (1.5, 2.0, 3.0, 4.0))]
rows, keep = [], {}
for name, (n, d, k, sep, seed), radii in cases:
    X, y, _ = datasets.gmm(n, d, k, sep=sep, seed=seed); X = np.ascontiguousarray(X, dtype=np.float64)
    rows.append(dict(data=name, method="k-means, true k", r=np.nan, steps=np.nan, representatives=k, ari=kmeans_ari(X, y, k)))
    for r in radii:
        for steps in (1, 40):
            z, _ = lift(X, r, steps=steps)
            lab, reps = basins(X, z)
            rows.append(dict(data=name, method="lifting + downhill", r=r, steps=steps, representatives=len(reps), ari=ari(y, lab)))
            if name.startswith("2D, 6 blobs, well") and steps == 40:
                keep[r] = (X, y, z, lab, reps)
    print(name, "done", flush=True)
df = pd.DataFrame(rows)
print(df.round(3).to_string(index=False))
np.save(OUT + "lift_keep.npy", np.array([0]))
import pickle; pickle.dump(keep, open(OUT + "lift_keep.pkl", "wb"))
