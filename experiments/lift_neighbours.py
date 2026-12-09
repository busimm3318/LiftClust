"""How the number of neighbours m shapes lift clustering (exploration; the defaults are not re-chosen from it).

m = 32 was set before development and never tuned (development chose only eta and T); r is tied to it as the median
distance to the (m/2)-th neighbour, so that a typical element has about half of its list within r and the list sees
every pair nearer than r. Here m in {4, 8, 16, 32, 64} with eta = 0.05, T = 20 and the same merge, in two forms:
    r follows m   r = median distance to the (m/2)-th neighbour (the rule as defined)
    r fixed       r = median distance to the 16th neighbour whatever m is (separates the list size from the radius;
                  for m < 32 the list no longer holds every pair nearer than r)
Data: the three development mixtures and the seven evaluation sets of section 3, true k, exact neighbour graph
(FAISS, computed once with 64 neighbours and cut to the first m). Measures: ARI, basins before merging, connected
components of the symmetrised graph (the merge cannot join two components, so it returns at least that many
clusters), clusters returned, lifting + merge time.

Expected before the run (from the algorithm): m = 4 makes the share of near neighbours take only 5 values and the
radius the distance to the 2nd neighbour, so heights are noisy, basins many, and the 4-NN graph may fall apart
into components, giving more than k clusters.

    python -m experiments.lift_neighbours run | report
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import pandas as pd

from experiments import lift_cluster as lc

OUT = os.path.join(os.path.dirname(__file__), "results", "lift_neighbours.csv")
MS = (4, 8, 16, 32, 64)


def components(I):
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    n, m = I.shape
    A = csr_matrix((np.ones(n * m), (np.repeat(np.arange(n), m), I.ravel())), shape=(n, n))
    return int(connected_components(A, directed=True, connection="weak")[0])


def run(out=OUT):
    rows = []
    for name in lc.DEV_SETS + lc.EVAL_SETS:
        X, y = lc.dataset(name)
        X = np.ascontiguousarray(X, dtype=np.float64)
        k = len(np.unique(y))
        D64, I64 = lc.knn_graph(X, 64)
        for m in MS:
            D, I = np.ascontiguousarray(D64[:, :m]), np.ascontiguousarray(I64[:, :m])
            comp = components(I)
            for form, r in (("r follows m", lc.reference_radius(D)), ("r fixed", float(np.median(D64[:, 15])))):
                if form == "r fixed" and m == 32:
                    continue                                    # the same as "r follows m"
                t0 = time.perf_counter()
                z = lc.lift(D, I, r, lc.DEFAULTS["T"], lc.DEFAULTS["eta"])
                tie = D.mean(1)
                labels, reps = lc.merge(z, I, k, tie=tie)
                secs = time.perf_counter() - t0
                rows.append(dict(data=name, n=len(X), d=X.shape[1], k=k, m=m, form=form, r=r, components=comp,
                                 basins=lc.n_minima(z, I, tie), clusters=len(reps), ari=lc.scores(y, labels)[0],
                                 largest_share=float(np.bincount(labels).max() / len(labels)), seconds=secs))
            print(name, m, comp, " | ".join(f"{q['form']}: ARI {q['ari']:.3f}, basins {q['basins']}, clusters {q['clusters']}"
                                            for q in rows if q["data"] == name and q["m"] == m), flush=True)
        pd.DataFrame(rows).to_csv(out, index=False)
    return report(out)


def report(out=OUT):
    df = pd.read_csv(out)
    pd.set_option("display.width", 250)
    for col in ("ari", "basins", "clusters", "components"):
        print(col)
        print(df[df.form == "r follows m"].pivot_table(index="data", columns="m", values=col).round(3).to_string())
    print("r fixed (16th neighbour), ARI")
    print(df[(df.form == "r fixed") | (df.m == 32)].pivot_table(index="data", columns="m", values="ari").round(3).to_string())
    return df


if __name__ == "__main__":
    {"run": run, "report": report}[sys.argv[1] if len(sys.argv) > 1 else "report"]()
