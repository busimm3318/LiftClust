"""Can lift clustering replace k-means where machine-learning systems use k-means?

Lift clustering (experiments/lift_cluster.py, defaults fixed there: m = 32 neighbours, eta = 0.05, T = 20,
r = the median distance to the 16th neighbour, persistence merge to exactly k clusters) is dropped in
where four common pipelines call k-means, with nothing else changed and no retuning; a cluster's center
is the mean of its members.

    ivf     vector search (RAG retrieval): FAISS IndexIVFFlat, nlist = 1024, trained on the same 262,144-vector
            samples as section 19 (seeds 0 and 1) of SIFT1M and GloVe-1.2M; reference FAISS k-means with
            25 iterations (its default; the section 19 runs). Measures: vectors scanned per query at
            recall@10 = 0.90 and 0.95 (nprobe 1 .. 256), list imbalance, training time
    pq      vector compression: a product quantizer for SIFT1M, 16 sub-vectors of 8 dimensions, 256 centers
            each, trained on 65,536 vectors of the seed-0 sample; reference FAISS's PQ training (k-means,
            25 iterations). Measures: reconstruction MSE of the 10^6 base vectors and recall@10 of the exhaustive
            asymmetric-distance search (IndexPQ) for the 10,000 queries
    ctl     cluster-then-label (semi-supervised classification): MNIST, PCA to 50 dimensions fitted on the
            60,000 training images; k = 10 and 100 clusters of the training set; 100 or 1,000 labelled
            training images (5 random draws), a cluster takes the majority label of its labelled members
            (none: the label of the labelled image nearest to its center); a test image takes the label of
            the cluster of its nearest training image. Reference: scikit-learn KMeans (k-means++, seeds 0-4).
            Measure: test accuracy
    topics  document clustering: 20 Newsgroups (18,846 posts without headers, footers and quotes), TF-IDF
            (sublinear, English stop words, min_df 3) and LSA to 100 dimensions, rows normalised; k = 20.
            Reference: scikit-learn KMeans (k-means++, seeds 0-4). Measures: NMI and ARI with the newsgroups

Pre-registered criterion (fixed before the runs). Lift clustering can replace k-means in a task when
    ivf     on both data sets, its vectors scanned at recall 0.90 and at 0.95 are at most 1.01x k-means's
            (means over the two seeds);
    pq      its MSE is at most 1.01x k-means's and its recall@10 at least k-means's - 0.005;
    ctl     its test accuracy is at least k-means's - 0.5 points in all four settings (k x labels; means over
            the draws and the k-means seeds);
    topics  its NMI is at least k-means's mean NMI - 0.005.
Times are reported, not judged.

    python -m experiments.lift_tasks ivf | pq | ctl | topics | report
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import pandas as pd

from experiments.lift_cluster import knn_graph, lift_cluster

RESULTS = os.path.join(os.path.dirname(__file__), "results")
DATA = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
OUT = {t: os.path.join(RESULTS, f"lift_tasks_{t}.csv") for t in ("ivf", "pq", "ctl", "topics")}


def lift_centers(X, k):
    """Lift clustering of X into exactly k clusters; (centers = member means, labels, seconds)."""
    t0 = time.perf_counter()
    X64 = np.ascontiguousarray(X, dtype=np.float64)
    labels, reps, _ = lift_cluster(X64, k)
    kk = labels.max() + 1
    C = np.zeros((kk, X.shape[1]))
    np.add.at(C, labels, X64)
    C /= np.bincount(labels, minlength=kk)[:, None]
    return C, labels, time.perf_counter() - t0


def _save(rows, key):
    df = pd.DataFrame(rows)
    df.to_csv(OUT[key], index=False)
    pd.set_option("display.width", 250)
    print(df.round(4).to_string(index=False), flush=True)
    return df


# --------------------------------------------------------------------------------------------- tasks

def ivf():
    from experiments.ivf_markov import evaluate, load, prefix

    rows = []
    for name in ("sift", "glove"):
        xb, xq, gt = load(name)
        for seed in (0, 1):
            xt = np.load(prefix(name, seed) + "-xt.npy")
            C, labels, secs = lift_centers(xt, 1024)
            sizes = np.bincount(labels)
            for r in evaluate(xb, xq, gt, C.astype(np.float32)):
                rows.append(dict(dataset=name, seed=seed, method="lift", train_seconds=secs, clusters=len(sizes),
                                 train_max_cluster=int(sizes.max()), **r))
            print(name, seed, f"lift {secs:.0f}s, clusters {len(sizes)}, largest {sizes.max()}", flush=True)
            _save(rows, "ivf")
    return rows


def pq():
    import faiss

    from experiments.ivf_markov import load, prefix

    xb, xq, gt = load("sift")
    xt = np.load(prefix("sift", 0) + "-xt.npy")[:65_536]
    M, nbits, d = 16, 8, xb.shape[1]
    ds = d // M
    rows = []
    for method in ("kmeans", "lift"):
        index = faiss.IndexPQ(d, M, nbits)
        t0 = time.perf_counter()
        if method == "kmeans":
            index.train(xt)
        else:
            cents = np.zeros((M, 256, ds), dtype=np.float32)
            for s in range(M):
                C, _, _ = lift_centers(xt[:, s * ds:(s + 1) * ds], 256)
                cents[s, :len(C)] = C
                if len(C) < 256:                                  # fewer basins than centers: repeat the last
                    cents[s, len(C):] = C[-1]
            faiss.copy_array_to_vector(cents.ravel(), index.pq.centroids)
            index.is_trained = True
        secs = time.perf_counter() - t0
        index.add(xb)
        codes = index.pq.compute_codes(xb)
        mse = float(((index.pq.decode(codes) - xb) ** 2).sum(1).mean())
        _, I = index.search(xq, 10)
        recall = float(np.mean([len(np.intersect1d(I[i], gt[i])) for i in range(len(xq))]) / 10)
        rows.append(dict(method=method, train_seconds=secs, mse=mse, recall_at_10=recall))
        print(rows[-1], flush=True)
    return _save(rows, "pq")


def _mnist50():
    from sklearn.datasets import fetch_openml
    from sklearn.decomposition import PCA

    m = fetch_openml("mnist_784", version=1, data_home=os.path.join(DATA, "sklearn"), as_frame=False,
                     parser="liac-arff")
    X, y = m.data.astype(np.float64) / 255.0, m.target.astype(int)
    pca = PCA(50, random_state=0).fit(X[:60_000])
    return pca.transform(X[:60_000]), y[:60_000], pca.transform(X[60_000:]), y[60_000:]


def _cluster_label(labels, C, Xtr, y, lab_idx, k):
    """Label of every cluster: the majority of its labelled members, else the labelled image nearest its center."""
    out = np.empty(k, dtype=int)
    for c in range(k):
        mem = lab_idx[labels[lab_idx] == c]
        if len(mem):
            out[c] = np.bincount(y[mem]).argmax()
        else:
            out[c] = y[lab_idx[np.argmin(((Xtr[lab_idx] - C[c]) ** 2).sum(1))]]
    return out


def ctl():
    import faiss
    from sklearn.cluster import KMeans

    Xtr, ytr, Xte, yte = _mnist50()
    nn = faiss.IndexFlatL2(Xtr.shape[1])
    nn.add(Xtr.astype(np.float32))
    test_nn = nn.search(Xte.astype(np.float32), 1)[1][:, 0]       # nearest training image of every test image
    rows = []
    for k in (10, 100):
        runs = [("lift", 0) + lift_centers(Xtr, k)[:2]]
        for seed in range(5):
            t0 = time.perf_counter()
            km = KMeans(k, random_state=seed).fit(Xtr)
            runs.append(("kmeans", seed, km.cluster_centers_, km.labels_))
        for method, seed, C, labels in runs:
            kk = labels.max() + 1
            for n_lab in (100, 1000):
                for draw in range(5):
                    lab_idx = np.random.default_rng(draw).choice(len(Xtr), n_lab, replace=False)
                    cl = _cluster_label(labels, C, Xtr, ytr, lab_idx, kk)
                    acc = float((cl[labels[test_nn]] == yte).mean())
                    rows.append(dict(k=k, method=method, seed=seed, labels=n_lab, draw=draw, accuracy=acc))
        print(k, "done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT["ctl"], index=False)
    print(df.groupby(["k", "labels", "method"]).accuracy.mean().unstack().round(4).to_string(), flush=True)
    return df


def topics():
    from sklearn.cluster import KMeans
    from sklearn.datasets import fetch_20newsgroups
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
    from sklearn.preprocessing import normalize

    d = fetch_20newsgroups(subset="all", remove=("headers", "footers", "quotes"), data_home=os.path.join(DATA, "sklearn"))
    T = TfidfVectorizer(sublinear_tf=True, stop_words="english", min_df=3).fit_transform(d.data)
    X = normalize(TruncatedSVD(100, random_state=0).fit_transform(T))
    y = d.target
    rows = []
    C, labels, secs = lift_centers(X, 20)
    rows.append(dict(method="lift", seed=0, seconds=secs, nmi=normalized_mutual_info_score(y, labels),
                     ari=adjusted_rand_score(y, labels), clusters=labels.max() + 1))
    for seed in range(5):
        t0 = time.perf_counter()
        lab = KMeans(20, random_state=seed).fit_predict(X)
        rows.append(dict(method="kmeans", seed=seed, seconds=time.perf_counter() - t0,
                         nmi=normalized_mutual_info_score(y, lab), ari=adjusted_rand_score(y, lab), clusters=20))
    return _save(rows, "topics")


# --------------------------------------------------------------------------------------------- verdict

def report():
    from experiments.ivf_markov import OUT as IVF_OUT, cost_at

    verdict = {}
    if os.path.exists(OUT["ivf"]):
        lift = pd.read_csv(OUT["ivf"])
        ref = pd.read_csv(IVF_OUT)
        ref = ref[(ref.method == "faiss25") & ref.dataset.isin(["sift", "glove"])]
        ok = True
        for name in ("sift", "glove"):
            line = []
            for t in (0.90, 0.95):
                cl = np.mean([cost_at(g, t) for _, g in lift[lift.dataset == name].groupby("seed")])
                ck = np.mean([cost_at(g, t) for _, g in ref[ref.dataset == name].groupby("seed")])
                ok &= cl <= 1.01 * ck
                line.append(f"recall {t}: lift {cl:,.0f} vs k-means {ck:,.0f} ({cl / ck:.2f}x)")
            imb_l = lift[lift.dataset == name].imbalance.mean()
            imb_k = ref[ref.dataset == name].imbalance.mean()
            print(f"ivf {name}: " + "; ".join(line) + f"; imbalance {imb_l:.2f} vs {imb_k:.2f}")
        verdict["ivf"] = ok
    if os.path.exists(OUT["pq"]):
        p = pd.read_csv(OUT["pq"]).set_index("method")
        verdict["pq"] = bool(p.loc["lift", "mse"] <= 1.01 * p.loc["kmeans", "mse"]
                             and p.loc["lift", "recall_at_10"] >= p.loc["kmeans", "recall_at_10"] - 0.005)
        print(p.round(4).to_string())
    if os.path.exists(OUT["ctl"]):
        c = pd.read_csv(OUT["ctl"]).groupby(["k", "labels", "method"]).accuracy.mean().unstack()
        verdict["ctl"] = bool((c["lift"] >= c["kmeans"] - 0.005).all())
        print(c.round(4).to_string())
    if os.path.exists(OUT["topics"]):
        tp = pd.read_csv(OUT["topics"]).groupby("method")[["nmi", "ari"]].mean()
        verdict["topics"] = bool(tp.loc["lift", "nmi"] >= tp.loc["kmeans", "nmi"] - 0.005)
        print(tp.round(4).to_string())
    print("can replace k-means:", verdict)
    return verdict


if __name__ == "__main__":
    {"ivf": ivf, "pq": pq, "ctl": ctl, "topics": topics, "report": report}[sys.argv[1] if len(sys.argv) > 1 else "report"]()
