"""Can lift clustering replace k-means where machine-learning systems use k-means?

Lift clustering (experiments/lift_cluster.py, defaults fixed there: m = 32 neighbours, eta = 0.05, T = 20,
r = the median distance to the 16th neighbour, persistence merge to exactly k clusters) is dropped in
where four common pipelines call k-means, with nothing else changed and no retuning; a cluster's center
is the mean of its members.

    ivf     vector search (RAG retrieval): FAISS IndexIVFFlat, nlist = 1024, trained on the same 262,144-vector
            samples as the k-means reference (experiments/common.py; seeds 0 and 1) of SIFT1M and GloVe-1.2M; reference
            FAISS k-means with 25 iterations (its default; results/ivf_kmeans_reference.csv). Measures: vectors scanned per query at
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

Follow-up hypothesis (the author's, written after the ctl results and before the runs below): lift clustering
does better when the number of clusters equals the number of labels (k = L; ctl showed lift ahead only at
k = 100 with 100 labels). Tested on settings not yet seen, with the same lift defaults:
    data    MNIST and Fashion-MNIST (PCA to 50 dimensions fitted on the 60,000 training images; the 10,000 test
            images), 20 Newsgroups (LSA as in topics; a random 80/20 split) and scikit-learn's 8x8 digits (a
            random 80/20 split); budgets L = k in {10, 20, 50, 100, 200, 500, 1000} (digits: up to 200)
    H1      cluster-then-label as in ctl with k = L and L random labelled training points (5 draws; k-means seeds
            0-4): lift's mean test accuracy >= k-means's in at least 2/3 of the (data, L) settings, the seen
            (MNIST, 100) excluded
    H2      one label per cluster (low-budget active learning, as TypiClust, Hacohen et al. 2022, picks the points
            to label): lift labels each basin's lowest element (its representative), k-means each cluster's most
            typical element (largest inverse mean distance to its 20 nearest members); clusters take the label
            of their labelled element and a test image the label of its nearest training image's cluster.
            Holds when lift >= k-means in at least 2/3 of the settings ((MNIST, 100) excluded). Reported alongside:
            the same labelled sets used by a 1-nearest-neighbour classifier, and L random training points.

    python -m experiments.lift_tasks budget     # -> results/lift_tasks_budget.csv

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
OUT = {t: os.path.join(RESULTS, f"lift_tasks_{t}.csv") for t in ("ivf", "pq", "ctl", "topics", "budget")}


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
    from experiments.common import evaluate, load, prefix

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

    from experiments.common import load, prefix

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


# --------------------------------------------------------------------------------------------- k = L

BUDGETS = (10, 20, 50, 100, 200, 500, 1000)


def _split_data(name):
    """(train X, train y, test X, test y)."""
    from sklearn.datasets import fetch_openml, load_digits
    from sklearn.decomposition import PCA
    from sklearn.model_selection import train_test_split

    if name in ("mnist", "fashion"):
        m = fetch_openml("mnist_784" if name == "mnist" else "Fashion-MNIST", version=1,
                         data_home=os.path.join(DATA, "sklearn"), as_frame=False, parser="liac-arff")
        X, y = m.data.astype(np.float64) / 255.0, m.target.astype(int)
        pca = PCA(50, random_state=0).fit(X[:60_000])
        return pca.transform(X[:60_000]), y[:60_000], pca.transform(X[60_000:]), y[60_000:]
    if name == "news":
        from sklearn.datasets import fetch_20newsgroups
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.preprocessing import normalize

        d = fetch_20newsgroups(subset="all", remove=("headers", "footers", "quotes"), data_home=os.path.join(DATA, "sklearn"))
        T = TfidfVectorizer(sublinear_tf=True, stop_words="english", min_df=3).fit_transform(d.data)
        X, y = normalize(TruncatedSVD(100, random_state=0).fit_transform(T)), d.target
    else:
        d = load_digits()
        X, y = d.data.astype(np.float64), d.target
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=0, stratify=y)
    return Xtr, ytr, Xte, yte


def _typical(X, labels, k, K=20):
    """Per cluster, the member with the largest inverse mean distance to its K nearest members (TypiClust)."""
    import faiss

    out = np.empty(k, dtype=np.int64)
    for c in range(k):
        mem = np.flatnonzero(labels == c)
        if len(mem) <= 2:
            out[c] = mem[0]
            continue
        kk = min(K, len(mem) - 1)
        idx = faiss.IndexFlatL2(X.shape[1])
        Xm = np.ascontiguousarray(X[mem], dtype=np.float32)
        idx.add(Xm)
        D, _ = idx.search(Xm, kk + 1)
        out[c] = mem[np.argmax(1.0 / (np.sqrt(np.maximum(D[:, 1:], 0)).mean(1) + 1e-12))]
    return out


def budget(datasets=("mnist", "fashion", "news", "digits")):
    import faiss
    from sklearn.cluster import KMeans

    from experiments.lift_cluster import DEFAULTS, lift, merge, reference_radius

    rows = []
    for name in datasets:
        Xtr, ytr, Xte, yte = _split_data(name)
        X64 = np.ascontiguousarray(Xtr, dtype=np.float64)
        nn = faiss.IndexFlatL2(Xtr.shape[1])
        nn.add(Xtr.astype(np.float32))
        test_nn = nn.search(np.ascontiguousarray(Xte, dtype=np.float32), 1)[1][:, 0]
        D, I = knn_graph(X64)
        z = lift(D, I, reference_radius(D), DEFAULTS["T"], DEFAULTS["eta"])     # heights do not depend on k
        for L in BUDGETS:
            if L > len(Xtr) // 5:
                continue
            labels, reps = merge(z, I, L, tie=D.mean(1))
            kk = labels.max() + 1
            C = np.zeros((kk, Xtr.shape[1]))
            np.add.at(C, labels, X64)
            C /= np.bincount(labels, minlength=kk)[:, None]
            runs = [("lift", 0, C, labels, reps)]
            for seed in range(5):
                km = KMeans(L, random_state=seed).fit(X64)
                runs.append(("kmeans", seed, km.cluster_centers_, km.labels_, _typical(X64, km.labels_, L)))
            for method, seed, Cm, lab, rep in runs:
                k_m = lab.max() + 1
                for draw in range(5):                                 # H1: L random labels
                    lab_idx = np.random.default_rng(draw).choice(len(Xtr), L, replace=False)
                    cl = _cluster_label(lab, Cm, Xtr, ytr, lab_idx, k_m)
                    rows.append(dict(data=name, L=L, method=method, seed=seed, protocol="random labels", draw=draw,
                                     accuracy=float((cl[lab[test_nn]] == yte).mean()), clusters=k_m))
                # H2: one label per cluster, at its representative
                cl = np.full(k_m, -1)
                cl[lab[rep]] = ytr[rep]
                rows.append(dict(data=name, L=L, method=method, seed=seed, protocol="one per cluster", draw=0,
                                 accuracy=float((cl[lab[test_nn]] == yte).mean()), clusters=k_m))
                rows.append(dict(data=name, L=L, method=method, seed=seed, protocol="one per cluster, 1-NN", draw=0,
                                 accuracy=float((ytr[rep][_nearest(Xtr[rep], Xte)] == yte).mean()), clusters=k_m))
            for draw in range(5):                                     # reference: L random points, 1-NN
                pick = np.random.default_rng(100 + draw).choice(len(Xtr), L, replace=False)
                rows.append(dict(data=name, L=L, method="random", seed=0, protocol="one per cluster, 1-NN", draw=draw,
                                 accuracy=float((ytr[pick][_nearest(Xtr[pick], Xte)] == yte).mean()), clusters=L))
            df = pd.DataFrame(rows)
            df.to_csv(OUT["budget"], index=False)
            g = df[(df.data == name) & (df.L == L)].groupby(["protocol", "method"]).accuracy.mean().unstack()
            print(f"{name} L = k = {L}\n" + g.round(4).to_string(), flush=True)
    return pd.DataFrame(rows)


def _nearest(A, B):
    import faiss

    idx = faiss.IndexFlatL2(A.shape[1])
    idx.add(np.ascontiguousarray(A, dtype=np.float32))
    return idx.search(np.ascontiguousarray(B, dtype=np.float32), 1)[1][:, 0]


def budget_report():
    df = pd.read_csv(OUT["budget"])
    g = df.groupby(["protocol", "data", "L", "method"]).accuracy.mean().unstack()
    pd.set_option("display.width", 250)
    print(g.round(4).to_string())
    for proto, h in (("random labels", "H1"), ("one per cluster", "H2")):
        t = g.loc[proto].drop(index=("mnist", 100), errors="ignore")
        win = int((t["lift"] >= t["kmeans"]).sum())
        print(f"{h} ({proto}): lift >= k-means in {win}/{len(t)} (need {int(np.ceil(2 * len(t) / 3))}) -> {win >= 2 * len(t) / 3}")


# --------------------------------------------------------------------------------------------- verdict

def report():
    from experiments.common import IVF_REF as IVF_OUT, cost_at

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


def figure(out=None):
    """Where lift clustering stands: shape benchmarks, IVF search, and the k = L test."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

    from experiments.common import korean_font as _korean_font
    from experiments.common import FIG, GRID as GRIDLINE, INK, INK2, SERIES, SURFACE
    from experiments.common import IVF_REF as IVF_OUT
    from experiments.lift_cluster import OUT as EVAL_OUT

    plt.rcParams.update({"font.family": _korean_font(), "axes.unicode_minus": False, "figure.facecolor": SURFACE})
    col = {"lift": SERIES[0], "kmeans": INK, "ToMATo, kNN density": SERIES[2], "hdbscan (default)": SERIES[3],
           "ward": SERIES[1]}
    name = {"lift": "들어 올리기", "kmeans": "k-means", "ToMATo, kNN density": "ToMATo + kNN 밀도",
            "hdbscan (default)": "HDBSCAN (기본값)", "ward": "Ward (같은 이웃 그래프)"}
    fig = plt.figure(figsize=(17, 9.6))
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 1])

    def style(ax, title):
        ax.set_facecolor(SURFACE)
        ax.grid(True, color=GRIDLINE, lw=0.8)
        ax.tick_params(colors=INK2, labelsize=9)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(title, loc="left", fontsize=11, color=INK, fontweight="bold")

    # (1) general clustering benchmarks
    ax = fig.add_subplot(gs[0, :2])
    ev = pd.read_csv(EVAL_OUT)
    sets = ["moons", "circles", "aniso", "varied", "gmm-100000-8-20-1.5-5", "digits", "mnist50"]
    lab = ["반달 2개", "동심원 2개", "비스듬한\n덩어리 3개", "퍼짐이 다른\n덩어리 3개", "8차원 혼합\n10만 개", "숫자 8x8\n(64차원)",
           "MNIST\n(PCA 50차원)"]
    meths = ["lift", "ToMATo, kNN density", "kmeans", "hdbscan (default)", "ward"]
    w = 0.16
    for j, m in enumerate(meths):
        v = [ev[(ev.data == s) & (ev.method == m)].ari.mean() if ((ev.data == s) & (ev.method == m)).any() else np.nan
             for s in sets]
        ax.bar(np.arange(len(sets)) + (j - 2) * w, v, w * 0.92, color=col[m], label=name[m])
    ax.set_xticks(np.arange(len(sets)), lab, fontsize=9, color=INK2)
    ax.set_ylabel("정답과의 일치도 (ARI)", color=INK2)
    ax.set_ylim(-0.02, 1.25)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.legend(frameon=False, fontsize=8.5, ncol=5, loc="upper left", labelcolor=INK2)
    style(ax, "일반 군집 평가: 저차원 모양에는 강하고, 고차원에서는 뒤진다 (k는 정답 수)")

    # (2, 3) IVF search
    lift = pd.read_csv(OUT["ivf"])
    ref = pd.read_csv(IVF_OUT)
    for i, (ds, title) in enumerate((("sift", "IVF 검색, SIFT 100만"), ("glove", "IVF 검색, GloVe 118만"))):
        ax = fig.add_subplot(gs[0, 2 + i])
        for m, df in (("kmeans", ref[(ref.dataset == ds) & (ref.method == "faiss25")]), ("lift", lift[lift.dataset == ds])):
            g = df.groupby("nprobe")[["recall", "ndis"]].mean().reset_index()
            ax.plot(g.ndis, 100 * g.recall, "-o", ms=3.5, lw=1.8, color=col[m],
                    label="FAISS k-means (칸 1,024개)" if m == "kmeans" else
                    f"들어 올리기 (칸 {int(df.clusters.mean())}개)")
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1.0,)))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel("질의 하나가 비교한 벡터 수 (로그)", color=INK2)
        ax.set_ylabel("재현율@10 (%)", color=INK2)
        ax.legend(frameon=False, fontsize=8.5, loc="lower right", labelcolor=INK2)
        style(ax, title)

    # (4-7) k = L, one label per cluster
    b = pd.read_csv(OUT["budget"])
    g = b.groupby(["protocol", "data", "L", "method"]).accuracy.mean()
    cl = b[b.method == "lift"].groupby(["data", "L"]).clusters.first()
    for i, (ds, title) in enumerate((("mnist", "MNIST"), ("fashion", "Fashion-MNIST"), ("news", "20 Newsgroups"),
                                     ("digits", "숫자 8x8"))):
        ax = fig.add_subplot(gs[1, i])
        for m, ls in (("kmeans", "-"), ("lift", "-")):
            s = g.loc[("one per cluster", ds)].xs(m, level="method")
            ax.plot(s.index, 100 * s.values, ls, marker="o", ms=4, lw=1.8, color=col[m],
                    label="k-means + TypiClust 대표점" if m == "kmeans" else "들어 올리기 + 분지 최저점")
        r = g.loc[("one per cluster, 1-NN", ds)].xs("random", level="method")
        ax.plot(r.index, 100 * r.values, ":", marker="o", ms=3, lw=1.4, color=INK2, label="무작위로 뽑아 1-NN")
        cap = int(cl.loc[ds].max())
        ax.axvline(cap, color=SERIES[0], lw=1, ls="--")
        lo, hi = ax.get_ylim()
        ax.text(cap, hi - 0.01 * (hi - lo), f" 분지 최대 {cap}개", color=SERIES[0], fontsize=8.5, va="top")
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel("라벨 예산 = 군집 수", color=INK2)
        ax.set_ylabel("시험 정확도 (%)", color=INK2)
        if i == 0:
            ax.legend(frameon=False, fontsize=8.5, loc="lower right", labelcolor=INK2)
        style(ax, f"군집마다 라벨 1개: {title}")
    fig.suptitle("들어 올리기 군집: k-means를 대체할 수 있는가 (IVF·PQ·준지도 분류·주제 군집 0/4, 군집 수 = 라벨 수 가설 불성립)",
                 x=0.01, ha="left", fontsize=12.5, color=INK, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out = out or os.path.join(FIG, "fig21_lift_clustering.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


if __name__ == "__main__":
    {"ivf": ivf, "pq": pq, "ctl": ctl, "topics": topics, "report": report, "budget": budget,
     "budget_report": budget_report, "figure": lambda: print(figure())}[sys.argv[1] if len(sys.argv) > 1 else "report"]()
