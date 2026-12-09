"""Lift clustering with an exponential descent (the author's follow-up to the first evaluation).

The descent of an element grows with the share f of its m neighbours that are near in the lifted space.
Section 20 used it linearly (z += eta r (1 - 2 f)); here f is replaced by g(f) = (exp(beta f) - 1) /
(exp(beta) - 1), so that dense elements sink disproportionately and, the author expects, the basins
separate better. Everything else is as in lift_cluster (m = 32, r rule, eta = 0.05, T = 20, persistence
merge to k).

    beta        chosen on the three development mixtures of lift_cluster only, from {1, 2, 4, 8}: the largest mean
                ARI with k given (ties to the smaller beta); then fixed in BETA
    evaluation  the seven clustering sets of docs/results.md section 3 (ARI, number of basins before merging), and the five
                k-means replacement tests of sections 5-6 with their pre-registered criteria, against the
                same k-means references (their earlier runs are reused): IVF search (SIFT1M, GloVe-1.2M), PQ
                codebooks (SIFT1M), cluster-then-label (MNIST), topic clustering (20 Newsgroups), clusters =
                labels (H1, H2; MNIST, Fashion-MNIST, 20 Newsgroups, digits)

Pre-registered (before the runs): the exponential descent changes the verdict of sections 5-6 if it passes
any of the five replacement criteria that the linear lift failed; it is reported as improving lift
clustering if its mean ARI over the seven evaluation sets is above the linear lift's.

    python -m experiments.lift_exp develop | evaluate | tasks | report
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import pandas as pd

from experiments import lift_cluster as lc
from experiments import lift_tasks as lt

RESULTS = os.path.join(os.path.dirname(__file__), "results")
OUT = {t: os.path.join(RESULTS, f"lift_exp_{t}.csv") for t in ("dev", "eval", "ivf", "pq", "ctl", "topics", "budget")}
BETAS = (1.0, 2.0, 4.0, 8.0)
BETA = 4.0                                   # develop(): mean ARI 0.4929 (linear 0.4800; 1: 0.4772, 2: 0.4764, 8: 0.3610)
CACHE = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "ivf_cache")


def heights(X, beta, graph=None):
    X64 = np.ascontiguousarray(X, dtype=np.float64)
    D, I = graph if graph is not None else lc.knn_graph(X64)
    z = lc.lift(D, I, lc.reference_radius(D), lc.DEFAULTS["T"], lc.DEFAULTS["eta"], beta)
    return X64, D, I, z


def clusters(X64, D, I, z, k):
    labels, reps = lc.merge(z, I, k, tie=D.mean(1))
    kk = labels.max() + 1
    C = np.zeros((kk, X64.shape[1]))
    np.add.at(C, labels, X64)
    C /= np.bincount(labels, minlength=kk)[:, None]
    return C, labels, reps


def develop():
    rows = []
    for name in lc.DEV_SETS:
        X, y = lc.dataset(name)
        k = len(np.unique(y))
        graph = lc.knn_graph(np.ascontiguousarray(X, dtype=np.float64))
        for beta in (0.0,) + BETAS:
            X64, D, I, z = heights(X, beta, graph)
            _, labels, _ = clusters(X64, D, I, z, k)
            rows.append(dict(data=name, beta=beta, ari=lc.scores(y, labels)[0], basins=lc.n_minima(z, I, D.mean(1))))
    df = pd.DataFrame(rows)
    df.to_csv(OUT["dev"], index=False)
    print(df.pivot_table(index="beta", columns="data", values=["ari", "basins"]).round(3).to_string())
    m = df[df.beta > 0].groupby("beta").ari.mean()
    print("mean ARI by beta:\n" + m.round(4).to_string() + f"\nchosen beta = {m.idxmax()}")
    return df


def _beta():
    if BETA is None:
        raise SystemExit("fix BETA from develop() first")
    return BETA


def evaluate():
    beta = _beta()
    rows = []
    for name in lc.EVAL_SETS:
        X, y = lc.dataset(name)
        k = len(np.unique(y))
        graph = lc.knn_graph(np.ascontiguousarray(X, dtype=np.float64))
        for b in (0.0, beta):
            X64, D, I, z = heights(X, b, graph)
            _, labels, _ = clusters(X64, D, I, z, k)
            sizes = np.bincount(labels)
            rows.append(dict(data=name, beta=b, ari=lc.scores(y, labels)[0], nmi=lc.scores(y, labels)[1],
                             basins=lc.n_minima(z, I, D.mean(1)), largest_share=sizes.max() / len(labels)))
        print(pd.DataFrame(rows[-2:]).round(4).to_string(index=False), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT["eval"], index=False)
    return df


def _ivf_graph(name, seed):
    """The m-NN graph of a reference training sample, cached (it does not depend on beta)."""
    from experiments.common import prefix

    path = os.path.join(CACHE, f"{name}-s{seed}-knn32.npz")
    xt = np.load(prefix(name, seed) + "-xt.npy")
    if os.path.exists(path):
        g = np.load(path)
        return xt, (g["D"], g["I"])
    D, I = lc.knn_graph(np.ascontiguousarray(xt, dtype=np.float64))
    np.savez(path, D=D, I=I)
    return xt, (D, I)


def tasks(which=("topics", "ctl", "pq", "budget", "ivf")):
    beta = _beta()
    if "topics" in which:
        from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

        # the topics test of section 5 clusters all 18,846 posts
        from sklearn.datasets import fetch_20newsgroups
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.preprocessing import normalize

        d = fetch_20newsgroups(subset="all", remove=("headers", "footers", "quotes"), data_home=os.path.join(lt.DATA, "sklearn"))
        T = TfidfVectorizer(sublinear_tf=True, stop_words="english", min_df=3).fit_transform(d.data)
        X = normalize(TruncatedSVD(100, random_state=0).fit_transform(T))
        X64, D, I, z = heights(X, beta)
        _, labels, _ = clusters(X64, D, I, z, 20)
        pd.DataFrame([dict(method="lift_exp", beta=beta, nmi=normalized_mutual_info_score(d.target, labels),
                           ari=adjusted_rand_score(d.target, labels),
                           largest_share=np.bincount(labels).max() / len(labels))]).to_csv(OUT["topics"], index=False)
        print(pd.read_csv(OUT["topics"]).round(4).to_string(index=False), flush=True)
    if "ctl" in which:
        import faiss

        Xtr, ytr, Xte, yte = lt._mnist50()
        nn = faiss.IndexFlatL2(Xtr.shape[1])
        nn.add(Xtr.astype(np.float32))
        test_nn = nn.search(Xte.astype(np.float32), 1)[1][:, 0]
        X64, D, I, z = heights(Xtr, beta)
        rows = []
        for k in (10, 100):
            C, labels, _ = clusters(X64, D, I, z, k)
            kk = labels.max() + 1
            for n_lab in (100, 1000):
                for draw in range(5):
                    lab_idx = np.random.default_rng(draw).choice(len(Xtr), n_lab, replace=False)
                    cl = lt._cluster_label(labels, C, Xtr, ytr, lab_idx, kk)
                    rows.append(dict(k=k, method="lift_exp", labels=n_lab, draw=draw,
                                     accuracy=float((cl[labels[test_nn]] == yte).mean())))
        pd.DataFrame(rows).to_csv(OUT["ctl"], index=False)
        print(pd.DataFrame(rows).groupby(["k", "labels"]).accuracy.mean().round(4).to_string(), flush=True)
    if "pq" in which:
        import faiss

        from experiments.common import load, prefix

        xb, xq, gt = load("sift")
        xt = np.load(prefix("sift", 0) + "-xt.npy")[:65_536]
        M, d = 16, xb.shape[1]
        ds = d // M
        index = faiss.IndexPQ(d, M, 8)
        cents = np.zeros((M, 256, ds), dtype=np.float32)
        t0 = time.perf_counter()
        for s in range(M):
            X64, D, I, z = heights(xt[:, s * ds:(s + 1) * ds], beta)
            C, _, _ = clusters(X64, D, I, z, 256)
            cents[s, :len(C)] = C
            if len(C) < 256:
                cents[s, len(C):] = C[-1]
        secs = time.perf_counter() - t0
        faiss.copy_array_to_vector(cents.ravel(), index.pq.centroids)
        index.is_trained = True
        index.add(xb)
        mse = float(((index.pq.decode(index.pq.compute_codes(xb)) - xb) ** 2).sum(1).mean())
        _, Iq = index.search(xq, 10)
        recall = float(np.mean([len(np.intersect1d(Iq[i], gt[i])) for i in range(len(xq))]) / 10)
        pd.DataFrame([dict(method="lift_exp", beta=beta, train_seconds=secs, mse=mse, recall_at_10=recall)]).to_csv(
            OUT["pq"], index=False)
        print(pd.read_csv(OUT["pq"]).round(4).to_string(index=False), flush=True)
    if "budget" in which:
        rows = []
        for name in ("mnist", "fashion", "news", "digits"):
            import faiss

            Xtr, ytr, Xte, yte = lt._split_data(name)
            nn = faiss.IndexFlatL2(Xtr.shape[1])
            nn.add(Xtr.astype(np.float32))
            test_nn = nn.search(np.ascontiguousarray(Xte, dtype=np.float32), 1)[1][:, 0]
            X64, D, I, z = heights(Xtr, beta)
            for L in lt.BUDGETS:
                if L > len(Xtr) // 5:
                    continue
                C, lab, rep = clusters(X64, D, I, z, L)
                k_m = lab.max() + 1
                for draw in range(5):
                    lab_idx = np.random.default_rng(draw).choice(len(Xtr), L, replace=False)
                    cl = lt._cluster_label(lab, C, Xtr, ytr, lab_idx, k_m)
                    rows.append(dict(data=name, L=L, method="lift_exp", protocol="random labels", draw=draw,
                                     accuracy=float((cl[lab[test_nn]] == yte).mean()), clusters=k_m))
                cl = np.full(k_m, -1)
                cl[lab[rep]] = ytr[rep]
                rows.append(dict(data=name, L=L, method="lift_exp", protocol="one per cluster", draw=0,
                                 accuracy=float((cl[lab[test_nn]] == yte).mean()), clusters=k_m))
            print(name, "done", flush=True)
        pd.DataFrame(rows).to_csv(OUT["budget"], index=False)
    if "ivf" in which:
        from experiments.common import evaluate as ivf_eval, load

        rows = []
        for name in ("sift", "glove"):
            xb, xq, gt = load(name)
            for seed in (0, 1):
                xt, graph = _ivf_graph(name, seed)
                t0 = time.perf_counter()
                X64, D, I, z = heights(xt, beta, graph)
                C, labels, _ = clusters(X64, D, I, z, 1024)
                secs = time.perf_counter() - t0
                sizes = np.bincount(labels)
                for r in ivf_eval(xb, xq, gt, C.astype(np.float32)):
                    rows.append(dict(dataset=name, seed=seed, method="lift_exp", beta=beta, lift_seconds=secs,
                                     clusters=len(sizes), train_max_cluster=int(sizes.max()), **r))
                print(name, seed, f"clusters {len(sizes)}, largest {sizes.max()}", flush=True)
                pd.DataFrame(rows).to_csv(OUT["ivf"], index=False)


def report():
    from experiments.common import IVF_REF as IVF_OUT, cost_at

    if os.path.exists(OUT["eval"]):
        e = pd.read_csv(OUT["eval"])
        print(e.pivot_table(index="data", columns="beta", values=["ari", "basins", "largest_share"]).round(3).to_string())
        m = e.groupby("beta").ari.mean()
        print(f"mean ARI over the seven sets: linear {m.iloc[0]:.4f}, exponential {m.iloc[1]:.4f} "
              f"-> improves lift: {m.iloc[1] > m.iloc[0]}")
    verdict = {}
    if os.path.exists(OUT["ivf"]):
        li = pd.read_csv(OUT["ivf"])
        ref = pd.read_csv(IVF_OUT)
        ok = True
        for name in ("sift", "glove"):
            for t in (0.90, 0.95):
                cl = np.mean([cost_at(g, t) for _, g in li[li.dataset == name].groupby("seed")])
                ck = np.mean([cost_at(g, t) for _, g in ref[(ref.dataset == name) & (ref.method == "faiss25")].groupby("seed")])
                ok &= cl <= 1.01 * ck
                print(f"ivf {name} recall {t}: lift_exp {cl:,.0f} vs k-means {ck:,.0f} ({cl / ck:.2f}x), "
                      f"lists {li[li.dataset == name].clusters.mean():.0f}")
        verdict["ivf"] = bool(ok)
    if os.path.exists(OUT["pq"]):
        p = pd.read_csv(OUT["pq"]).iloc[0]
        k = pd.read_csv(lt.OUT["pq"]).set_index("method").loc["kmeans"]
        verdict["pq"] = bool(p.mse <= 1.01 * k.mse and p.recall_at_10 >= k.recall_at_10 - 0.005)
        print(f"pq: lift_exp mse {p.mse:,.0f} recall {p.recall_at_10:.4f} vs k-means {k.mse:,.0f} {k.recall_at_10:.4f}")
    if os.path.exists(OUT["ctl"]):
        c = pd.read_csv(OUT["ctl"]).groupby(["k", "labels"]).accuracy.mean()
        k = pd.read_csv(lt.OUT["ctl"])
        k = k[k.method == "kmeans"].groupby(["k", "labels"]).accuracy.mean()
        verdict["ctl"] = bool((c >= k - 0.005).all())
        print(pd.DataFrame({"kmeans": k, "lift_exp": c}).round(4).to_string())
    if os.path.exists(OUT["topics"]):
        t = pd.read_csv(OUT["topics"]).iloc[0]
        k = pd.read_csv(lt.OUT["topics"])
        k = k[k.method == "kmeans"].nmi.mean()
        verdict["topics"] = bool(t.nmi >= k - 0.005)
        print(f"topics: lift_exp NMI {t.nmi:.4f} (largest cluster {t.largest_share:.0%}) vs k-means {k:.4f}")
    if os.path.exists(OUT["budget"]):
        b = pd.read_csv(OUT["budget"]).groupby(["protocol", "data", "L"]).accuracy.mean()
        kb = pd.read_csv(lt.OUT["budget"])
        kb = kb[kb.method == "kmeans"].groupby(["protocol", "data", "L"]).accuracy.mean()
        for proto, h in (("random labels", "H1"), ("one per cluster", "H2")):
            a = b.loc[proto].drop(index=("mnist", 100), errors="ignore")
            kk = kb.loc[proto].reindex(a.index)
            win = int((a >= kk).sum())
            verdict[h] = win >= 2 * len(a) / 3
            print(f"{h}: lift_exp >= k-means in {win}/{len(a)}")
        cl = pd.read_csv(OUT["budget"]).groupby("data").clusters.max()
        print("largest number of clusters lift_exp could make:", cl.to_dict())
    print("criteria passed:", verdict)
    return verdict


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "report"
    {"develop": develop, "evaluate": evaluate, "tasks": tasks, "report": report}[cmd]()
