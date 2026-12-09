"""Lift clustering on data that keeps arriving: an incremental neighbour graph, warm-started heights,
and shaving from the top (the author's proposals), against the usual stream clusterers.

Streams (low dimension, the setting where lift is at home; section 20.8)
    synth-2d, synth-5d   30 batches of 1,000 points, seeds 0 and 1: A persistent and dense (sd 0.6), B persistent and
                         sparse (sd 1.6), C drifting (its center moves 6 units over the stream), D emerging (from batch
                         10), E transient (batches 5-14 only), and 10 % uniform background noise; the window is the last
                         H = 5 batches, the truth at a batch is the generating cluster of every window point (noise apart)
    mnist-umap5          MNIST embedded by UMAP in 5 dimensions (n_neighbors 15, min_dist 0, fitted once on all 70,000
                         images); 20 batches of 2,000 images, digits 0-4 from the start and digit 5, 6, 7, 8, 9 added at
                         batches 4, 7, 10, 13, 16; no forgetting (the window is the whole stream so far)
Methods (the ones that take k get the true number of active clusters k_t at every batch)
    lift-inc         the incremental lift: the new batch is searched among the window (FAISS, exact), existing points
                     take a new point into their m = 32 neighbours when it is nearer than their farthest one, points
                     leaving the window are dropped from the lists and the lists left short are searched again;
                     heights start from the previous ones (a new point from its neighbours' mean) and take 5 lifting
                     steps; persistence merge to k_t; then shaving from the top: a point whose kNN density is below
                     0.2 of its basin's peak density is noise
    lift-inc-noshave the same without the shaving
    lift-recompute   lift from scratch on the window at every batch (exact graph, 20 steps, merge, same shaving)
    tomato           ToMATo with a kNN density on the window, from scratch (k_t)
    kmeans-warm      k-means on the window from the previous centers (a center added at the window point farthest from
                     the centers when k_t grows, the emptiest center dropped when it shrinks)
    minibatch        scikit-learn MiniBatchKMeans.partial_fit on every batch, k = the largest k_t of the stream
    hdbscan          HDBSCAN on the window from scratch, min_cluster_size 2 % of the window
    denstream        river's DenStream on every point (epsilon = the median distance to the 16th neighbour in the first
                     batch, the other parameters river's defaults); its offline clustering is run once per batch and
                     the window assigned to the closest cluster center, as its predict_one does
Measures at every batch: ARI on the window's non-noise points (a method's noise label counts as one cluster); update
time; churn, the share of points in both this and the previous window whose label changed (labels matched between the
two batches first); and, for every emerging cluster, the first batch at which one predicted cluster holds at least
half of the cluster's window points with at least 80 % purity (detection delay in batches).

Pre-registered criterion (fixed before the runs). lift-inc is useful for data that keeps changing on a stream when,
averaged over the batches (and the seeds),
    (i)   its update time is at most 0.5x lift-recompute's,
    (ii)  its ARI is at least kmeans-warm's - 0.01,
    (iii) its churn is at most kmeans-warm's,
    (iv)  its mean detection delay is at most kmeans-warm's;
it holds when all four hold on at least 2 of the 3 streams. The other methods are reported alongside.

Disclosure: before this criterion was committed, a smoke test ran the first 12 batches of synth-2d-s0 to check the
code; in it lift-inc took 0.058 s per batch against lift-recompute's 0.041 s (a 5,000-point window is cheap to redo).
The design was not changed after it.

    python -m experiments.lift_stream run | report
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import pandas as pd
from numba import njit

from experiments import lift_cluster as lc

RESULTS = os.path.join(os.path.dirname(__file__), "results")
OUT = os.path.join(RESULTS, "lift_stream.csv")
DET = os.path.join(RESULTS, "lift_stream_detection.csv")
M, ALPHA, T_WARM, H = 32, 0.2, 5, 5
METHODS = ("lift-inc", "lift-inc-noshave", "lift-recompute", "tomato", "kmeans-warm", "minibatch", "hdbscan", "denstream")


# --------------------------------------------------------------------------------------------- streams

def synth(d, seed, n_batches=30, per=1000):
    rng = np.random.default_rng(seed)
    base = rng.uniform(-12, 12, size=(5, d))
    sd = np.array([0.6, 1.6, 0.9, 0.9, 0.9])
    drift = rng.normal(size=d)
    drift *= 6.0 / np.linalg.norm(drift)
    batches = []
    for t in range(n_batches):
        active = [0, 1, 2] + ([3] if t >= 10 else []) + ([4] if 5 <= t <= 14 else [])
        n_noise = int(0.1 * per)
        lab = rng.choice(active, size=per - n_noise)
        centers = base.copy()
        centers[2] = base[2] + drift * t / (n_batches - 1)
        X = centers[lab] + rng.normal(size=(len(lab), d)) * sd[lab][:, None]
        noise = rng.uniform(-16, 16, size=(n_noise, d))
        batches.append((np.vstack([X, noise]), np.concatenate([lab, np.full(n_noise, -1)])))
    return batches, {3: 10}, H


def mnist_stream(n_batches=20, per=2000):
    import umap

    from experiments.lift_tasks import _split_data

    Xtr, ytr, Xte, yte = _split_data("mnist")
    X, y = np.vstack([Xtr, Xte]), np.concatenate([ytr, yte])
    E = umap.UMAP(n_neighbors=15, min_dist=0.0, n_components=5, random_state=0).fit_transform(X)
    start = {0: 0, 1: 0, 2: 0, 3: 0, 4: 0, 5: 4, 6: 7, 7: 10, 8: 13, 9: 16}
    rng = np.random.default_rng(0)
    pools = {c: list(rng.permutation(np.flatnonzero(y == c))) for c in range(10)}
    batches = []
    for t in range(n_batches):
        active = [c for c in range(10) if start[c] <= t]
        lab = rng.choice(active, size=per)
        idx = np.array([pools[c].pop() for c in lab])
        batches.append((E[idx].astype(np.float64), y[idx]))
    return batches, {c: s for c, s in start.items() if s > 0}, None


# --------------------------------------------------------------------------------------------- incremental lift

@njit(cache=True)
def _reverse(I, D, new_rows, cand_I, cand_D, n_old):
    """Existing point j takes new point q into its list when q is nearer than j's farthest neighbour."""
    for a in range(len(new_rows)):
        q = new_rows[a]
        for b in range(cand_I.shape[1]):
            j = cand_I[a, b]
            if j < 0 or j >= n_old:
                continue
            w = 0
            for c in range(1, I.shape[1]):
                if D[j, c] > D[j, w]:
                    w = c
            if cand_D[a, b] < D[j, w]:
                dup = False
                for c in range(I.shape[1]):
                    if I[j, c] == q:
                        dup = True
                if not dup:
                    I[j, w] = q
                    D[j, w] = cand_D[a, b]


def _search(P, rows, m):
    import faiss

    idx = faiss.IndexFlatL2(P.shape[1])
    idx.add(np.ascontiguousarray(P, dtype=np.float32))
    Dq, Iq = idx.search(np.ascontiguousarray(P[rows], dtype=np.float32), m + 1)
    out_I = np.full((len(rows), m), -1, dtype=np.int64)
    out_D = np.full((len(rows), m), np.inf)
    for a, r in enumerate(rows):
        keep = Iq[a] != r
        ii, dd = Iq[a][keep][:m], Dq[a][keep][:m]
        out_I[a, :len(ii)] = ii
        out_D[a, :len(dd)] = np.sqrt(np.maximum(dd, 0))
    return out_I, out_D


def _labels(P, D, I, z, k, alpha):
    labels, reps = lc.merge(z, I, k, tie=D.mean(1))
    if alpha > 0:
        dens = 1.0 / (D.mean(1) + 1e-300)
        labels = np.where(dens < alpha * dens[reps][labels], -1, labels)
    return labels


class LiftStream:
    def __init__(self, m=M, alpha=ALPHA, steps=T_WARM):
        self.m, self.alpha, self.steps = m, alpha, steps
        self.P = None

    def update(self, Xb, t, k, expire_before=None):
        m = self.m
        if self.P is None:                                       # first batch: from scratch
            self.P, self.birth = Xb.copy(), np.full(len(Xb), t)
            self.I, self.D = _search(self.P, np.arange(len(Xb)), m)
            self.z = np.zeros(len(Xb))
            steps = lc.DEFAULTS["T"]
        else:
            steps = self.steps
            if expire_before is not None:                        # points leaving the window
                keep = self.birth >= expire_before
                if not keep.all():
                    new_id = np.cumsum(keep) - 1
                    I = np.where(self.I >= 0, self.I, 0)
                    valid = (self.I >= 0) & keep[I]
                    self.I = np.where(valid, new_id[I], -1)[keep]
                    self.D = np.where(valid, self.D, np.inf)[keep]
                    self.P, self.birth, self.z = self.P[keep], self.birth[keep], self.z[keep]
            n_old = len(self.P)
            self.P = np.vstack([self.P, Xb])
            self.birth = np.concatenate([self.birth, np.full(len(Xb), t)])
            new_rows = np.arange(n_old, len(self.P))
            cI, cD = _search(self.P, new_rows, m)
            self.I = np.vstack([self.I, cI])
            self.D = np.vstack([self.D, cD])
            _reverse(self.I, self.D, new_rows, cI, cD, n_old)
            short = np.flatnonzero((self.I[:n_old] < 0).any(1))   # lists that lost neighbours
            if len(short):
                sI, sD = _search(self.P, short, m)
                self.I[short], self.D[short] = sI, sD
            zn = np.array([self.z[[j for j in row if 0 <= j < n_old]].mean() if (row[(row >= 0) & (row < n_old)]).size
                           else 0.0 for row in cI])
            self.z = np.concatenate([self.z, zn])
        r = lc.reference_radius(self.D)
        D2 = np.ascontiguousarray(self.D * self.D)
        f = np.empty(len(self.P))
        for _ in range(steps):
            lc._near_share(D2, np.ascontiguousarray(self.I), self.z, r * r, f)
            self.z += lc.DEFAULTS["eta"] * r * (1.0 - 2.0 * f)
            self.z -= self.z.mean()
        return _labels(self.P, self.D, self.I, self.z, k, self.alpha)


def lift_recompute(P, k, alpha=ALPHA):
    D, I = lc.knn_graph(P)
    z = lc.lift(D, I, lc.reference_radius(D), lc.DEFAULTS["T"], lc.DEFAULTS["eta"])
    return _labels(P, D, I, z, k, alpha)


def tomato(P, k):
    D, I = lc.knn_graph(P)
    return lc.merge(np.log(D.mean(1) + 1e-300), I, k)[0]


# --------------------------------------------------------------------------------------------- measures

def _match(prev, cur):
    """Map current labels onto previous ones (maximum overlap) and return the mapped current labels."""
    from scipy.optimize import linear_sum_assignment

    pu, cu = np.unique(prev), np.unique(cur)
    M_ = np.zeros((len(cu), len(pu)))
    pi, ci = np.searchsorted(pu, prev), np.searchsorted(cu, cur)
    np.add.at(M_, (ci, pi), 1)
    r, c = linear_sum_assignment(-M_)
    mapping = {cu[a]: pu[b] for a, b in zip(r, c)}
    nxt = (max(pu.max(), cu.max()) + 1) if len(pu) else 0
    out = np.empty_like(cur)
    for v in cu:
        if v not in mapping:
            mapping[v] = nxt
            nxt += 1
    for a, v in enumerate(cur):
        out[a] = mapping[v]
    return out


def _detected(pred, truth, c):
    sel = truth == c
    if sel.sum() == 0:
        return False
    vals, cnt = np.unique(pred[sel], return_counts=True)
    best = vals[np.argmax(cnt)]
    if best == -1:
        return False
    coverage = cnt.max() / sel.sum()
    purity = cnt.max() / (pred == best).sum()
    return coverage >= 0.5 and purity >= 0.8


# --------------------------------------------------------------------------------------------- run

def run_stream(name, batches, emerging, window):
    from river.cluster import DenStream
    from sklearn.cluster import HDBSCAN, KMeans, MiniBatchKMeans

    def window_of(t):
        lo = 0 if window is None else max(0, t - window + 1)
        yw = np.concatenate([b[1] for b in batches[lo:t + 1]])
        return lo, len(np.unique(yw[yw >= 0]))

    k_max = max(window_of(t)[1] for t in range(len(batches)))
    ls, ls0 = LiftStream(), LiftStream(alpha=0.0)
    mbk = MiniBatchKMeans(k_max, random_state=0, n_init=3)
    D0, _ = lc.knn_graph(batches[0][0])
    den = DenStream(epsilon=float(lc.reference_radius(D0)), n_samples_init=len(batches[0][0]),
                    stream_speed=len(batches[0][0]))
    C_prev = None
    rows, det = [], []
    prev = {}
    detected = {}
    for t in range(len(batches)):
        lo = 0 if window is None else max(0, t - window + 1)
        Xw = np.vstack([b[0] for b in batches[lo:t + 1]])
        yw = np.concatenate([b[1] for b in batches[lo:t + 1]])
        bid = np.concatenate([np.full(len(b[0]), s) for s, b in zip(range(lo, t + 1), batches[lo:t + 1])])
        k = len(np.unique(yw[yw >= 0]))
        Xb = batches[t][0]
        preds, secs = {}, {}
        t0 = time.perf_counter(); preds["lift-inc"] = ls.update(Xb, t, k, expire_before=lo); secs["lift-inc"] = time.perf_counter() - t0
        t0 = time.perf_counter(); preds["lift-inc-noshave"] = ls0.update(Xb, t, k, expire_before=lo); secs["lift-inc-noshave"] = time.perf_counter() - t0
        t0 = time.perf_counter(); preds["lift-recompute"] = lift_recompute(Xw, k); secs["lift-recompute"] = time.perf_counter() - t0
        t0 = time.perf_counter(); preds["tomato"] = tomato(Xw, k); secs["tomato"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        if C_prev is None:
            km = KMeans(k, random_state=0, n_init=3).fit(Xw)
        else:
            C = C_prev.copy()
            while len(C) < k:
                dmin = ((Xw[:, None, :] - C[None]) ** 2).sum(2).min(1)
                C = np.vstack([C, Xw[np.argmax(dmin)]])
            while len(C) > k:
                cnt = np.bincount(((Xw[:, None, :] - C[None]) ** 2).sum(2).argmin(1), minlength=len(C))
                C = np.delete(C, np.argmin(cnt), axis=0)
            km = KMeans(k, init=C, n_init=1).fit(Xw)
        C_prev = km.cluster_centers_
        preds["kmeans-warm"] = km.labels_
        secs["kmeans-warm"] = time.perf_counter() - t0
        t0 = time.perf_counter(); mbk.partial_fit(Xb); preds["minibatch"] = mbk.predict(Xw); secs["minibatch"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        preds["hdbscan"] = HDBSCAN(min_cluster_size=max(5, int(0.02 * len(Xw))), copy=True).fit_predict(Xw)
        secs["hdbscan"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        for x in Xb:
            den.learn_one(dict(enumerate(x)))
        # river's predict_one re-runs the offline DBSCAN of the micro-clusters on every call; run it once per batch and
        # assign the window to the closest resulting cluster center, as predict_one does
        den.predict_one(dict(enumerate(Xb[0])))
        if getattr(den, "clusters", None):
            keys = list(den.clusters)
            Cd = np.array([[den.clusters[q].center[j] for j in range(Xw.shape[1])] for q in keys])
            preds["denstream"] = np.array(keys)[((Xw[:, None, :] - Cd[None]) ** 2).sum(2).argmin(1)]
        else:
            preds["denstream"] = np.zeros(len(Xw), dtype=np.int64)
        secs["denstream"] = time.perf_counter() - t0
        sel = yw >= 0
        for mth in METHODS:
            p = np.asarray(preds[mth])
            churn = np.nan
            if mth in prev:                                    # points in both windows: batches lo .. t-1, same order
                pid, plab = prev[mth]
                pl, pc = plab[pid >= lo], p[bid <= t - 1]
                if len(pl):
                    churn = float((_match(pl, pc) != pl).mean())
            prev[mth] = (bid, p)
            rows.append(dict(stream=name, batch=t, method=mth, k=k, ari=lc.scores(yw[sel], p[sel])[0], seconds=secs[mth],
                             churn=churn, clusters=len(np.unique(p[p >= 0])), noise_share=float((p < 0).mean())))
            for c, start in emerging.items():
                key = (mth, c)
                if t >= start and key not in detected and _detected(p, yw, c):
                    detected[key] = t - start
        print(name, t, " ".join(f"{m_[:10]}:{rows[-len(METHODS) + i]['ari']:.2f}" for i, m_ in enumerate(METHODS)), flush=True)
    for mth in METHODS:
        for c, start in emerging.items():
            det.append(dict(stream=name, method=mth, cluster=c, delay=detected.get((mth, c), len(batches) - start)))
    return rows, det


def run():
    rows, det = [], []
    streams = [(f"synth-{d}d-s{s}", synth(d, s)) for d in (2, 5) for s in (0, 1)] + [("mnist-umap5", mnist_stream())]
    for name, (batches, emerging, window) in streams:
        r, d_ = run_stream(name, batches, emerging, window)
        rows += r
        det += d_
        pd.DataFrame(rows).to_csv(OUT, index=False)
        pd.DataFrame(det).to_csv(DET, index=False)
    return report()


def report():
    df = pd.read_csv(OUT)
    det = pd.read_csv(DET)
    df["family"] = df.stream.str.replace(r"-s\d$", "", regex=True)
    det["family"] = det.stream.str.replace(r"-s\d$", "", regex=True)
    pd.set_option("display.width", 250)
    agg = df.groupby(["family", "method"]).agg(ari=("ari", "mean"), seconds=("seconds", "mean"), churn=("churn", "mean"),
                                                noise=("noise_share", "mean")).join(
        det.groupby(["family", "method"]).delay.mean())
    print(agg.round(4).to_string())
    passed = 0
    for fam in agg.index.get_level_values(0).unique():
        a = agg.loc[fam]
        c1 = a.loc["lift-inc", "seconds"] <= 0.5 * a.loc["lift-recompute", "seconds"]
        c2 = a.loc["lift-inc", "ari"] >= a.loc["kmeans-warm", "ari"] - 0.01
        c3 = a.loc["lift-inc", "churn"] <= a.loc["kmeans-warm", "churn"]
        c4 = a.loc["lift-inc", "delay"] <= a.loc["kmeans-warm", "delay"]
        ok = bool(c1 and c2 and c3 and c4)
        passed += ok
        print(f"{fam}: time {bool(c1)}, ARI {bool(c2)}, churn {bool(c3)}, detection {bool(c4)} -> {ok}")
    print(f"useful on {passed}/3 streams (need 2) -> {passed >= 2}")
    return agg


def figure(out=None):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from experiments.accelerators_markov import _korean_font
    from experiments.analyze_markov_tail import FIG, GRID as GRIDLINE, INK, INK2, SERIES, SURFACE

    plt.rcParams.update({"font.family": _korean_font(), "axes.unicode_minus": False, "figure.facecolor": SURFACE})
    df = pd.read_csv(OUT)
    df["family"] = df.stream.str.replace(r"-s\d$", "", regex=True)
    show = {"lift-inc": ("증분 들어 올리기", SERIES[0], "-"), "lift-recompute": ("들어 올리기, 매번 처음부터", SERIES[0], ":"),
            "kmeans-warm": ("k-means warm start", INK, "-"), "tomato": ("ToMATo, 매번 처음부터", SERIES[2], "-"),
            "hdbscan": ("HDBSCAN, 매번 처음부터", SERIES[3], "-")}
    panels = [("synth-2d", "ari", "합성 2차원: 정답 일치도 (ARI)"), ("synth-5d", "ari", "합성 5차원: 정답 일치도"),
              ("mnist-umap5", "ari", "MNIST UMAP 5차원 (누적): 정답 일치도"), ("mnist-umap5", "seconds", "MNIST: 묶음당 갱신 시간 (초, 로그)")]
    fig, axes = plt.subplots(1, 4, figsize=(19, 4.6))
    for ax, (fam, col, title) in zip(axes, panels):
        g = df[df.family == fam].groupby(["method", "batch"])[col].mean()
        for m, (lab, c, ls) in show.items():
            s = g.loc[m]
            ax.plot(s.index, s.values, ls, color=c, lw=1.8, label=lab)
        if col == "seconds":
            from matplotlib.ticker import FuncFormatter, NullFormatter

            ax.set_yscale("log")
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            ax.yaxis.set_minor_formatter(NullFormatter())
        from matplotlib.ticker import MaxNLocator

        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_xlabel("묶음", color=INK2)
        ax.set_title(title, loc="left", fontsize=10.5, color=INK, fontweight="bold")
        ax.set_facecolor(SURFACE)
        ax.grid(True, color=GRIDLINE, lw=0.8)
        ax.tick_params(colors=INK2, labelsize=9)
        for sp in ax.spines.values():
            sp.set_visible(False)
    axes[0].axvline(10, color=INK2, lw=0.8, ls="--")
    axes[0].text(10.3, axes[0].get_ylim()[0] + 0.02, "새 군집 등장", color=INK2, fontsize=8.5)
    fig.legend(*axes[3].get_legend_handles_labels(), loc="lower center", ncol=5, frameon=False, fontsize=9.5, labelcolor=INK2)
    fig.suptitle("데이터가 계속 들어올 때: 증분 들어 올리기는 사전 기준 0/3 (창이 클 때만 다시 계산보다 빠르고, 정확도·라벨 흔들림은 ToMATo·k-means에 밀림)",
                 x=0.01, ha="left", fontsize=11.5, color=INK, fontweight="bold")
    fig.tight_layout(rect=(0, 0.07, 1, 0.92))
    out = out or os.path.join(FIG, "fig22_lift_stream.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


if __name__ == "__main__":
    {"run": run, "report": report, "figure": lambda: print(figure())}[sys.argv[1] if len(sys.argv) > 1 else "report"]()
