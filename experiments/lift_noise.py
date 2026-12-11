"""Realistic noise: does LiftClust find noise as well as the standard outlier detectors? (pre-registered)

Up to now "noise" was points drawn uniformly over a box. That is unrealistic both ways: in 2-D about a quarter of it
falls inside the clusters, and in high dimension it is so sparse that any density score finds it. Here the noise
takes the forms real data has. The control condition is the uniform box used so far, and the control methods are
the standard outlier detectors.

Data: five Gaussian clusters of 20000, 5000, 1000, 500 and 200 points (unit sd, means uniform in [-10, 10]^d; the
generator of section 8) in d = 2 and 10, seeds 0 and 1, plus 10 % noise (2,670 points) of one kind
    uniform    uniform over the clusters' bounding box (the control condition; sections 8-10)
    halo       outliers around the clusters: a cluster drawn in proportion to its size, then its mean + N(0, 3^2 I)
               (measurement error, a wide halo)
    bridge     points between two clusters: two distinct clusters drawn in proportion to size, a uniform point on
               the segment between their means + N(0, 0.5^2 I) (transitional, mixed items)
    junk       89 tight groups of 30 points (sd 0.1) at uniform places in the box (duplicates, bursts of spam,
               sensor glitches: dense but tiny)
    corrupt    copies of random cluster points with a fifth of their coordinates (at least one) replaced by uniform
               values over the box (corrupted fields)
and a real case, mnist+fashion: 20,000 MNIST digits (PCA to 50 dimensions fitted on them) with 2,000 Fashion-MNIST
images projected by the same PCA (items from another source mixed in).

Methods (each gives a noise score, higher = more noise-like)
    LiftClust density ratio   -(kNN density / density at the basin's peak), the shaving LiftStream uses; lift with
                              the defaults and the merge to the true number of clusters
    LiftClust height          the lifted height z (the flat cut)
    control: kNN distance     mean distance to the 32 nearest neighbours (the same graph; what the density ratio
                              divides)
    control: LOF              scikit-learn LocalOutlierFactor, 32 neighbours
    control: Isolation Forest scikit-learn IsolationForest, defaults, random_state 0
    control: HDBSCAN GLOSH    hdbscan's outlier_scores_, min_cluster_size 32
Measures: AUROC and average precision of the score for noise against cluster points; and, cutting exactly as many
points as there is noise (highest scores first, ties to the larger mean neighbour distance), J = (share kept of the
worst-kept cluster) - (share of the noise kept). Differences reported: each LiftClust score against the best control
method in the same setting, and every method against its own result on the uniform control condition (same d, seed).

Criterion (fixed before the run): the LiftClust density ratio is a competitive noise detector when its AUROC is at
least (best control AUROC - 0.01) in at least 8 of the 11 settings (5 kinds x 2 dimensions, seeds averaged, and
mnist+fashion).
Expected: all density scores do well on uniform and corrupt noise in 10-D and on far halo points; junk groups are dense
and should fool every density score (Isolation Forest may catch some); bridges have moderate density, and the
per-basin normalisation of the density ratio may help there against the plain kNN distance; mnist+fashion is open.

    python -m experiments.lift_noise run | report | figure
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import pandas as pd

from experiments import lift_cluster as lc

RESULTS = os.path.join(os.path.dirname(__file__), "results")
OUT = os.path.join(RESULTS, "lift_noise.csv")
KINDS = ("uniform", "halo", "bridge", "junk", "corrupt")
SIZES = (20000, 5000, 1000, 500, 200)
LIFT = ("LiftClust density ratio", "LiftClust height")
CONTROLS = ("kNN distance", "LOF", "Isolation Forest", "HDBSCAN GLOSH")


def synthetic(kind, d, seed):
    rng = np.random.default_rng(seed)
    means = rng.uniform(-10, 10, size=(len(SIZES), d))
    X = np.vstack([means[c] + rng.normal(size=(s, d)) for c, s in enumerate(SIZES)])
    y = np.repeat(np.arange(len(SIZES)), SIZES)
    lo, hi = X.min(0), X.max(0)
    n = int(0.1 * len(X))
    w = np.array(SIZES) / sum(SIZES)
    rng = np.random.default_rng([seed, KINDS.index(kind)])
    if kind == "uniform":
        N = rng.uniform(lo, hi, size=(n, d))
    elif kind == "halo":
        N = means[rng.choice(len(SIZES), n, p=w)] + 3.0 * rng.normal(size=(n, d))
    elif kind == "bridge":
        a = rng.choice(len(SIZES), n, p=w)
        b = rng.choice(len(SIZES), n, p=w)
        while (a == b).any():
            same = a == b
            b[same] = rng.choice(len(SIZES), same.sum(), p=w)
        t = rng.uniform(size=(n, 1))
        N = means[a] + t * (means[b] - means[a]) + 0.5 * rng.normal(size=(n, d))
    elif kind == "junk":
        g = n // 30
        centres = rng.uniform(lo, hi, size=(g, d))
        N = np.repeat(centres, 30, axis=0) + 0.1 * rng.normal(size=(g * 30, d))
        N = np.vstack([N, rng.uniform(lo, hi, size=(n - len(N), d))]) if len(N) < n else N
    else:                                                          # corrupt
        N = X[rng.choice(len(X), n, replace=False)].copy()
        m = max(1, int(round(0.2 * d)))
        for row in N:
            j = rng.choice(d, m, replace=False)
            row[j] = rng.uniform(lo[j], hi[j])
    return np.vstack([X, N]), np.concatenate([y, np.full(len(N), -1)]), len(SIZES)


def mnist_fashion():
    from sklearn.datasets import fetch_openml
    from sklearn.decomposition import PCA

    home = os.path.join(lc.DATA, "sklearn")
    m = fetch_openml("mnist_784", version=1, data_home=home, as_frame=False, parser="liac-arff")
    f = fetch_openml("Fashion-MNIST", version=1, data_home=home, as_frame=False, parser="liac-arff")
    rng = np.random.default_rng(0)
    i = rng.choice(len(m.data), 20_000, replace=False)
    j = rng.choice(len(f.data), 2_000, replace=False)
    pca = PCA(50, random_state=0).fit(m.data[i] / 255.0)
    X = np.vstack([pca.transform(m.data[i] / 255.0), pca.transform(f.data[j] / 255.0)])
    y = np.concatenate([m.target[i].astype(int), np.full(len(j), -1)])
    return np.ascontiguousarray(X, dtype=np.float64), y, 10


def scores(X, k):
    import hdbscan
    from sklearn.ensemble import IsolationForest
    from sklearn.neighbors import LocalOutlierFactor

    out, secs = {}, {}
    t0 = time.perf_counter()
    D, I = lc.knn_graph(X)
    t_graph = time.perf_counter() - t0
    t0 = time.perf_counter()
    z = lc.lift(D, I, lc.reference_radius(D), lc.DEFAULTS["T"], lc.DEFAULTS["eta"])
    labels, reps = lc.merge(z, I, k, tie=D.mean(1))
    dens = 1.0 / (D.mean(1) + 1e-300)
    out["LiftClust density ratio"] = -dens / dens[reps][labels]
    out["LiftClust height"] = z
    secs["LiftClust density ratio"] = secs["LiftClust height"] = time.perf_counter() - t0 + t_graph
    out["kNN distance"], secs["kNN distance"] = D.mean(1), t_graph
    t0 = time.perf_counter()
    out["LOF"] = -LocalOutlierFactor(n_neighbors=32).fit(X).negative_outlier_factor_
    secs["LOF"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    out["Isolation Forest"] = -IsolationForest(random_state=0).fit(X).score_samples(X)
    secs["Isolation Forest"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    out["HDBSCAN GLOSH"] = np.nan_to_num(hdbscan.HDBSCAN(min_cluster_size=32).fit(X).outlier_scores_, nan=0.0)
    secs["HDBSCAN GLOSH"] = time.perf_counter() - t0
    return out, secs, D.mean(1), labels, reps, z


def measure(score, y, tie):
    from sklearn.metrics import average_precision_score, roc_auc_score

    is_noise = y < 0
    n = int(is_noise.sum())
    cut = np.zeros(len(y), dtype=bool)
    cut[np.lexsort((-tie, -score))[:n]] = True
    clusters = [c for c in np.unique(y[y >= 0]) if (y == c).sum() >= 20]
    worst = min(float((~cut[y == c]).mean()) for c in clusters)
    noise_kept = float((~cut[is_noise]).mean())
    return dict(auroc=float(roc_auc_score(is_noise, score)), ap=float(average_precision_score(is_noise, score)),
                worst=worst, noise=noise_kept, J=worst - noise_kept)


def run(out=OUT):
    rows = []
    settings = [(kind, d, seed) for d in (2, 10) for kind in KINDS for seed in (0, 1)] + [("mnist+fashion", 50, 0)]
    for kind, d, seed in settings:
        X, y, k = mnist_fashion() if kind == "mnist+fashion" else synthetic(kind, d, seed)
        sc, secs, tie, labels, reps, _ = scores(X, k)
        floors = float(np.mean([c in set(y[reps]) for c in np.unique(y[y >= 0])]))
        for method, s in sc.items():
            rows.append(dict(kind=kind, d=d, seed=seed, method=method, seconds=secs[method], floors=floors,
                             **measure(s, y, tie)))
        df = pd.DataFrame(rows)
        print(df[(df.kind == kind) & (df.d == d) & (df.seed == seed)][["method", "auroc", "ap", "worst", "noise", "J",
                                                                       "seconds"]].round(3).to_string(index=False),
              f"\n{kind} {d}-D seed {seed}: clusters with a floor {floors:.2f}", flush=True)
        df.to_csv(out, index=False)
    return report(out)


def table(df):
    g = df.groupby(["kind", "d", "method"])[["auroc", "ap", "J", "worst", "noise", "seconds"]].mean().reset_index()
    g["setting"] = g.kind + " " + g.d.astype(str) + "D"
    return g


def report(out=OUT):
    df = pd.read_csv(out)
    pd.set_option("display.width", 250)
    g = table(df)
    order = [f"{k} {d}D" for d in (2, 10) for k in KINDS] + ["mnist+fashion 50D"]
    for col in ("auroc", "J"):
        p = g.pivot_table(index="setting", columns="method", values=col).loc[order, list(LIFT + CONTROLS)]
        best = p[list(CONTROLS)].max(axis=1)
        p["best control"] = best
        p["ratio - best control"] = p["LiftClust density ratio"] - best
        print(col)
        print(p.round(3).to_string())
        if col == "auroc":
            ok = int((p["ratio - best control"] >= -0.01).sum())
            print(f"density ratio within 0.01 of the best control in {ok} of {len(p)} settings (need 8) -> {ok >= 8}")
    # against the control condition (uniform box), same d
    a = g.pivot_table(index=["kind", "d"], columns="method", values="auroc")
    for d in (2, 10):
        base = a.loc[("uniform", d)]
        print(f"AUROC change from the uniform control condition, {d}-D")
        print((a.xs(d, level="d").drop("uniform") - base).round(3)[list(LIFT + CONTROLS)].to_string())
    return g


KIND_KO = {"uniform": "균일 (대조 조건)", "halo": "후광", "bridge": "다리", "junk": "쓰레기 덩어리", "corrupt": "손상",
           "mnist+fashion": "MNIST + 옷 이미지"}
METHOD_KO = {"LiftClust density ratio": "LiftClust 밀도 비", "LiftClust height": "LiftClust 높이", "kNN distance": "kNN 거리",
             "LOF": "LOF", "Isolation Forest": "Isolation Forest", "HDBSCAN GLOSH": "HDBSCAN GLOSH"}


def figure(out=None):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    from experiments.common import FIG, GRID as GRIDLINE, INK, INK2, SERIES, SURFACE, korean_font

    plt.rcParams.update({"font.family": korean_font(), "axes.unicode_minus": False, "figure.facecolor": SURFACE})
    g = table(pd.read_csv(OUT))
    order = [(k, d) for d in (2, 10) for k in KINDS] + [("mnist+fashion", 50)]
    labels = [f"{KIND_KO[k]}, {d}차원" if k != "mnist+fashion" else f"{KIND_KO[k]}, PCA 50차원" for k, d in order]
    methods = LIFT + CONTROLS
    style_m = {"LiftClust density ratio": (SERIES[0], "o", True), "LiftClust height": (SERIES[0], "o", False),
               "kNN distance": (SERIES[1], "s", True), "LOF": (SERIES[2], "^", True),
               "Isolation Forest": (SERIES[3], "D", True), "HDBSCAN GLOSH": (SERIES[4], "v", True)}

    def style(ax, t):
        ax.set_facecolor(SURFACE)
        ax.grid(True, color=GRIDLINE, lw=0.8)
        ax.tick_params(colors=INK2, labelsize=9)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(t, loc="left", fontsize=11, color=INK, fontweight="bold")

    fig = plt.figure(figsize=(17, 11))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.15, 1.15, 0.9])
    ypos = np.arange(len(order))[::-1]
    for col, (metric, title, ref) in enumerate((("auroc", "잡음을 군집보다 높게 매기는가 (AUROC)", 0.5),
                                               ("J", "잡음 수만큼 깎았을 때 (J = 가장 덜 남은 군집 - 남은 잡음)", 0.0))):
        ax = fig.add_subplot(gs[0, col])
        for j, m in enumerate(methods):
            colr, mk, filled = style_m[m]
            v = [g[(g.kind == k) & (g.d == d) & (g.method == m)][metric].iloc[0] for k, d in order]
            ax.scatter(v, ypos + (j - 2.5) * 0.09, s=46, marker=mk, color=colr if filled else SURFACE,
                       edgecolors=colr, linewidths=1.5, label=METHOD_KO[m] + ("" if m in LIFT else " (대조 방법)"), zorder=3)
        ax.axvline(ref, color=INK2, lw=1, ls=":")
        ax.axhline(4.5, color=GRIDLINE, lw=1.2)
        ax.axhline(0.5, color=GRIDLINE, lw=1.2)
        ax.set_yticks(ypos, labels if col == 0 else [""] * len(labels), fontsize=9.5, color=INK2)
        ax.set_xlabel(("무작위 = 0.5, 완벽 = 1" if metric == "auroc" else "완벽 = 1"), color=INK2)
        if col == 0:
            handles, names = ax.get_legend_handles_labels()
        style(ax, title)
    # difference against the best control method
    ax = fig.add_subplot(gs[0, 2])
    p = g.pivot_table(index=["kind", "d"], columns="method", values="auroc")
    diff = [p.loc[(k, d), "LiftClust density ratio"] - p.loc[(k, d), list(CONTROLS)].max() for k, d in order]
    best = [METHOD_KO[p.loc[(k, d), list(CONTROLS)].idxmax()] for k, d in order]
    ax.barh(ypos, diff, height=0.6, color=[SERIES[0] if v >= -0.01 else INK2 for v in diff])
    ax.axvline(-0.01, color=INK2, lw=1, ls=":")
    for yy, v, b in zip(ypos, diff, best):
        ax.text(min(v, 0) - 0.02, yy, f"{v:+.2f} (대조: {b})", ha="right", va="center", fontsize=8.5, color=INK2)
    ax.set_xlim(-1.35, 0.12)
    ax.set_yticks(ypos, [""] * len(labels))
    ax.set_xlabel("밀도 비 - 최고 대조 방법 (파랑: 0.01 안)", color=INK2)
    style(ax, "가장 좋은 대조 방법과의 AUROC 차이")
    # change from the uniform control condition
    cmap = LinearSegmentedColormap.from_list("div", [SERIES[1], "#f3f2ee", SERIES[0]])
    for j, d in enumerate((2, 10)):
        ax = fig.add_subplot(gs[1, j])
        kinds = [k for k in KINDS if k != "uniform"]
        M = np.array([[p.loc[(k, d), m] - p.loc[("uniform", d), m] for m in methods] for k in kinds])
        ax.imshow(M, cmap=cmap, vmin=-0.8, vmax=0.8, aspect="auto")
        for a_ in range(M.shape[0]):
            for b_ in range(M.shape[1]):
                ax.text(b_, a_, f"{M[a_, b_]:+.2f}", ha="center", va="center", fontsize=9.5,
                        color=INK if abs(M[a_, b_]) < 0.5 else SURFACE)
        ax.set_xticks(range(len(methods)), [METHOD_KO[m].replace(" ", "\n", 1) for m in methods], fontsize=9, color=INK2)
        ax.set_yticks(range(len(kinds)), [KIND_KO[k] for k in kinds], fontsize=9.5, color=INK2)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(f"균일 잡음(대조 조건)에서 바뀐 AUROC, {d}차원", loc="left", fontsize=11, color=INK, fontweight="bold")
    # J: density ratio against the plain kNN distance (what the per-basin normalisation adds)
    ax = fig.add_subplot(gs[1, 2])
    pj = g.pivot_table(index=["kind", "d"], columns="method", values="J")
    dj = [pj.loc[(k, d), "LiftClust density ratio"] - pj.loc[(k, d), "kNN distance"] for k, d in order]
    ax.barh(ypos, dj, height=0.6, color=[SERIES[0] if v >= 0 else INK2 for v in dj])
    for yy, v in zip(ypos, dj):
        ax.text(v + (0.02 if v >= 0 else -0.02), yy, f"{v:+.2f}", ha="left" if v >= 0 else "right", va="center",
                fontsize=8.5, color=INK2)
    ax.axvline(0, color=INK2, lw=1)
    ax.set_xlim(-0.35, 0.65)
    ax.set_yticks(ypos, labels, fontsize=8.5, color=INK2)
    ax.set_xlabel("J 차이: LiftClust 밀도 비 - kNN 거리", color=INK2)
    style(ax, "분지 정규화가 더하는 것 (같은 이웃 그래프)")
    fig.suptitle("현실적인 잡음에서의 LiftClust: 대조 방법(표준 이상치 탐지)과 대조 조건(균일 잡음)과의 차이",
                 x=0.01, ha="left", fontsize=12.5, color=INK, fontweight="bold")
    fig.legend(handles, names, loc="upper left", bbox_to_anchor=(0.01, 0.965), ncol=6, frameon=False, fontsize=9.5,
               labelcolor=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out = out or os.path.join(FIG, "fig25_noise.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


if __name__ == "__main__":
    {"run": run, "report": report, "figure": lambda: print(figure())}[sys.argv[1] if len(sys.argv) > 1 else "report"]()
