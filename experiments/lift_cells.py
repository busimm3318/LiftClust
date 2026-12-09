"""How the shortage of IVF cells shows (figure 23).

For the seed-0 training samples of SIFT1M and GloVe-1.2M (262,144 vectors, k = 1024 requested), FAISS k-means
(25 iterations, the reference runs) and lift (exact neighbour graph, as in section 5; centers = basin means):
    sizes     the size of every inverted list after adding the 10^6 base vectors (each to its nearest center)
    queries   for each of the 10,000 queries, the size of the list it probes first (vectors scanned at nprobe = 1)
    basins    why: basins before merging (local minima of the lifted heights), for 50,000 sample vectors projected
              by PCA to d = 2 .. full dimension, and for the full-dimension sample at n = 12,500 .. 262,144

    python -m experiments.lift_cells data | figure
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

from experiments import lift_cluster as lc

RESULTS = os.path.join(os.path.dirname(__file__), "results")
CELLS = os.path.join(RESULTS, "lift_cells.npz")
BASINS = os.path.join(RESULTS, "lift_cells_basins.csv")
DIMS = {"sift": (2, 4, 8, 16, 32, 64, 128), "glove": (2, 4, 8, 16, 32, 64, 100)}
NS = (12_500, 25_000, 50_000, 100_000, 262_144)


def _lift_centers(xt, graph):
    X64 = np.ascontiguousarray(xt, dtype=np.float64)
    labels, _, _ = lc.lift_cluster(X64, 1024, graph=graph)
    kk = labels.max() + 1
    C = np.zeros((kk, X64.shape[1]))
    np.add.at(C, labels, X64)
    return (C / np.bincount(labels, minlength=kk)[:, None]).astype(np.float32)


def _graph(name, xt):
    from experiments.common import CACHE

    path = os.path.join(CACHE, f"{name}-s0-knn32.npz")
    if os.path.exists(path):
        g = np.load(path)
        return g["D"], g["I"]
    D, I = lc.knn_graph(xt)
    np.savez(path, D=D, I=I)
    return D, I


def data():
    import faiss

    from experiments.common import load, prefix

    out = {}
    rows = []
    for name in ("sift", "glove"):
        xb, xq, gt = load(name)
        p = prefix(name, 0)
        xt, C0 = np.load(p + "-xt.npy"), np.load(p + "-C0.npy").astype(np.float32)
        km = faiss.Kmeans(xt.shape[1], 1024, niter=25, seed=0, max_points_per_centroid=10 ** 9, verbose=False)
        km.train(xt, init_centroids=C0)
        D, I = _graph(name, xt)
        for method, C in (("kmeans", km.centroids), ("lift", _lift_centers(xt, (D, I)))):
            q = faiss.IndexFlatL2(C.shape[1])
            q.add(np.ascontiguousarray(C, dtype=np.float32))
            sizes = np.bincount(q.search(xb, 1)[1][:, 0], minlength=len(C))
            out[f"{name}_{method}_sizes"] = sizes
            out[f"{name}_{method}_query"] = sizes[q.search(xq, 1)[1][:, 0]]
            print(name, method, len(C), "lists; largest", sizes.max(), "; median first-probe list",
                  int(np.median(out[f"{name}_{method}_query"])), flush=True)
        # why: basins against dimension (PCA) and against n
        rng = np.random.default_rng(0)
        sub = xt[np.sort(rng.choice(len(xt), 50_000, replace=False))].astype(np.float32)
        pca = faiss.PCAMatrix(sub.shape[1], sub.shape[1])
        pca.train(sub)
        Z = pca.apply(sub)
        for d in DIMS[name]:
            X = np.ascontiguousarray(Z[:, :d], dtype=np.float64)
            Dd, Id = lc.knn_graph(X)
            z = lc.lift(Dd, Id, lc.reference_radius(Dd), lc.DEFAULTS["T"], lc.DEFAULTS["eta"])
            rows.append(dict(data=name, sweep="dimension", n=len(X), d=d, basins=lc.n_minima(z, Id, Dd.mean(1))))
            print(rows[-1], flush=True)
        for n in NS:
            idx = np.arange(len(xt)) if n >= len(xt) else np.sort(rng.choice(len(xt), n, replace=False))
            if n >= len(xt):
                Dn, In = D, I
            else:
                Dn, In = lc.knn_graph(np.ascontiguousarray(xt[idx], dtype=np.float64))
            z = lc.lift(Dn, In, lc.reference_radius(Dn), lc.DEFAULTS["T"], lc.DEFAULTS["eta"])
            rows.append(dict(data=name, sweep="n", n=len(idx), d=xt.shape[1], basins=lc.n_minima(z, In, Dn.mean(1))))
            print(rows[-1], flush=True)
        pd.DataFrame(rows).to_csv(BASINS, index=False)
    np.savez_compressed(CELLS, **out)


def figure(out=None):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

    from experiments.common import FIG, GRID as GRIDLINE, INK, INK2, SERIES, SURFACE, korean_font

    plt.rcParams.update({"font.family": korean_font(), "axes.unicode_minus": False, "figure.facecolor": SURFACE})
    cells = np.load(CELLS)
    bas = pd.read_csv(BASINS)
    col = {"kmeans": INK2, "lift": SERIES[0]}
    title = {"sift": "SIFT 100만 개 (128차원)", "glove": "GloVe 118만 개 (100차원)"}
    fmt = FuncFormatter(lambda v, _: f"{v:,.0f}")

    def style(ax, t):
        ax.set_facecolor(SURFACE)
        ax.grid(True, color=GRIDLINE, lw=0.8)
        ax.tick_params(colors=INK2, labelsize=9)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(t, loc="left", fontsize=11, color=INK, fontweight="bold")

    fig, axes = plt.subplots(2, 3, figsize=(17, 9.4))
    n_base = {"sift": 1_000_000, "glove": 1_183_514}
    # (1, 2) list sizes by rank
    for j, name in enumerate(("sift", "glove")):
        ax = axes[0, j]
        for m in ("kmeans", "lift"):
            s = np.sort(cells[f"{name}_{m}_sizes"])[::-1]
            ax.plot(np.arange(1, len(s) + 1), s, "-", lw=2, color=col[m])
            share = s[0] / n_base[name]
            lab = (f"k-means: {len(s):,}칸, 가장 큰 칸 {s[0]:,}개 ({100 * share:.1f}%)" if m == "kmeans"
                   else f"들어 올리기: {len(s)}칸, 가장 큰 칸 {s[0]:,}개 ({100 * share:.0f}%)")
            if m == "lift":
                ax.annotate(lab, (1, s[0]), xytext=(8, 6), textcoords="offset points", ha="left", va="bottom",
                            fontsize=9, color=col[m])
            else:
                ax.text(0.03, 0.14, lab, transform=ax.transAxes, fontsize=9, color=col[m])
        ax.axvline(1024, color=INK2, lw=1, ls=":")
        ax.text(1024, 3e5, "요청한 칸 1,024개 ", fontsize=8.5, color=INK2, va="top", ha="right")  # beside the line
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.xaxis.set_major_formatter(fmt)
        ax.yaxis.set_major_formatter(fmt)
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_ylim(50, 4e5)
        ax.set_xlabel("칸 순위 (큰 칸부터, 로그)", color=INK2)
        ax.set_ylabel("칸에 든 벡터 수 (로그)", color=INK2)
        style(ax, f"칸 크기: {title[name]}")
    # (3) what a query scans first
    ax = axes[0, 2]
    for name, ls in (("sift", "-"), ("glove", "--")):
        for m in ("kmeans", "lift"):
            v = np.sort(cells[f"{name}_{m}_query"])
            ax.plot(v, np.arange(1, len(v) + 1) / len(v), ls, lw=2, color=col[m],
                    label=f"{'k-means' if m == 'kmeans' else '들어 올리기'}, {'SIFT' if name == 'sift' else 'GloVe'}")
            med = float(np.median(v))
            ax.plot([med], [0.5], "o", ms=6, color=col[m], mec=SURFACE, mew=1.5)
            right = (m, name) in (("lift", "sift"), ("kmeans", "glove"))
            ax.annotate(f"{med:,.0f}", (med, 0.5), xytext=(7 if right else -7, -12 if m == "kmeans" else 0),
                        textcoords="offset points", ha="left" if right else "right", va="center", fontsize=9,
                        color=col[m])
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1.0,)))
    ax.xaxis.set_major_formatter(fmt)
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(10, 4e5)
    ax.text(12, 0.52, "점: 중앙값", fontsize=8.5, color=INK2)
    ax.set_xlabel("질의가 처음 훑는 칸의 크기 (nprobe = 1, 로그)", color=INK2)
    ax.set_ylabel("질의 비율 (누적)", color=INK2)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", labelcolor=INK2)
    style(ax, "질의 하나가 처음 훑는 벡터 수")
    # (4) why: basins against dimension
    ax = axes[1, 0]
    for name, ls in (("sift", "-"), ("glove", "--")):
        g = bas[(bas.data == name) & (bas.sweep == "dimension")]
        ax.plot(g.d, g.basins, ls, marker="o" if name == "sift" else "s", ms=6, lw=2, color=SERIES[0],
                label=title[name].split(" ")[0])
        last = g.iloc[-1]
        ax.annotate(f"{int(last.basins)}", (last.d, last.basins), xytext=(4, 0), textcoords="offset points",
                    fontsize=9, color=INK2, va="center")
    ax.axhline(1024, color=INK2, lw=1, ls=":")
    ax.annotate("요청한 칸 1,024개", (128, 1024), xytext=(0, 4), textcoords="offset points", fontsize=8.5,
                color=INK2, va="bottom", ha="right")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_major_formatter(fmt)
    ax.set_xlabel("PCA로 줄인 차원 (로그)", color=INK2)
    ax.set_ylabel("병합 전 분지 수 (로그)", color=INK2)
    ax.legend(frameon=False, fontsize=9, loc="center right", labelcolor=INK2)
    style(ax, "원인 1: 8차원을 넘으면 분지가 수십 개로 줄어든다 (5만 개)")
    # (5) why: basins against n
    ax = axes[1, 1]
    for name, ls in (("sift", "-"), ("glove", "--")):
        g = bas[(bas.data == name) & (bas.sweep == "n")]
        ax.plot(g.n, g.basins, ls, marker="o" if name == "sift" else "s", ms=6, lw=2, color=SERIES[0],
                label=title[name].split(" ")[0])
        last = g.iloc[-1]
        ax.annotate(f"{int(last.basins)}", (last.n, last.basins), xytext=(6, 0), textcoords="offset points",
                    fontsize=9, color=INK2, va="center")
    ax.axhline(1024, color=INK2, lw=1, ls=":")
    ax.annotate("요청한 칸 1,024개", (12_500, 1024), xytext=(0, 4), textcoords="offset points", fontsize=8.5,
                color=INK2, va="bottom")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(NS)
    ax.xaxis.set_major_formatter(fmt)
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_major_formatter(fmt)
    ax.set_xlim(10_000, 400_000)
    ax.set_xlabel("학습 표본 크기 (원래 차원, 로그)", color=INK2)
    ax.set_ylabel("병합 전 분지 수 (로그)", color=INK2)
    ax.legend(frameon=False, fontsize=9, loc="lower right", labelcolor=INK2)
    style(ax, "원인 2: 분지는 표본 크기를 따라 늘지만 1,024개에 한참 못 미친다")
    # (6) consequence: recall against vectors scanned (section 5 runs)
    ax = axes[1, 2]
    from experiments.common import IVF_REF

    lift = pd.read_csv(os.path.join(RESULTS, "lift_tasks_ivf.csv"))
    ref = pd.read_csv(IVF_REF)
    for name, ls in (("sift", "-"), ("glove", "--")):
        for m, df in (("kmeans", ref[(ref.dataset == name) & (ref.method == "faiss25")]),
                      ("lift", lift[lift.dataset == name])):
            g = df[df.seed == 0].sort_values("nprobe")
            ax.plot(g.ndis, 100 * g.recall, ls, marker="o", ms=3.5, lw=2, color=col[m],
                    label=f"{'k-means' if m == 'kmeans' else '들어 올리기'}, {'SIFT' if name == 'sift' else 'GloVe'}")
    ax.axhline(90, color=INK2, lw=1, ls=":")
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1.0,)))
    ax.xaxis.set_major_formatter(fmt)
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("질의 하나가 비교한 벡터 수 (로그)", color=INK2)
    ax.set_ylabel("재현율@10 (%)", color=INK2)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right", labelcolor=INK2)
    style(ax, "결과: 같은 재현율에 3–9배 많이 훑는다 (시드 0)")
    fig.suptitle("IVF 칸 부족: 1,024칸을 요청해도 밀도의 골짜기만큼만 생기고, 큰 칸에 질의가 몰린다",
                 x=0.01, ha="left", fontsize=12.5, color=INK, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out = out or os.path.join(FIG, "fig23_ivf_cells.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


if __name__ == "__main__":
    {"data": data, "figure": lambda: print(figure())}[sys.argv[1] if len(sys.argv) > 1 else "figure"]()
