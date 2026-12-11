"""Shaving along a flattened curved surface (the author's proposal, after section 10 and 14).

Section 10 shaved the lifted landscape from the top along a plane through the basin floors. In high dimension that
plane is not determined: it has d + 1 coefficients and only k floors to pass through, so for k < d + 1 infinitely
many planes fit exactly. The proposal: use instead a curved surface with a dent at every basin, much flatter than
the real valleys, raise it, and cut whatever of the landscape sticks out above it.

Surface (fixed before the runs)
    u(x)      = sum_i a_i exp(-|x - x_i|^2 / (2 s_i^2)): one Gaussian dent per basin floor x_i, of width s_i = the
                median distance of the basin's members to its floor / sqrt(d) (the spread of a d-dimensional Gaussian),
                depths a_i solved so that u passes exactly through every floor height z_i (a k x k linear system,
                unique for distinct floors in any dimension); far from every basin u returns to 0, the mean height
                (width amended before the second run, see below)
    flatten   the blade is lambda u(x) + c: lambda = 1 copies the floors, smaller lambda makes the dents shallower,
              lambda = 0 is the flat cut. lambda in {0, 0.1, 0.25, 0.5, 0.75, 1}
    raise     c is raised until 70 % of the elements lie below the blade (the same share as section 10); the 30 %
              that stick out above it, i.e. with the largest z - lambda u(x), are cut
Compared with the rules of section 10 on the same landscapes: flat cut, tilted plane (least squares through the
floors; for k < d + 1 numpy's minimum-norm plane, flagged), height above the element's own basin floor, and kNN
density ratio to the basin's peak (alpha chosen so that 70 % are kept).

Data: the 2-D set of section 10 (four Gaussian clusters of 3000, 1500, 800, 400 points with sd 0.5, 1.0, 1.8, 2.5,
plus 1000 uniform noise points), and the same clusters in d = 5, 10, 20 (centres padded with zeros, isotropic sd,
noise uniform over the box widened with [-12, 12] in the extra coordinates). Lift with the defaults (exact graph,
m = 32, eta = 0.05, T = 20) and the merge to the true k = 4.
Measures: the share kept of every cluster and of the noise; summary J = (share kept of the worst-kept cluster) -
(share of the noise kept), higher is better (1 would keep every cluster whole and cut all the noise; a 70 % budget
with 18 % noise allows at most about 0.85 for the worst cluster).

Expected before the run
    1. lambda = 0 is the flat cut (section 10: the sparsest cluster mostly cut, J about 0.02). As lambda grows the
       dents equalise the basins, so sparse clusters keep more.
    2. Unlike "above own floor", the surface returns to 0 away from the basins, so noise far from every cluster is
       cut as by the flat cut; noise inside a wide dent (around the sparsest cluster) is kept with it.
    3. A middle lambda should beat the flat cut and the tilted plane; whether any lambda beats the density ratio
       (J about 0.24 in section 10) is open. lambda = 1 may well be best, which would mean flattening does not help.
    4. In d >= 5 the tilted plane is ill-posed (k = 4 < d + 1) while the surface stays well defined.

Amendment (after the first run, which is kept in results/lift_curved_v1.csv; its 2-D rows reproduced section 10
exactly). Two faults of the operationalisation showed in d >= 5, both fixed before the second run:
    (a) "cut the largest 30 %" was a quantile threshold, h <= quantile(h, 0.7). In d >= 5 more than 30 % of the
        elements share the top height (the noise and the sparsest cluster never count a neighbour as near), so the
        threshold kept everything (the flat cut kept 100 %). Now exactly 70 % are kept by rank, ties broken as the
        merge breaks them (smaller mean neighbour distance first).
    (b) the dent width s_i = median distance / sqrt(d) shrinks with d: the members of a d-dimensional Gaussian lie
        at about s sqrt(d) from its centre, where the dent has fallen to exp(-d / 2), so in high dimension the
        surface was flat except at the floors (every lambda gave the same cut in 20-D). Now s_i = median distance /
        sqrt(2) in every dimension (the 2-D value unchanged), so the dent is exp(-1) deep at the median member.

    python -m experiments.lift_curved run | figure
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

from experiments import lift_cluster as lc

RESULTS = os.path.join(os.path.dirname(__file__), "results")
OUT = os.path.join(RESULTS, "lift_curved.csv")
KEEP = 0.70
LAMBDAS = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0)
SPEC = [((-12, 0), 0.5, 3000), ((-4, 3), 1.0, 1500), ((4, -2), 1.8, 800), ((12, 2), 2.5, 400)]


def data(d, seed=0):
    rng = np.random.default_rng(seed)
    if d == 2:                                          # exactly the set of section 10
        X = np.vstack([rng.normal(c, s, size=(n, 2)) for c, s, n in SPEC])
        noise = rng.uniform([-18, -10], [20, 12], size=(1000, 2))
    else:
        X = np.vstack([rng.normal(np.r_[c, np.zeros(d - 2)], s, size=(n, d)) for c, s, n in SPEC])
        noise = rng.uniform(np.r_[-18, -10, np.full(d - 2, -12)], np.r_[20, 12, np.full(d - 2, 12)], size=(1000, d))
    y = np.concatenate([np.repeat(np.arange(4), [n for _, _, n in SPEC]), np.full(1000, -1)])
    return np.vstack([X, noise]), y


def landscape(X):
    D, I = lc.knn_graph(X)
    z = lc.lift(D, I, lc.reference_radius(D), lc.DEFAULTS["T"], lc.DEFAULTS["eta"])
    labels, reps = lc.merge(z, I, 4, tie=D.mean(1))
    return D, I, z, labels, reps


def dents(X, z, labels, reps):
    """Gaussian dents through the floors: (a, s) with u(x_i) = z_i at every floor."""
    F = X[reps]
    s = np.array([np.median(np.linalg.norm(X[labels == i] - F[i], axis=1)) / np.sqrt(2) for i in range(len(reps))])
    K = np.exp(-((F[:, None, :] - F[None, :, :]) ** 2).sum(2) / (2 * s[None, :] ** 2))
    return np.linalg.solve(K, z[reps]), s


def surface(Q, F, a, s):
    """u at the points Q, for dents at the floors F."""
    d2 = ((Q[:, None, :] - F[None, :, :]) ** 2).sum(2)
    return (a[None, :] * np.exp(-d2 / (2 * s[None, :] ** 2))).sum(1)


def heights_above(X, D, z, labels, reps):
    """The height above each blade, for every rule (cut the largest 30 %)."""
    a, s = dents(X, z, labels, reps)
    u = surface(X, X[reps], a, s)
    A = np.c_[np.ones(len(reps)), X[reps]]
    coef, _, rank, _ = np.linalg.lstsq(A, z[reps], rcond=None)
    dens = 1.0 / (D.mean(1) + 1e-300)
    h = {f"curved lambda={lam:g}": z - lam * u for lam in LAMBDAS}
    h["tilted plane"] = z - np.c_[np.ones(len(X)), X] @ coef
    h["above own floor"] = z - z[reps][labels]
    h["density ratio to own peak"] = -dens / dens[reps][labels]
    return h, u, bool(rank < X.shape[1] + 1)


def keep_mask(h, tie):
    """Exactly the KEEP share with the smallest h, ties broken by the smaller mean neighbour distance."""
    keep = np.zeros(len(h), dtype=bool)
    keep[np.lexsort((tie, h))[:int(round(KEEP * len(h)))]] = True
    return keep


def run(out=OUT):
    rows = []
    for d in (2, 5, 10, 20):
        X, y = data(d)
        D, I, z, labels, reps = landscape(X)
        h, _, ill = heights_above(X, D, z, labels, reps)
        for rule, hv in h.items():
            keep = keep_mask(hv, D.mean(1))
            row = dict(d=d, rule=rule, plane_ill_posed=ill if rule == "tilted plane" else np.nan)
            for c in range(4):
                row[f"c{c}"] = float(keep[y == c].mean())
            row["noise"] = float(keep[y == -1].mean())
            row["worst cluster"] = min(row[f"c{c}"] for c in range(4))
            row["J"] = row["worst cluster"] - row["noise"]
            rows.append(row)
        print(pd.DataFrame([r_ for r_ in rows if r_["d"] == d]).round(3).to_string(index=False), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    return df


def figure(out=None):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from experiments.common import FIG, GRID as GRIDLINE, INK, INK2, SERIES, SURFACE, korean_font

    plt.rcParams.update({"font.family": korean_font(), "axes.unicode_minus": False, "figure.facecolor": SURFACE})
    df = pd.read_csv(OUT)
    X, y = data(2)
    D, I, z, labels, reps = landscape(X)
    h, u, _ = heights_above(X, D, z, labels, reps)
    tie = D.mean(1)

    def style(ax, t):
        ax.set_facecolor(SURFACE)
        ax.grid(True, color=GRIDLINE, lw=0.8)
        ax.tick_params(colors=INK2, labelsize=9)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(t, loc="left", fontsize=11, color=INK, fontweight="bold")

    fig = plt.figure(figsize=(17, 9.8))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.35, 1])
    # (1) the idea on the 2-D set: a cross-section through the four cluster centres
    ax = fig.add_subplot(gs[0, 0])
    cx = np.array([c[0] for c, _, _ in SPEC], dtype=float)
    cy = np.array([c[1] for c, _, _ in SPEC], dtype=float)
    near = np.abs(X[:, 1] - np.interp(X[:, 0], cx, cy)) < 0.6
    ax.scatter(X[near & (y >= 0), 0], z[near & (y >= 0)], s=6, color=INK2, alpha=0.45, lw=0, label="군집 원소")
    ax.scatter(X[near & (y < 0), 0], z[near & (y < 0)], s=16, marker="x", color=SERIES[1], lw=1, label="잡음")
    xs = np.linspace(-18, 20, 800)
    a_, s_ = dents(X, z, labels, reps)
    up = surface(np.c_[xs, np.interp(xs, cx, cy)], X[reps], a_, s_)
    top = z.max()
    for lam, ls, name in ((0.0, ":", "$\\lambda$ = 0 (평평한 자르기)"), (0.5, "-", "$\\lambda$ = 0.5 (반만큼 납작)"), (1.0, "--", "$\\lambda$ = 1 (바닥 깊이 그대로)")):
        hv = h[f"curved lambda={lam:g}"]
        blade = lam * up + hv[keep_mask(hv, tie)].max()
        top = max(top, blade.max())
        ax.plot(xs, blade, ls, lw=2, color=SERIES[0], label=f"칼날 {name}")
    lo, span = z.min(), top - z.min()
    for c_x, (_, sd, n) in zip(cx, SPEC):
        ax.text(c_x, lo - 0.03 * span, f"{n}개, 표준편차 {sd}", ha="center", va="top", fontsize=8.5, color=INK2)
    ax.set_ylim(lo - 0.12 * span, top + 0.05 * span)
    ax.set_xlabel("네 군집 중심을 잇는 선을 따른 위치 (2차원, 선에서 0.6 안의 원소)", color=INK2)
    ax.set_ylabel("들어 올린 높이 z", color=INK2)
    ax.legend(frameon=False, fontsize=9, loc="center right", labelcolor=INK2)
    style(ax, "칼날: 분지마다 움푹한 곡면을 $\\lambda$배로 납작하게 하고, 70%가 남을 때까지 올려 위를 깎는다")
    # (2) summary J against lambda, per dimension
    ax = fig.add_subplot(gs[0, 1])
    dims = (2, 5, 10, 20)
    colors = dict(zip(dims, SERIES[:4]))
    marks = {2: "o", 5: "s", 10: "^", 20: "D"}
    for d in dims:
        g = df[df.d == d]
        cv = g[g.rule.str.startswith("curved")].copy()
        cv["lam"] = cv.rule.str.split("=").str[1].astype(float)
        ax.plot(cv.lam, cv.J, "-", marker=marks[d], ms=6, lw=2, color=colors[d])
        dr = g[g.rule == "density ratio to own peak"].J.iloc[0]
        ax.axhline(dr, color=colors[d], lw=1.2, ls=":")
        ax.annotate(f"{d}차원", (1.0, cv.J.iloc[-1]), xytext=(6, 0), textcoords="offset points", va="center",
                    fontsize=9, color=INK2)
    ax.set_xlim(-0.03, 1.12)
    ax.set_xlabel("$\\lambda$ (0 = 평평, 1 = 분지 바닥 깊이 그대로)\n실선: 곡면 칼날, 점선: 같은 차원의 밀도 비 규칙 (10절)", color=INK2)
    ax.set_ylabel("J = 가장 덜 남은 군집의 비율 - 남은 잡음의 비율", color=INK2)
    style(ax, "2차원에서는 효과가 없고, 5–20차원에서는 중간 $\\lambda$가 가장 좋다")
    # (3, 4) what is kept, per cluster, at 2-D and 10-D
    shades = ["#0d3b73", "#2a78d6", "#7fb0ea", "#c9ddf6"]          # densest -> sparsest (one hue, dark -> light)
    rules = [("curved lambda=0", "평평 ($\\lambda$ = 0)"), ("curved lambda=0.5", "곡면 $\\lambda$ = 0.5"), ("curved lambda=1", "곡면 $\\lambda$ = 1"),
             ("tilted plane", "기울어진 평면"), ("density ratio to own peak", "밀도 비")]
    for j, d in enumerate((2, 10)):
        ax = fig.add_subplot(gs[1, j])
        g = df[df.d == d].set_index("rule")
        w = 0.15
        for i, (rule, _) in enumerate(rules):
            vals = [g.loc[rule, f"c{c}"] for c in range(4)] + [g.loc[rule, "noise"]]
            for q, v in enumerate(vals):
                ax.bar(i + (q - 2) * w, v, w * 0.9, color=shades[q] if q < 4 else SERIES[1],
                       label=None if i else (["가장 빽빽한 군집 (3000개)", "둘째 (1500개)", "셋째 (800개)",
                                              "가장 성긴 군집 (400개)", "잡음 (1000개)"][q]))
        ax.set_xticks(range(len(rules)), [r_[1] for r_ in rules], fontsize=9.5, color=INK2)
        ax.set_ylim(0, 1.18)
        ax.set_ylabel("남은 비율 (전체의 70%를 남김)", color=INK2)
        if j == 0:
            ax.legend(frameon=False, fontsize=8.5, ncol=3, loc="upper left", labelcolor=INK2)
        if d == 10:
            ax.text(3, 1.02, "평면이 하나로 정해지지 않음\n(계수 11개, 바닥 4개)", ha="center", fontsize=8.5, color=INK2)
        style(ax, f"{d}차원: 무엇이 남았나")
    fig.suptitle("평면 대신 납작한 곡면으로 깎기 (밀도가 다른 군집 4개 + 잡음, 모든 규칙이 70%를 남김)",
                 x=0.01, ha="left", fontsize=12.5, color=INK, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out = out or os.path.join(FIG, "fig24_curved_shave.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


if __name__ == "__main__":
    {"run": run, "figure": lambda: print(figure())}[sys.argv[1] if len(sys.argv) > 1 else "figure"]()
