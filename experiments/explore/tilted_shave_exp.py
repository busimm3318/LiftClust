"""The shaving experiment of tilted_shave.py on landscapes lifted with an exponential descent (beta), the
author's follow-up: same data, same four rules, same 70 % kept; beta = 0 is the linear landscape."""
import os
import sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
os.makedirs(os.path.join(HERE, "out"), exist_ok=True)
sys.path.insert(0, ROOT)
import numpy as np, pandas as pd
from experiments import lift_cluster as lc

rng = np.random.default_rng(0)
spec = [((-12, 0), 0.5, 3000), ((-4, 3), 1.0, 1500), ((4, -2), 1.8, 800), ((12, 2), 2.5, 400)]
X = np.vstack([rng.normal(c, s, size=(n, 2)) for c, s, n in spec])
y = np.repeat(np.arange(4), [n for _, _, n in spec])
noise = rng.uniform([-18, -10], [20, 12], size=(1000, 2))
X = np.vstack([X, noise]); y = np.concatenate([y, np.full(len(noise), -1)])
D, I = lc.knn_graph(X)
r = lc.reference_radius(D)
dens = 1.0 / D.mean(1)
KEEP = 0.70
RULES = ("flat cut", "tilted plane", "above own floor", "density ratio to own peak")


def shave(beta):
    z = lc.lift(D, I, r, 20, 0.05, beta)
    labels, reps = lc.merge(z, I, 4, tie=D.mean(1))
    floor = z[reps][labels]
    A = np.c_[np.ones(len(reps)), X[reps]]
    coef, *_ = np.linalg.lstsq(A, z[reps], rcond=None)
    plane = np.c_[np.ones(len(X)), X] @ coef
    miss = float(np.abs(z[reps] - A @ coef).max() / (z.max() - z.min()))
    hs = {"flat cut": z, "tilted plane": z - plane, "above own floor": z - floor,
          "density ratio to own peak": -dens / dens[reps][labels]}
    rows, keeps = [], {}
    for name, h in hs.items():
        keep = h <= np.quantile(h, KEEP)
        keeps[name] = keep
        row = dict(beta=beta, rule=name, plane_miss=miss if name == "tilted plane" else np.nan,
                   basins=lc.n_minima(z, I, D.mean(1)))
        for c in range(4):
            row[f"c{c}"] = keep[y == c].mean()
        row["noise"] = keep[y == -1].mean()
        row["min cluster kept"] = min(row[f"c{c}"] for c in range(4))
        rows.append(row)
    return rows, keeps


all_rows, keep4 = [], None
for beta in (0.0, 1.0, 2.0, 4.0, 8.0):
    rows, keeps = shave(beta)
    all_rows += rows
    if beta == 4.0:
        keep4 = keeps
df = pd.DataFrame(all_rows)
df.to_csv(os.path.join(HERE, "out", "tilted_shave_exp.csv"), index=False)
pd.set_option("display.width", 250)
print(df.round(3).to_string(index=False))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from experiments.accelerators_markov import _korean_font
from experiments.analyze_markov_tail import INK, SERIES, SURFACE
plt.rcParams.update({"font.family": _korean_font(), "axes.unicode_minus": False, "figure.facecolor": SURFACE})
titles = {"flat cut": "수평으로 깎기", "tilted plane": "최저점을 지나는 기울인 평면 기준",
          "above own floor": "자기 분지 바닥 기준 높이", "density ratio to own peak": "자기 분지 봉우리 대비 밀도"}
fig, ax = plt.subplots(1, 4, figsize=(18, 4.6))
pal = np.array(SERIES[:4])
for i, name in enumerate(RULES):
    keep, a = keep4[name], ax[i]
    a.scatter(X[~keep, 0], X[~keep, 1], s=2, c="#d9d9d9")
    kc = keep & (y >= 0)
    a.scatter(X[kc, 0], X[kc, 1], s=2, c=pal[y[kc]])
    kn = keep & (y < 0)
    a.scatter(X[kn, 0], X[kn, 1], s=4, c=INK, marker="x", lw=0.6)
    rr = df[(df.beta == 4.0) & (df.rule == name)].iloc[0]
    a.set_title(titles[name] + "\n" + " / ".join(f"{100 * rr[f'c{c}']:.0f}%" for c in range(4)) + f"   잡음 {100 * rr.noise:.0f}%",
                loc="left", fontsize=10, color=INK)
    a.set_xticks([]); a.set_yticks([]); a.set_facecolor(SURFACE)
    for sp in a.spines.values():
        sp.set_visible(False)
fig.suptitle("지수 하강(베타 = 4) 지형에서 위에서부터 깎기: 같은 70%를 남길 때 군집별로 남은 비율 (회색 = 깎임, × = 남은 잡음)",
             x=0.01, ha="left", fontsize=11.5, color=INK, fontweight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.9))
fig.savefig(os.path.join(HERE, "out", "tilted_shave_exp.png"), dpi=150)
print(os.path.join(HERE, "out", "tilted_shave_exp.png"))
