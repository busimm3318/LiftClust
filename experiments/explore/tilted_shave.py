"""Shaving the lifted landscape from the top: flat cut, a plane tilted through the basin floors (the author's
proposal), and height above each point's own basin floor. 2-D, four clusters of different density + noise;
every rule keeps the same 70 % of the points."""
import os
import sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
os.makedirs(os.path.join(HERE, "out"), exist_ok=True)
sys.path.insert(0, ROOT)
import numpy as np, pandas as pd
from experiments import lift_cluster as lc

rng = np.random.default_rng(0)
spec = [((-12, 0), 0.5, 3000), ((-4, 3), 1.0, 1500), ((4, -2), 1.8, 800), ((12, 2), 2.5, 400)]   # centre, sd, size
X = np.vstack([rng.normal(c, s, size=(n, 2)) for c, s, n in spec])
y = np.repeat(np.arange(4), [n for _, _, n in spec])
noise = rng.uniform([-18, -10], [20, 12], size=(1000, 2))
X = np.vstack([X, noise]); y = np.concatenate([y, np.full(len(noise), -1)])

D, I = lc.knn_graph(X)
z = lc.lift(D, I, lc.reference_radius(D), 20, 0.05)
labels, reps = lc.merge(z, I, 4, tie=D.mean(1))             # four basins; reps = their lowest points
floor = z[reps][labels]
A = np.c_[np.ones(len(reps)), X[reps]]
coef, *_ = np.linalg.lstsq(A, z[reps], rcond=None)            # least-squares plane through the four floors
plane = np.c_[np.ones(len(X)), X] @ coef
resid = z[reps] - A @ coef
rules = {"flat cut (absolute height)": z, "tilted plane through the floors": z - plane,
         "height above own basin floor": z - floor}
keep_share = 0.70
rows = []
for name, h in rules.items():
    keep = h <= np.quantile(h, keep_share)
    row = {"rule": name}
    for c in range(4):
        row[f"cluster {c} (sd {spec[c][1]}) kept"] = keep[y == c].mean()
    row["noise kept"] = keep[y == -1].mean()
    rows.append(row)
    np.save(os.path.join(HERE, "out", f"tilted_keep_{len(rows)}.npy"), keep)
pd.set_option("display.width", 250)
print("plane misses the four floors by", np.round(resid, 3), "(heights span", round(float(z.max() - z.min()), 2), ")")
print(pd.DataFrame(rows).round(3).to_string(index=False))
np.savez(os.path.join(HERE, "out", "tilted_data.npz"), X=X, y=y, z=z, plane=plane, floor=floor, reps=reps)

# a known remedy for clusters of different density: cut each basin relative to its own peak density
# (density-ratio clustering), here the kNN density divided by the density at the basin's lowest point
dens = 1.0 / D.mean(1)
ratio = dens / dens[reps][labels]
h = -ratio
keep = h <= np.quantile(h, keep_share)
row = {"rule": "density relative to own basin peak"}
for c in range(4):
    row[f"cluster {c} (sd {spec[c][1]}) kept"] = keep[y == c].mean()
row["noise kept"] = keep[y == -1].mean()
rows.append(row)
np.save(os.path.join(HERE, "out", f"tilted_keep_{len(rows)}.npy"), keep)
print(pd.DataFrame(rows).round(3).to_string(index=False))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from experiments.accelerators_markov import _korean_font
from experiments.analyze_markov_tail import INK, INK2, SERIES, SURFACE
plt.rcParams.update({"font.family": _korean_font(), "axes.unicode_minus": False, "figure.facecolor": SURFACE})
titles = ["수평으로 깎기 (절대 높이)", "최저점을 지나는 기울인 평면 기준", "자기 분지 바닥 기준 높이", "자기 분지 봉우리 대비 밀도"]
fig, ax = plt.subplots(1, 4, figsize=(18, 4.6))
pal = np.array(SERIES[:4])
for i in range(4):
    keep = np.load(os.path.join(HERE, "out", f"tilted_keep_{i + 1}.npy"))
    a = ax[i]
    a.scatter(X[~keep, 0], X[~keep, 1], s=2, c="#d9d9d9")
    kc = keep & (y >= 0)
    a.scatter(X[kc, 0], X[kc, 1], s=2, c=pal[y[kc]])
    kn = keep & (y < 0)
    a.scatter(X[kn, 0], X[kn, 1], s=4, c=INK, marker="x", lw=0.6)
    r = rows[i]
    a.set_title(titles[i] + "\n" + " / ".join(f"{100 * r[f'cluster {c} (sd {spec[c][1]}) kept']:.0f}%" for c in range(4))
                + f"   잡음 {100 * r['noise kept']:.0f}%", loc="left", fontsize=10, color=INK)
    a.set_xticks([]); a.set_yticks([]); a.set_facecolor(SURFACE)
    for sp in a.spines.values():
        sp.set_visible(False)
fig.suptitle("위에서부터 깎기: 같은 70%를 남길 때 군집별로 남은 비율 (군집 퍼짐 0.5 / 1.0 / 1.8 / 2.5, 회색 = 깎임, × = 남은 잡음)",
             x=0.01, ha="left", fontsize=11.5, color=INK, fontweight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.9))
fig.savefig(os.path.join(HERE, "out", "tilted_shave.png"), dpi=150)
print(os.path.join(HERE, "out", "tilted_shave.png"))
