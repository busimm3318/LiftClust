import os
import sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
os.makedirs(os.path.join(HERE, "out"), exist_ok=True)
import sys, pickle, numpy as np, faiss
sys.path.insert(0, ROOT)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from experiments.accelerators_markov import _korean_font
from experiments.analyze_markov_tail import INK, INK2, SURFACE, SERIES
from sklearn.metrics import adjusted_rand_score as ari
OUT = os.path.join(HERE, "out") + os.sep
plt.rcParams.update({"font.family": _korean_font(), "axes.unicode_minus": False, "figure.facecolor": SURFACE})
keep = pickle.load(open(OUT + "lift_keep.pkl", "rb"))
X, y, z, lab, reps = keep[1.0]
km = faiss.Kmeans(2, 6, niter=100, seed=0, verbose=False); km.train(X.astype(np.float32))
kl = km.index.search(X.astype(np.float32), 1)[1][:, 0]
pal = np.array(SERIES * 3)
fig, ax = plt.subplots(1, 4, figsize=(17, 4.6))
ax[0].scatter(X[:, 0], X[:, 1], s=3, c=pal[y % len(pal)]); ax[0].set_title("정답 성분 6개", loc="left", color=INK)
sc = ax[1].scatter(X[:, 0], X[:, 1], s=3, c=z, cmap="viridis")
ax[1].scatter(X[reps, 0], X[reps, 1], s=90, marker="*", c="white", edgecolor=INK, lw=0.8, zorder=3)
fig.colorbar(sc, ax=ax[1], fraction=0.046, pad=0.02).set_label("높이 z (낮을수록 밀집)", color=INK2)
ax[1].set_title(f"들어 올린 높이 지형, 최저점 {len(reps)}개 (★)", loc="left", color=INK)
ax[2].scatter(X[:, 0], X[:, 1], s=3, c=pal[lab % len(pal)])
ax[2].scatter(X[reps, 0], X[reps, 1], s=90, marker="*", c="white", edgecolor=INK, lw=0.8, zorder=3)
ax[2].set_title(f"내리막 분지 = 군집 (ARI {ari(y, lab):.2f})", loc="left", color=INK)
ax[3].scatter(X[:, 0], X[:, 1], s=3, c=pal[kl % len(pal)])
ax[3].scatter(km.centroids[:, 0], km.centroids[:, 1], s=90, marker="X", c="white", edgecolor=INK, lw=0.8, zorder=3)
ax[3].set_title(f"k-means, k = 6 (ARI {ari(y, kl):.2f})", loc="left", color=INK)
for a in ax:
    a.set_facecolor(SURFACE); a.set_xticks([]); a.set_yticks([]); a.set_aspect("equal")
    for sp in a.spines.values(): sp.set_visible(False)
fig.suptitle("높이 축으로 들어 올리기 (2차원, 원소 4,000개, 기준 거리 r = 1, 40스텝)", x=0.01, ha="left", color=INK, fontweight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.93))
fig.savefig(OUT + "lift_2d.png", dpi=150)
print(OUT + "lift_2d.png")
