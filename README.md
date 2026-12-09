# LiftClust

Clustering by lifting: every point gets a height on an extra axis, sinks where its neighbours are close and rises where they are far, and then runs downhill to the lowest point of its basin. The basins, merged by persistence, are the clusters; their lowest points are the representatives.

[English](#english) · [한국어](#한국어)

```bash
pip install git+https://github.com/busimm3318/LiftClust
```

```python
from liftclust import LiftClust

lc = LiftClust(n_clusters=2).fit(X)    # n_clusters=None: cut at the largest persistence gap
lc.labels_                             # cluster labels (-1 = noise when shave > 0)
lc.representatives_                    # index of each cluster's lowest point
lc.heights_                            # lifted heights
lc.cluster_centers(X)                  # member means, where k-means centers would be used
```

![LiftClust results](docs/figures/fig21_lift_clustering.png)

---

## English

### How it works

1. **Neighbour graph.** The m = 32 nearest neighbours of every point (FAISS exact search by default; `graph="kdtree"` for exact search in low dimensions, `graph="hnsw"` or `graph="nndescent"` for approximate graphs). A pair closer than r in the lifted space is closer than r in the original space too, so the neighbour lists see every "near" pair: O(n·m) per step instead of O(n²).
2. **Reference radius.** r = the median distance to the 16th neighbour.
3. **Lifting.** Start at z = 0. For T = 20 steps, let f_i be the share of i's neighbours with ‖x_i − x_j‖² + (z_i − z_j)² < r², and update z_i += η·r·(1 − 2f_i) with η = 0.05, then centre z. The first step ranks points by density. Later steps stop counting neighbours at a different height as near, which fills small hollows and deepens the main basins. `beta > 0` uses an exponential descent instead.
4. **Downhill and merge.** Points are processed from lowest to highest, as in ToMATo (Chazal et al. 2013). A point with no lower neighbour starts a basin; any other point joins the basin of its lowest neighbour. Basins are then merged by persistence until exactly k remain, or, without k, the cut is made at the largest gap of the persistence diagram.
5. **Shaving (optional).** `shave=α` labels as noise every point whose kNN density is below α times the density at its basin's peak.

`LiftStream` is the incremental version for data that keeps arriving: neighbour lists are updated in place, heights are warm-started, and points leaving a window expire.

### What the experiments say

The full report, in Korean, is [docs/results.md](docs/results.md). All criteria were pre-registered, and their commits precede the runs in the git history.

- **Strong on shaped, low-dimensional clusters.** Two moons, two circles and anisotropic blobs score ARI 0.99–1.00, against 0.00–0.61 for k-means. On 2-D UMAP embeddings it matches or beats k-means (MNIST 0.941 vs 0.939; Fashion-MNIST 0.492 vs 0.469).
- **Weak in high dimensions.** It scores 0.32 against k-means's 0.74 on an 8-D mixture, and 0.06 against 0.41 on MNIST (PCA 50).
- **Not a k-means replacement.** It passes 0 of 4 pre-registered drop-in tests: IVF search cells, PQ codebooks, cluster-then-label, and topic clustering. Density basins do not tile the space evenly. On SIFT1M it found only about 55 basins where 1,024 IVF cells were asked for.
- **Close to existing methods.** Every step has a precedent: density, mode seeking, quick shift and ToMATo. The one new part, the iterated lifting, does not consistently beat a continuous kNN density in the same ToMATo merge. It wins on 2-D UMAP, ties on 5-D, and loses in high dimensions and on uneven clusters with noise.
- **Variants did not change the verdicts.** This covers the exponential descent, shaving rules, the "k = number of labels" hypothesis, streaming (0/3 by the pre-registered criterion), and deepening basins multiplicatively (an exponential factor hurts; a saturating one has almost no effect). The neighbour count m changes the model itself: m = 4 collapses, m = 64 helps a little in high dimensions, and no m fixes the shortage of basins.
- **Speed.** About 95% of the time goes into the neighbour graph, and the graph builder does not change the result. With NN-descent, building 1,024 clusters on a 262k SIFT sample takes 9.1 s, against 14.4 s for FAISS k-means (25 iterations), but the search still costs 3–9× more. In 2-D, `graph="kdtree"` is 4–5× faster than exact FAISS search. For small k, k-means stays faster.

In short, LiftClust is a reasonable density-based clusterer for non-convex, low-dimensional data. It is not a faster or better k-means.

### Repository layout

```
liftclust/        the algorithm (core.py: graph, lifting, merge, shaving, LiftClust; stream.py: LiftStream)
experiments/      every experiment behind docs/results.md; results/ holds their CSVs
  explore/        the first all-pairs prototypes, shaving rules, speed probes
tests/            unit tests (pytest)
docs/             results.md and figures
```

### Reproducing

```bash
pip install -e ".[experiments,dev]"
pytest
python -m experiments.lift_cluster evaluate        # general clustering benchmarks
python -m experiments.common fetch                 # SIFT1M, GloVe-1.2M for the vector-search tests
python -m experiments.lift_tasks report            # verdicts from the stored CSVs
```

See section 15 of [docs/results.md](docs/results.md) for every command.

---

## 한국어

원소마다 높이 축을 하나 더해, 이웃이 가까우면 가라앉고 멀면 떠오르게 한 뒤 내리막을 따라 분지의 가장 낮은 점으로 모으는 군집법입니다. 지속성으로 합친 분지가 군집이 되고, 각 분지의 최저점이 대표점이 됩니다.

### 알고리즘

1. **이웃 그래프:** 원소마다 가장 가까운 32개를 찾습니다. FAISS 정확 탐색이 기본입니다. 저차원에서는 `graph="kdtree"`(정확 탐색)가 더 빠르고, `graph="hnsw"`나 `"nndescent"`로 근사 그래프를 쓸 수도 있습니다.
2. **기준 반경 r:** 16번째 이웃까지 거리의 중앙값입니다.
3. **들어 올리기:** 20스텝 동안 높이를 갱신합니다. 들어 올린 공간에서 r보다 가까운 이웃의 비율을 f라 하면 z += 0.05·r·(1 − 2f)입니다.
4. **내리막과 병합 (ToMATo):** 분지를 지속성 순으로 합쳐 정확히 k개를 남깁니다. k가 없으면 지속성 도표의 가장 큰 간격에서 자릅니다.
5. **깎기 (선택):** 밀도가 자기 분지 봉우리의 α배보다 낮은 원소를 잡음으로 둡니다.

데이터가 계속 들어오는 경우에는 `LiftStream`을 씁니다. 이웃 목록을 그 자리에서 고치고, 높이를 이전 값에서 이어서 갱신합니다.

### 실험 결과 요약 ([docs/results.md](docs/results.md))

| 질문 | 답 |
|---|---|
| 모양 있는 저차원 군집 | 반달·동심원·비스듬한 덩어리에서 ARI 0.99–1.00 (k-means 0.00–0.61) |
| 고차원 | 약함. 8차원 혼합 0.32 (k-means 0.74), MNIST 0.06 (0.41) |
| k-means 대체 (IVF·PQ·준지도 분류·주제 군집) | 0/4 (사전 기준) |
| 연속 밀도(ToMATo + kNN)보다 나은가 | 꾸준히 낫지는 않음. UMAP 2차원에서만 앞섬 |
| 변형 (지수 하강, 깎기, 군집 수 = 라벨 수, 스트림, 분지를 곱셈으로 깊게 파기) | 판정을 바꾸지 못함. 스트림은 0/3, 지수형 곱셈은 해롭고 포화형은 거의 영향 없음 |
| 이웃 수 m | 모형 자체를 바꿈. m = 4는 무너지고, m = 64는 고차원에서 조금 나음. 분지 부족은 어떤 m으로도 해결되지 않음 |
| 속도 | 시간의 95%가 이웃 그래프이고, 그래프 방법은 결과를 바꾸지 않음. NN-descent를 쓰면 k = 1024에서 FAISS k-means보다 빠름 (SIFT 9.1초 대 14.4초). 다만 검색 비용은 3–9배. 2차원에서는 KD-트리가 FAISS 정확 탐색보다 4–5배 빠름 |

**결론:** 볼록하지 않은 저차원 데이터에서는 쓸 만한 밀도 기반 군집법입니다. 그러나 k-means보다 빠르거나 나은 대안은 아닙니다.

## License

Apache-2.0
