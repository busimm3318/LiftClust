"""LiftClust: clustering by lifting every element along an extra height axis.

    from liftclust import LiftClust

    lc = LiftClust(n_clusters=2).fit(X)
    lc.labels_, lc.representatives_, lc.heights_
"""
from .core import DEFAULTS, LiftClust, knn_graph, lift, lift_cluster, merge, n_minima, reference_radius, shave
from .stream import LiftStream

__version__ = "0.1.0"
__all__ = ["DEFAULTS", "LiftClust", "LiftStream", "knn_graph", "lift", "lift_cluster", "merge", "n_minima",
           "reference_radius", "shave"]
