"""Synthetic data used by the experiments."""
from __future__ import annotations

import numpy as np


def gmm(n, d, k_true, sep=4.0, seed=0, dtype=np.float64):
    """Isotropic Gaussian mixture: k_true means drawn N(0, sep^2), unit-variance components, uniform weights.

    Returns ``(X, z, means)``. Generation is chunked so very large n fits."""
    rng = np.random.default_rng(seed)
    means = rng.normal(scale=sep, size=(k_true, d))
    z = rng.integers(k_true, size=n)
    X = np.empty((n, d), dtype=dtype)
    step = 1 << 20
    if n <= step:
        X[:] = means[z] + rng.normal(size=(n, d))
    else:
        noise_rng = np.random.default_rng([seed, 1])
        for s in range(0, n, step):
            e = min(n, s + step)
            X[s:e] = means[z[s:e]] + noise_rng.normal(size=(e - s, d))
    return X, z, means
