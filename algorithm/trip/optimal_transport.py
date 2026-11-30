"""Score-weighted Wasserstein-2 (W2) optimal transport distance across disease stages."""

from __future__ import annotations

import numpy as np
import ot


def compute_weighted_w2(
    xy_a: np.ndarray,
    weights_a: np.ndarray | None,
    xy_b: np.ndarray,
    weights_b: np.ndarray | None,
    n_sub: int = 500,
    n_boot: int = 100,
    seed: int = 0,
) -> dict[str, float | np.ndarray]:
    """Compute bootstrap score-weighted 2-Wasserstein distance between two spatial distributions.

    Coordinates from both conditions are pooled and standardized along each axis so W2 is
    expressed in dimensionless standard-deviation units. In each bootstrap replicate, up to
    `n_sub` observations per condition are sampled with probability proportional to non-negative
    signature scores, and exact Earth Mover's Distance is solved under squared Euclidean cost.
    """
    xy_a = np.asarray(xy_a, dtype=float)
    xy_b = np.asarray(xy_b, dtype=float)
    if len(xy_a) == 0 or len(xy_b) == 0:
        raise ValueError("Both coordinate arrays must be non-empty.")

    pooled = np.vstack([xy_a, xy_b])
    mean_xy = pooled.mean(axis=0)
    std_xy = pooled.std(axis=0) + 1e-8
    a_norm = (xy_a - mean_xy) / std_xy
    b_norm = (xy_b - mean_xy) / std_xy

    def _prepare_probs(w: np.ndarray | None, n: int) -> np.ndarray:
        if w is None:
            return np.full(n, 1.0 / n, dtype=float)
        clipped = np.clip(np.asarray(w, dtype=float), 0.0, None)
        total = float(clipped.sum())
        if total <= 0.0:
            return np.full(n, 1.0 / n, dtype=float)
        return clipped / total

    prob_a = _prepare_probs(weights_a, len(a_norm))
    prob_b = _prepare_probs(weights_b, len(b_norm))

    rng = np.random.default_rng(seed)
    m_a = min(n_sub, len(a_norm))
    m_b = min(n_sub, len(b_norm))
    unif_a = np.full(m_a, 1.0 / m_a, dtype=float)
    unif_b = np.full(m_b, 1.0 / m_b, dtype=float)

    boot_vals = np.empty(n_boot, dtype=float)
    for rep in range(n_boot):
        idx_a = rng.choice(len(a_norm), size=m_a, replace=True, p=prob_a)
        idx_b = rng.choice(len(b_norm), size=m_b, replace=True, p=prob_b)
        sub_a = a_norm[idx_a]
        sub_b = b_norm[idx_b]
        cost_matrix = ot.dist(sub_a, sub_b, metric="sqeuclidean")
        plan = ot.emd(unif_a, unif_b, cost_matrix)
        boot_vals[rep] = float(np.sqrt(max(0.0, float(np.sum(plan * cost_matrix)))))

    return {
        "w2_median": float(np.median(boot_vals)),
        "ci_low": float(np.percentile(boot_vals, 2.5)),
        "ci_high": float(np.percentile(boot_vals, 97.5)),
        "bootstrap_samples": boot_vals,
    }
