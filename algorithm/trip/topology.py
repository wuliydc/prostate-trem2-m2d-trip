"""Topological barrier metrics: Tumour Angular Coverage (TAC) and H1 Barrier Connectivity Index (BCInorm)."""

from __future__ import annotations

import numpy as np
from ripser import ripser


def normalize_section_coords(xy: np.ndarray) -> np.ndarray:
    """Min-max normalize 2D coordinates within a tissue section onto [0, 1]^2."""
    xy = np.asarray(xy, dtype=float)
    if xy.ndim != 2 or xy.shape[1] != 2 or len(xy) == 0:
        raise ValueError("xy must be a non-empty (N, 2) array of 2D coordinates.")
    span = xy.max(axis=0) - xy.min(axis=0)
    return (xy - xy.min(axis=0)) / (span + 1e-8)


def compute_tac(
    xy: np.ndarray,
    m2d_scores: np.ndarray,
    tumor_scores: np.ndarray,
    m2d_thresh: float = 0.20,
    tumor_quantile: float = 0.75,
    n_sectors: int = 8,
    min_m2d: int = 4,
    min_tumor: int = 3,
) -> float:
    """Compute Tumour Angular Coverage (TAC) across angular sectors around the tumour centroid.

    Parameters
    ----------
    xy : np.ndarray
        Spot or cell coordinates of shape (N, 2).
    m2d_scores : np.ndarray
        Continuous M2d signature score per observation.
    tumor_scores : np.ndarray
        Continuous PSMA+ luminal tumour signature score per observation.
    m2d_thresh : float, default=0.20
        Minimum M2d signature score defining M2d+ observations.
    tumor_quantile : float, default=0.75
        Quantile among positive tumour scores used to identify tumour core spots.
    n_sectors : int, default=8
        Number of equal angular sectors (8 x 45 degrees) partitioning [-pi, pi).
    min_m2d : int, default=4
        Minimum M2d+ observations required for angular coverage evaluation.
    min_tumor : int, default=3
        Minimum PSMA+ tumour observations required to define a stable centroid.

    Returns
    -------
    float
        Fraction of angular sectors containing at least one M2d+ observation in [0, 1],
        or NaN if sample-size thresholds are not met.
    """
    xy = np.asarray(xy, dtype=float)
    m2d_scores = np.asarray(m2d_scores, dtype=float)
    tumor_scores = np.asarray(tumor_scores, dtype=float)

    pos_tum = tumor_scores[tumor_scores > 0]
    if len(pos_tum) < min_tumor:
        return float("nan")
    tum_cutoff = float(np.quantile(pos_tum, tumor_quantile))
    tum_mask = tumor_scores >= tum_cutoff
    if int(tum_mask.sum()) < min_tumor:
        tum_mask = tumor_scores > 0

    m2d_mask = m2d_scores > m2d_thresh
    if int(m2d_mask.sum()) < min_m2d or int(tum_mask.sum()) < min_tumor:
        return float("nan")

    centroid = xy[tum_mask].mean(axis=0)
    rel = xy[m2d_mask] - centroid
    angles = np.arctan2(rel[:, 1], rel[:, 0])
    sector_edges = np.linspace(-np.pi, np.pi, n_sectors + 1)
    counts, _ = np.histogram(angles, bins=sector_edges)
    return float(np.mean(counts > 0))


def compute_bci_norm(
    xy: np.ndarray,
    m2d_scores: np.ndarray,
    m2d_thresh: float = 0.20,
    min_m2d: int = 8,
    scale_frac: float = 0.40,
) -> dict[str, float | int]:
    """Compute Vietoris-Rips H1 persistent homology Barrier Connectivity Index (BCInorm).

    Coordinates are normalized to [0, 1]^2 per section, and H1 persistence is evaluated
    up to `scale_frac * sqrt(2)` (40% of the unit-square diagonal). `BCInorm` is the
    maximum finite H1 loop lifetime normalized by the maximum filtration scale.
    """
    xy_norm = normalize_section_coords(xy)
    m2d_scores = np.asarray(m2d_scores, dtype=float)
    pts = xy_norm[m2d_scores > m2d_thresh]
    n_m2d = int(len(pts))

    if n_m2d < min_m2d:
        return {
            "n_m2d": n_m2d,
            "n_h1": 0,
            "bci": float("nan"),
            "bci_norm": float("nan"),
        }

    max_scale = float(np.sqrt(2.0) * scale_frac)
    dgms = ripser(pts, maxdim=1, thresh=max_scale)["dgms"]
    h1 = dgms[1] if len(dgms) > 1 else np.empty((0, 2))
    finite_h1 = h1[np.isfinite(h1[:, 1])] if len(h1) > 0 else np.empty((0, 2))

    if len(finite_h1) == 0:
        bci = 0.0
    else:
        lifetimes = finite_h1[:, 1] - finite_h1[:, 0]
        bci = float(np.max(lifetimes))

    return {
        "n_m2d": n_m2d,
        "n_h1": int(len(finite_h1)),
        "bci": bci,
        "bci_norm": float(bci / max_scale),
    }
