"""Reaction-diffusion chemotactic-exclusion ratio (chi/D) estimation on spatial grids."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter, sobel
from scipy.spatial import KDTree

from .topology import normalize_section_coords


def score_to_grid_field(
    xy_norm: np.ndarray,
    scores: np.ndarray,
    grid_n: int = 30,
    k_neighbors: int = 5,
    sigma: float = 2.0,
) -> np.ndarray:
    """Interpolate spot-level scores onto a regular n x n grid using k-NN IDW and Gaussian smoothing."""
    xy_norm = np.asarray(xy_norm, dtype=float)
    scores = np.asarray(scores, dtype=float)

    edges = np.linspace(0.0, 1.0, grid_n + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    gx, gy = np.meshgrid(centers, centers, indexing="ij")
    grid_pts = np.column_stack([gx.ravel(), gy.ravel()])

    k_eff = min(k_neighbors, len(xy_norm))
    tree = KDTree(xy_norm)
    dists, idxs = tree.query(grid_pts, k=k_eff)
    if k_eff == 1:
        dists = dists[:, None]
        idxs = idxs[:, None]

    weights = 1.0 / (dists + 1e-8)
    weights /= weights.sum(axis=1, keepdims=True)
    interpolated = (weights * scores[idxs]).sum(axis=1).reshape(grid_n, grid_n)
    return gaussian_filter(interpolated, sigma=sigma)


def estimate_chi_over_d(
    xy: np.ndarray,
    m2d_scores: np.ndarray,
    cd8_scores: np.ndarray,
    grid_n: int = 30,
    k_neighbors: int = 5,
    sigma: float = 2.0,
    min_spots: int = 50,
    denom_percentile: float = 30.0,
    min_valid_cells: int = 6,
) -> dict[str, float | np.ndarray]:
    """Estimate the chemotactic-exclusion ratio chi/D from smoothed M2d and CD8+ T-cell fields.

    Under quasi-steady-state flux balance, `chi / D` is estimated as the spatial median of
    `laplacian(C_T) / (C_T * |grad(phi_M2d)|)` over active interface grid cells exceeding
    `denom_percentile` of positive `C_T * |grad(phi_M2d)|` values.
    """
    xy = np.asarray(xy, dtype=float)
    m2d_scores = np.asarray(m2d_scores, dtype=float)
    cd8_scores = np.clip(np.asarray(cd8_scores, dtype=float), 0.0, None)

    if len(xy) < min_spots:
        return {"chi_over_d": float("nan"), "n_valid_cells": 0}

    xy_norm = normalize_section_coords(xy)
    phi_m2d = score_to_grid_field(xy_norm, m2d_scores, grid_n=grid_n, k_neighbors=k_neighbors, sigma=sigma)
    c_cd8 = score_to_grid_field(xy_norm, cd8_scores, grid_n=grid_n, k_neighbors=k_neighbors, sigma=sigma)

    grad_x = sobel(phi_m2d, axis=0)
    grad_y = sobel(phi_m2d, axis=1)
    grad_mag = np.sqrt(grad_x ** 2 + grad_y ** 2)

    laplacian_c = (
        np.roll(c_cd8, 1, axis=0)
        + np.roll(c_cd8, -1, axis=0)
        + np.roll(c_cd8, 1, axis=1)
        + np.roll(c_cd8, -1, axis=1)
        - 4.0 * c_cd8
    )

    denom = c_cd8 * grad_mag
    pos_denom = denom[denom > 0]
    if len(pos_denom) == 0:
        return {"chi_over_d": float("nan"), "n_valid_cells": 0, "phi_m2d": phi_m2d, "c_cd8": c_cd8}

    cutoff = float(np.percentile(pos_denom, denom_percentile))
    mask = denom > cutoff
    n_valid = int(mask.sum())
    if n_valid < min_valid_cells:
        chi_over_d = float("nan")
    else:
        chi_over_d = float(np.median(laplacian_c[mask] / denom[mask]))

    return {
        "chi_over_d": chi_over_d,
        "n_valid_cells": n_valid,
        "phi_m2d": phi_m2d,
        "c_cd8": c_cd8,
    }
