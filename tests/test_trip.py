"""Unit tests for the Topological–Reaction-diffusion–Immunophysics (TRIP) package."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from algorithm.trip import (
    compute_bci_norm,
    compute_tac,
    compute_weighted_w2,
    estimate_chi_over_d,
    run_cohort_ot_transitions,
    run_section_trip_metrics,
)


class TestTripMetrics(unittest.TestCase):
    """Verify deterministic behaviour of TAC, BCInorm, chi/D, and W2 on synthetic geometries."""

    def test_tac_distinguishes_complete_ring_from_focal_cluster(self) -> None:
        rng = np.random.default_rng(42)
        tum_xy = rng.normal(loc=0.5, scale=0.03, size=(20, 2))
        angles_ring = np.linspace(-np.pi, np.pi, 32, endpoint=False)
        ring_xy = np.column_stack([0.5 + 0.25 * np.cos(angles_ring), 0.5 + 0.25 * np.sin(angles_ring)])

        xy_ring = np.vstack([tum_xy, ring_xy])
        m2d_ring = np.concatenate([np.zeros(20), np.full(32, 0.8)])
        tum_scores = np.concatenate([np.full(20, 1.5), np.zeros(32)])
        tac_ring = compute_tac(xy_ring, m2d_ring, tum_scores)
        self.assertAlmostEqual(tac_ring, 1.0, places=6)

        angles_focal = np.linspace(0.05, 0.30, 16)
        focal_xy = np.column_stack([0.5 + 0.25 * np.cos(angles_focal), 0.5 + 0.25 * np.sin(angles_focal)])
        xy_focal = np.vstack([tum_xy, focal_xy])
        m2d_focal = np.concatenate([np.zeros(20), np.full(16, 0.8)])
        tum_focal = np.concatenate([np.full(20, 1.5), np.zeros(16)])
        tac_focal = compute_tac(xy_focal, m2d_focal, tum_focal)
        self.assertLessEqual(tac_focal, 0.25)

    def test_tac_returns_nan_below_minimum_counts(self) -> None:
        xy = np.array([[0.1, 0.1], [0.2, 0.2], [0.8, 0.8], [0.9, 0.9]])
        m2d = np.array([0.5, 0.5, 0.0, 0.0])
        tum = np.array([0.0, 0.0, 1.0, 1.0])
        self.assertTrue(math.isnan(compute_tac(xy, m2d, tum)))

    def test_bci_norm_detects_persistent_annular_loop(self) -> None:
        theta = np.linspace(0.0, 2.0 * np.pi, 40, endpoint=False)
        ring_pts = np.column_stack([0.5 + 0.25 * np.cos(theta), 0.5 + 0.25 * np.sin(theta)])
        bg_pts = np.array([[0.0, 0.0], [1.0, 1.0], [0.0, 1.0], [1.0, 0.0]])
        xy = np.vstack([ring_pts, bg_pts])
        scores = np.concatenate([np.full(40, 0.9), np.zeros(4)])

        res_ring = compute_bci_norm(xy, scores)
        self.assertGreater(float(res_ring["bci_norm"]), 0.50)

        rng = np.random.default_rng(7)
        blob_pts = rng.normal(loc=0.5, scale=0.015, size=(40, 2))
        xy_blob = np.vstack([blob_pts, bg_pts])
        res_blob = compute_bci_norm(xy_blob, scores)
        self.assertLess(float(res_blob["bci_norm"]), 0.10)

    def test_chi_over_d_recovers_positive_exclusion_sign(self) -> None:
        gx, gy = np.meshgrid(np.linspace(0.0, 1.0, 25), np.linspace(0.0, 1.0, 25), indexing="ij")
        xy = np.column_stack([gx.ravel(), gy.ravel()])
        r2 = (xy[:, 0] - 0.5) ** 2 + (xy[:, 1] - 0.5) ** 2
        phi_m2d = np.exp(-r2 / 0.08)
        c_cd8 = np.exp(0.8 * phi_m2d)
        res = estimate_chi_over_d(xy, phi_m2d, c_cd8, sigma=1.0)
        self.assertFalse(math.isnan(float(res["chi_over_d"])))
        self.assertGreater(float(res["chi_over_d"]), 0.0)

    def test_weighted_w2_shift_sensitivity(self) -> None:
        rng = np.random.default_rng(123)
        xy_a = rng.normal(loc=0.0, scale=0.2, size=(500, 2))
        xy_b = rng.normal(loc=1.5, scale=0.2, size=(500, 2))
        w = np.ones(500)

        same = compute_weighted_w2(xy_a, w, xy_a.copy(), w, n_sub=500, n_boot=20, seed=1)
        shifted = compute_weighted_w2(xy_a, w, xy_b, w, n_sub=500, n_boot=20, seed=1)
        self.assertLess(float(same["w2_median"]), 0.40)
        self.assertGreater(float(shifted["w2_median"]), 2.00)
        self.assertGreater(float(shifted["w2_median"]), 5.0 * float(same["w2_median"]))
        self.assertLessEqual(float(shifted["ci_low"]), float(shifted["w2_median"]))
        self.assertGreaterEqual(float(shifted["ci_high"]), float(shifted["w2_median"]))

    def test_pipeline_cohort_execution(self) -> None:
        rng = np.random.default_rng(99)
        rows = []
        for stage, radius in [("TRNA", 0.10), ("NEADT", 0.35)]:
            theta = np.linspace(0.0, 2.0 * np.pi, 30, endpoint=False)
            m2d_xy = np.column_stack([0.5 + radius * np.cos(theta), 0.5 + radius * np.sin(theta)])
            bg_xy = rng.uniform(0.0, 1.0, size=(40, 2))
            xy = np.vstack([m2d_xy, bg_xy])
            for idx, (xv, yv) in enumerate(xy):
                is_ring = idx < 30
                rows.append(
                    {
                        "sample_id": f"{stage}_S1",
                        "condition": stage,
                        "x": float(xv),
                        "y": float(yv),
                        "M2d_score": 0.8 if is_ring else 0.05,
                        "CD8 T_score": 0.2 if is_ring else 0.6,
                        "Luminal PSMA+_score": 0.05 if is_ring else 1.2,
                    }
                )
        df = pd.DataFrame(rows)
        sec_metrics = run_section_trip_metrics(df)
        self.assertEqual(len(sec_metrics), 2)
        ot_df = run_cohort_ot_transitions(df, transitions=[("TRNA", "NEADT")], n_sub=40, n_boot=20, seed=5)
        self.assertEqual(len(ot_df), 2)


if __name__ == "__main__":
    unittest.main()
