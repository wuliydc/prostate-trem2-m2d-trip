"""Cohort-level TRIP execution pipeline for multi-section spatial transcriptomics."""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

from .optimal_transport import compute_weighted_w2
from .pde import estimate_chi_over_d
from .topology import compute_bci_norm, compute_tac, normalize_section_coords

STAGE_ORDER: tuple[str, ...] = ("BPH", "TRNA", "NEADT", "CRPC")
DEFAULT_TRANSITIONS: tuple[tuple[str, str], ...] = (
    ("BPH", "TRNA"),
    ("TRNA", "NEADT"),
    ("NEADT", "CRPC"),
    ("BPH", "CRPC"),
)


def run_section_trip_metrics(
    sections: pd.DataFrame,
    sample_col: str = "sample_id",
    stage_col: str = "condition",
    x_col: str = "x",
    y_col: str = "y",
    m2d_col: str = "M2d_score",
    cd8_col: str = "CD8 T_score",
    tumor_col: str = "Luminal PSMA+_score",
    m2d_thresh: float = 0.20,
) -> pd.DataFrame:
    """Evaluate TAC, BCInorm, and chi/D across all sections in a spatial cohort table."""
    rows: list[dict[str, object]] = []
    for sample_id, grp in sections.groupby(sample_col, observed=True):
        stage = str(grp[stage_col].iloc[0])
        xy = grp[[x_col, y_col]].to_numpy(dtype=float)
        m2d_s = grp[m2d_col].to_numpy(dtype=float)
        cd8_s = grp[cd8_col].to_numpy(dtype=float)
        tum_s = grp[tumor_col].to_numpy(dtype=float)

        tac = compute_tac(xy, m2d_s, tum_s, m2d_thresh=m2d_thresh)
        tda = compute_bci_norm(xy, m2d_s, m2d_thresh=m2d_thresh)
        pde = estimate_chi_over_d(xy, m2d_s, cd8_s)

        rows.append(
            {
                "sample_id": str(sample_id),
                "condition": stage,
                "n_spots": int(len(xy)),
                "n_m2d": int(tda["n_m2d"]),
                "n_h1": int(tda["n_h1"]),
                "TAC": tac,
                "BCI": float(tda["bci"]),
                "BCI_norm": float(tda["bci_norm"]),
                "chi_over_D": float(pde["chi_over_d"]),
            }
        )
    return pd.DataFrame(rows)


def run_cohort_ot_transitions(
    sections: pd.DataFrame,
    transitions: Iterable[tuple[str, str]] = DEFAULT_TRANSITIONS,
    sample_col: str = "sample_id",
    stage_col: str = "condition",
    x_col: str = "x",
    y_col: str = "y",
    score_cols: tuple[tuple[str, str], ...] = (("M2d_score", "M2d"), ("CD8 T_score", "CD8 T")),
    n_sub: int = 500,
    n_boot: int = 100,
    seed: int = 0,
) -> pd.DataFrame:
    """Compute score-weighted W2 distances across specified stage transitions."""
    normed_parts = []
    for _, grp in sections.groupby(sample_col, observed=True):
        part = grp.copy()
        xy_norm = normalize_section_coords(grp[[x_col, y_col]].to_numpy(dtype=float))
        part["_x_norm"] = xy_norm[:, 0]
        part["_y_norm"] = xy_norm[:, 1]
        normed_parts.append(part)
    df_norm = pd.concat(normed_parts, ignore_index=True)

    records: list[dict[str, object]] = []
    for score_col, label in score_cols:
        for stage_a, stage_b in transitions:
            sub_a = df_norm[df_norm[stage_col] == stage_a]
            sub_b = df_norm[df_norm[stage_col] == stage_b]
            if len(sub_a) < 20 or len(sub_b) < 20:
                continue
            res = compute_weighted_w2(
                sub_a[["_x_norm", "_y_norm"]].to_numpy(dtype=float),
                sub_a[score_col].to_numpy(dtype=float),
                sub_b[["_x_norm", "_y_norm"]].to_numpy(dtype=float),
                sub_b[score_col].to_numpy(dtype=float),
                n_sub=n_sub,
                n_boot=n_boot,
                seed=seed,
            )
            records.append(
                {
                    "cell_population": label,
                    "transition": f"{stage_a}->{stage_b}",
                    "stage_from": stage_a,
                    "stage_to": stage_b,
                    "W2_median": res["w2_median"],
                    "CI_2p5": res["ci_low"],
                    "CI_97p5": res["ci_high"],
                    "n_spots_from": int(len(sub_a)),
                    "n_spots_to": int(len(sub_b)),
                }
            )
    return pd.DataFrame(records)
