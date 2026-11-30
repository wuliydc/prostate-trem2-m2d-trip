#!/usr/bin/env python3
"""Main Text Analysis — Figure 3 (Panels C–E): Efferocytosis flow cytometry with MERTK inhibition (UNC2025).

Reproduces
----------
- Figure 3C–E: Co-culture of F4/80+ RAW 264.7 macrophages with CFSE-labelled apoptotic TRAMP-C2
  prostate tumour cells with or without 2 uM UNC2025 (selective MERTK tyrosine kinase inhibitor).
- Sequential flow gating on raw `.fcs` files:
  1. Debris exclusion: `FSC-A > 3.0e5` and `1.0e5 < SSC-A < 1.5e6`
  2. Singlet gate: `FSC-H / FSC-A > 0.50`
  3. Macrophage lineage gate: `F4/80-APC-A > 3.0e4`
  4. Efferocytic uptake gate: `CFSE (FITC-A)` threshold calibrated at the 99.5th percentile of
     macrophage-only control tubes.
- Statistical inference: Logit-transformed Welch two-sample t-tests (`logit(p) = ln(p / (1 - p))`)
  for % CFSE+ uptake and Welch t-tests on log10 CFSE MFI, with Holm step-down adjustment.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import fcsparser
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

FSC_MIN: float = 3.0e5
SSC_MIN: float = 1.0e5
SSC_MAX: float = 1.5e6
SINGLET_RATIO_MIN: float = 0.50
F480_APC_MIN: float = 3.0e4


def find_channel(columns: list[str], patterns: tuple[str, ...]) -> str:
    """Locate the first FCS channel matching any substring in `patterns`."""
    for pat in patterns:
        for col in columns:
            if pat.lower() in col.lower():
                return col
    raise KeyError(f"Could not find channel matching {patterns} in FCS columns: {columns}")


def gate_f480_macrophages(df: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """Apply debris, singlet, and F4/80+ macrophage gating to a raw FCS event table."""
    cols = list(df.columns)
    fsc_a = find_channel(cols, ("FSC-A", "FSC_A"))
    fsc_h = find_channel(cols, ("FSC-H", "FSC_H"))
    ssc_a = find_channel(cols, ("SSC-A", "SSC_A"))
    apc_a = find_channel(cols, ("APC-A", "F4/80", "F4-80"))
    cfse_a = find_channel(cols, ("FITC-A", "CFSE", "B530-A", "BL1-A"))

    fsc_vals = df[fsc_a].to_numpy(dtype=float)
    ssc_vals = df[ssc_a].to_numpy(dtype=float)
    ratio = df[fsc_h].to_numpy(dtype=float) / np.maximum(fsc_vals, 1.0)
    apc_vals = df[apc_a].to_numpy(dtype=float)

    keep = (
        (fsc_vals > FSC_MIN)
        & (ssc_vals > SSC_MIN)
        & (ssc_vals < SSC_MAX)
        & (ratio > SINGLET_RATIO_MIN)
        & (apc_vals > F480_APC_MIN)
    )
    return df.loc[keep].copy(), cfse_a


def logit_proportion(pct: np.ndarray) -> np.ndarray:
    """Transform percentage values in (0, 100) to the logit scale."""
    p = np.clip(np.asarray(pct, dtype=float) / 100.0, 1e-4, 1.0 - 1e-4)
    return np.log(p / (1.0 - p))


def analyze_efferocytosis_fcs(manifest_csv: Path, output_dir: Path) -> None:
    """Quantify CFSE+ macrophage uptake % and CFSE MFI from FCS files listed in `manifest_csv`.

    Expected manifest columns: `sample_id`, `group` (`Control`, `Apop_TRAMPC2`, `Apop_TRAMPC2_UNC2025`), `fcs_path`.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(manifest_csv)

    gated_store: list[tuple[pd.Series, pd.DataFrame, str]] = []
    ctrl_cfse_pool: list[np.ndarray] = []

    for _, row in manifest.iterrows():
        _, events = fcsparser.parse(str(row["fcs_path"]), reformat_meta=True)
        gated, cfse_col = gate_f480_macrophages(events)
        gated_store.append((row, gated, cfse_col))
        if str(row["group"]) == "Control":
            ctrl_cfse_pool.append(gated[cfse_col].to_numpy(dtype=float))

    if not ctrl_cfse_pool:
        raise ValueError("Manifest must include at least one `Control` macrophage-only FCS file to calibrate CFSE gate.")
    cfse_threshold = float(np.percentile(np.concatenate(ctrl_cfse_pool), 99.5))

    tube_rows = []
    for row, gated, cfse_col in gated_store:
        cfse_vals = gated[cfse_col].to_numpy(dtype=float)
        pos_mask = cfse_vals > cfse_threshold
        tube_rows.append(
            {
                "sample_id": str(row["sample_id"]),
                "group": str(row["group"]),
                "n_f480_macrophages": int(len(cfse_vals)),
                "cfse_threshold": cfse_threshold,
                "cfse_positive_pct": float(100.0 * pos_mask.mean()),
                "cfse_mean_mfi": float(np.mean(np.clip(cfse_vals, 1.0, None))),
                "cfse_geom_mfi": float(np.exp(np.mean(np.log(np.clip(cfse_vals, 1.0, None))))),
            }
        )

    tube_df = pd.DataFrame(tube_rows)
    tube_df.to_csv(output_dir / "fig3de_efferocytosis_tube_metrics.csv", index=False)

    comparisons = [
        ("Apop_TRAMPC2", "Control"),
        ("Apop_TRAMPC2_UNC2025", "Apop_TRAMPC2"),
    ]
    stat_rows = []
    for grp_a, grp_b in comparisons:
        sub_a = tube_df[tube_df["group"] == grp_a]
        sub_b = tube_df[tube_df["group"] == grp_b]
        if len(sub_a) < 2 or len(sub_b) < 2:
            continue
        t_pct, p_pct = stats.ttest_ind(
            logit_proportion(sub_a["cfse_positive_pct"].to_numpy()),
            logit_proportion(sub_b["cfse_positive_pct"].to_numpy()),
            equal_var=False,
        )
        t_mfi, p_mfi = stats.ttest_ind(
            np.log10(sub_a["cfse_mean_mfi"].to_numpy()),
            np.log10(sub_b["cfse_mean_mfi"].to_numpy()),
            equal_var=False,
        )
        stat_rows.append(
            {
                "metric": "cfse_positive_pct_logit_welch",
                "group_a": grp_a,
                "group_b": grp_b,
                "mean_a": float(sub_a["cfse_positive_pct"].mean()),
                "mean_b": float(sub_b["cfse_positive_pct"].mean()),
                "t_stat": float(t_pct),
                "p_value": float(p_pct),
            }
        )
        stat_rows.append(
            {
                "metric": "cfse_mean_mfi_log10_welch",
                "group_a": grp_a,
                "group_b": grp_b,
                "mean_a": float(sub_a["cfse_mean_mfi"].mean()),
                "mean_b": float(sub_b["cfse_mean_mfi"].mean()),
                "t_stat": float(t_mfi),
                "p_value": float(p_mfi),
            }
        )

    stat_df = pd.DataFrame(stat_rows)
    if not stat_df.empty:
        for metric_name, idx in stat_df.groupby("metric").groups.items():
            stat_df.loc[idx, "p_holm"] = multipletests(stat_df.loc[idx, "p_value"].to_numpy(), method="holm")[1]
    stat_df.to_csv(output_dir / "fig3de_efferocytosis_stats.csv", index=False)
    print(f"Saved Figure 3C-E efferocytosis flow cytometry metrics -> {output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze Figure 3C-E efferocytosis FCS data.")
    parser.add_argument("--manifest", type=Path, default=Path("data/raw/flow_efferocytosis/manifest.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("output/fig3_efferocytosis_flow"))
    args = parser.parse_args()
    if args.manifest.exists():
        analyze_efferocytosis_fcs(args.manifest, args.output_dir)


if __name__ == "__main__":
    main()
