#!/usr/bin/env python3
"""Generate Extended Data Figures ED2–ED4 from analysis CSV outputs."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from figures.plot_style import (  # noqa: E402
    CATEGORICAL_SLOTS,
    INK_SECONDARY,
    STAGE_ORDER_4,
    STAGE_ORDER_5,
    SURFACE_LIGHT,
    apply_publication_style,
    plot_stage_box_strip,
    save_dual_format,
    style_axis,
)


def render_ed2(ed_dir: Path, fig_dir: Path) -> None:
    """Render Extended Data Figure 2 (GSE278936 Visium M2d/CD8 ratio across disease stages)."""
    rat_csv = ed_dir / "ed2_visium_m2d_cd8_ratio.csv"
    if not rat_csv.exists():
        return

    rat = pd.read_csv(rat_csv)
    fig, ax = plt.subplots(1, 1, figsize=(4.2, 3.3))
    plot_stage_box_strip(ax, rat, "log2_m2d_over_cd8", "log2(M2d / CD8 score)", stages=STAGE_ORDER_5)
    ax.set_title("Visium M2d/CD8 balance")
    style_axis(ax, "A")

    fig.tight_layout()
    save_dual_format(fig, fig_dir / "Extended_Data_Figure_2")


def render_ed3(ed_dir: Path, cp_csv: Path, fig_dir: Path) -> None:
    """Render Extended Data Figure 3 (Clark–Evans R, spatial AR(1), CV, and Delta_BIC null)."""
    dis_csv = ed_dir / "ed3_spatial_disorder_metrics.csv"
    null_csv = ed_dir / "ed3_delta_bic_permutation_null.csv"
    if not dis_csv.exists():
        return

    dis = pd.read_csv(dis_csv)
    fig, axes = plt.subplots(1, 4, figsize=(13.5, 3.3))

    plot_stage_box_strip(axes[0], dis, "clark_evans_R", "Clark-Evans aggregation R", stages=STAGE_ORDER_4)
    axes[0].axhline(1.0, color=INK_SECONDARY, linestyle="--", linewidth=0.8)
    axes[0].set_title("M2d aggregation index")
    style_axis(axes[0], "A")

    plot_stage_box_strip(axes[1], dis, "spatial_ar1", "Spatial lag-1 AR(1)", stages=STAGE_ORDER_4)
    axes[1].set_title("Spatial autocorrelation")
    style_axis(axes[1], "B")

    plot_stage_box_strip(axes[2], dis, "m2d_cv", "M2d coefficient of variation", stages=STAGE_ORDER_4)
    axes[2].set_title("Within-section dispersion")
    style_axis(axes[2], "C")

    if null_csv.exists():
        ndf = pd.read_csv(null_csv)
        axes[3].hist(ndf["perm_delta_bic"], bins=30, color="#c4c3bd", edgecolor=SURFACE_LIGHT)
        if cp_csv.exists():
            obs_dbic = float(pd.read_csv(cp_csv).iloc[0]["delta_bic"])
            axes[3].axvline(obs_dbic, color=CATEGORICAL_SLOTS[1], linewidth=1.8, label=f"Observed={obs_dbic:.1f}")
            axes[3].legend(loc="upper right")
        axes[3].set_xlabel("Permutation Delta BIC")
        axes[3].set_ylabel("Count (1,000 permutations)")
        axes[3].set_title("Changepoint permutation null")
        style_axis(axes[3], "D")

    fig.tight_layout()
    save_dual_format(fig, fig_dir / "Extended_Data_Figure_3")


def render_ed4(ed_dir: Path, fig_dir: Path) -> None:
    """Render Extended Data Figure 4 (TCGA Gleason/coexpression, Molgora 2020 benchmark, 26-cancer waterfall)."""
    gs_csv = ed_dir / "ed4a_tcga_prad_trem2_by_gleason.csv"
    co_csv = ed_dir / "ed4c_tcga_prad_trem2_coexpression.csv"
    mol_csv = ed_dir / "ed4e_molgora2020_published_benchmark.csv"
    pan_csv = ed_dir / "ed4f_tcga_26cancer_trem2_exhaustion_waterfall.csv"
    if not any(p.exists() for p in (gs_csv, co_csv, mol_csv, pan_csv)):
        return

    fig, axes = plt.subplots(1, 4, figsize=(14.5, 3.4))

    if gs_csv.exists():
        gs = pd.read_csv(gs_csv)
        axes[0].bar(gs["gleason_score"].astype(str), gs["median"], color=CATEGORICAL_SLOTS[0], width=0.55)
        axes[0].set_xlabel("Gleason score")
        axes[0].set_ylabel("Median TREM2 expression")
        axes[0].set_title("TCGA-PRAD Gleason")
        style_axis(axes[0], "A")

    if co_csv.exists():
        co = pd.read_csv(co_csv).sort_values("spearman_rho", ascending=True)
        y_pos = np.arange(len(co))
        axes[1].barh(y_pos, co["spearman_rho"], color=CATEGORICAL_SLOTS[2], height=0.58)
        axes[1].set_yticks(y_pos)
        axes[1].set_yticklabels(co["gene"])
        axes[1].set_xlabel("Spearman rho with TREM2")
        axes[1].set_title("TCGA-PRAD co-expression")
        style_axis(axes[1], "C", grid_axis="x")

    if mol_csv.exists():
        mol = pd.read_csv(mol_csv)
        y_pos = np.arange(len(mol))
        axes[2].barh(y_pos, mol["normalized_tumor_volume_ratio"], color=CATEGORICAL_SLOTS[1], height=0.55)
        axes[2].set_yticks(y_pos)
        axes[2].set_yticklabels(mol["arm"])
        axes[2].set_xlabel("Relative tumour volume (Molgora et al. 2020)")
        axes[2].set_title("Published preclinical benchmark")
        style_axis(axes[2], "E", grid_axis="x")

    if pan_csv.exists():
        pan = pd.read_csv(pan_csv)
        x_pos = np.arange(len(pan))
        colors = [CATEGORICAL_SLOTS[1] if c == "PRAD" else CATEGORICAL_SLOTS[0] for c in pan["cancer_type"]]
        axes[3].bar(x_pos, pan["spearman_rho"], color=colors, width=0.75)
        axes[3].set_xticks(x_pos)
        axes[3].set_xticklabels(pan["cancer_type"], rotation=90, fontsize=6.5)
        axes[3].set_ylabel("Spearman rho (TREM2 vs Exhaustion)")
        axes[3].set_title("TCGA 26-cancer waterfall")
        style_axis(axes[3], "F")

    fig.tight_layout()
    save_dual_format(fig, fig_dir / "Extended_Data_Figure_4")


def main() -> None:
    parser = argparse.ArgumentParser(description="Render Extended Data Figures ED2-ED4.")
    parser.add_argument("--output-root", type=Path, default=Path("output"))
    parser.add_argument("--figures-dir", type=Path, default=Path("output/figures_extended_data"))
    args = parser.parse_args()

    apply_publication_style()
    render_ed2(args.output_root / "extended_data", args.figures_dir)
    render_ed3(
        args.output_root / "extended_data",
        args.output_root / "fig6_heterogeneity_osdr" / "fig6a_bic_changepoint.csv",
        args.figures_dir,
    )
    render_ed4(args.output_root / "extended_data", args.figures_dir)
    print(f"Rendered Extended Data Figures ED2-ED4 -> {args.figures_dir}")


if __name__ == "__main__":
    main()
