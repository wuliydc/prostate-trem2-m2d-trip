#!/usr/bin/env python3
"""Generate quantitative panels for Main Figures 1 and 3–7 from analysis CSV outputs.

Notes
-----
- Reads quantitative summary tables written by `analysis/main_text/`.
- Conceptual biological schematics (Figures 1A, 4H, and 5A) are excluded.
"""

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
    INK_PRIMARY,
    INK_SECONDARY,
    STAGE_ORDER_4,
    STAGE_ORDER_5,
    STAGE_PALETTE,
    SURFACE_LIGHT,
    apply_publication_style,
    plot_paired_slope,
    plot_stage_box_strip,
    save_dual_format,
    style_axis,
)


def render_figure1(in_dir: Path, fig_dir: Path) -> None:
    """Render Figure 1 quantitative barrier panels (1C, 1D, 1F, 1H, 1I)."""
    sec_csv = in_dir / "visium_barrier_per_sample.csv"
    rad_csv = in_dir / "fig1h_radial_decay_bins.csv"
    fit_csv = in_dir / "fig1h_radial_decay_fit.csv"
    sens_csv = in_dir / "fig1i_distance_cutoff_sensitivity.csv"
    if not sec_csv.exists():
        return

    sec_df = pd.read_csv(sec_csv)
    fig, axes = plt.subplots(1, 5, figsize=(16.0, 3.3))

    plot_stage_box_strip(axes[0], sec_df, "psma_m2d_density_pct", "PSMA+ zone M2d+ spots (%)", stages=STAGE_ORDER_4)
    axes[0].set_title("Intratumoral M2d density")
    style_axis(axes[0], "C")

    plot_stage_box_strip(axes[1], sec_df, "median_cd8_dist_um", "Median CD8+ to tumour (um)", stages=STAGE_ORDER_4)
    axes[1].set_title("CD8+ exclusion distance")
    style_axis(axes[1], "D")

    paired_long = pd.concat(
        [
            sec_df[["sample_id", "m2d_peri"]].rename(columns={"m2d_peri": "m2d_pct"}).assign(zone="Peri"),
            sec_df[["sample_id", "m2d_distal"]].rename(columns={"m2d_distal": "m2d_pct"}).assign(zone="Distal"),
        ],
        ignore_index=True,
    )
    plot_paired_slope(axes[2], paired_long, "sample_id", "zone", "m2d_pct", ("Peri", "Distal"), ("<=200 um", ">200 um"), "M2d+ spots (%)")
    axes[2].set_title("Peritumoral enrichment")
    style_axis(axes[2], "F")

    if rad_csv.exists():
        rad_df = pd.read_csv(rad_csv)
        axes[3].errorbar(
            rad_df["distance_bin"],
            rad_df["mean"],
            yerr=rad_df["sem"],
            fmt="o",
            color=CATEGORICAL_SLOTS[0],
            markersize=4.5,
            capsize=2.0,
            linewidth=1.1,
            label="Observed bin mean",
        )
        if fit_csv.exists():
            fit = pd.read_csv(fit_csv).iloc[0]
            d_grid = np.linspace(float(rad_df["distance_bin"].min()), float(rad_df["distance_bin"].max()), 100)
            y_grid = float(fit["amplitude_A"]) * np.exp(-d_grid / float(fit["lambda_1e_um"]))
            axes[3].plot(d_grid, y_grid, color=CATEGORICAL_SLOTS[1], linewidth=1.8, label=f"lambda={fit['lambda_1e_um']:.1f} um")
            axes[3].legend(loc="upper right")
        axes[3].set_xlabel("Distance from M2d+ core (um)")
        axes[3].set_ylabel("Mean M2d score")
        axes[3].set_title("Radial barrier decay")
        style_axis(axes[3], "H")

    if sens_csv.exists():
        sens_df = pd.read_csv(sens_csv)
        axes[4].plot(sens_df["peri_cutoff_um"], sens_df["cohens_dz"], "-o", color=CATEGORICAL_SLOTS[2], linewidth=1.8, markersize=5)
        axes[4].axhline(0.0, color=INK_SECONDARY, linestyle="--", linewidth=0.8)
        axes[4].set_xlabel("Peritumoral cutoff (um)")
        axes[4].set_ylabel("Paired effect size (Cohen's dz)")
        axes[4].set_title("Cutoff robustness")
        style_axis(axes[4], "I")

    fig.tight_layout()
    save_dual_format(fig, fig_dir / "Figure_1_Quantitative_Panels")


def render_figure3(prog_dir: Path, flow_dir: Path, fig_dir: Path) -> None:
    """Render Figure 3 macrophage receptor programme and efferocytosis flow cytometry panels."""
    ulm_csv = prog_dir / "fig3a_xenium_receptor_ulm_pooled.csv"
    gse_csv = prog_dir / "fig3b_gse181294_receptor_tf_stats.csv"
    tube_csv = flow_dir / "fig3de_efferocytosis_tube_metrics.csv"
    if not (ulm_csv.exists() or gse_csv.exists() or tube_csv.exists()):
        return

    fig, axes = plt.subplots(1, 4, figsize=(13.5, 3.3))

    if ulm_csv.exists():
        ulm = pd.read_csv(ulm_csv)
        sub = ulm[(~ulm["is_placebo"]) & (ulm["programme"].isin(["curated:LXR_efferocytosis", "curated:Resolution", "curated:TREM2_DAM"]))].copy()
        if not sub.empty:
            piv = sub.pivot_table(index="feature", columns="programme", values="pooled_beta")
            im = axes[0].imshow(piv.to_numpy(dtype=float), cmap="RdBu_r", vmin=-0.35, vmax=0.35, aspect="auto")
            axes[0].set_xticks(np.arange(len(piv.columns)))
            axes[0].set_xticklabels(piv.columns, rotation=30, ha="right")
            axes[0].set_yticks(np.arange(len(piv.index)))
            axes[0].set_yticklabels(piv.index)
            plt.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04, label="Pooled HC3 beta")
        axes[0].set_title("Receptor-coupled ULM")
        style_axis(axes[0], "A", grid_axis="none")

    if gse_csv.exists():
        gse = pd.read_csv(gse_csv)
        y_pos = np.arange(len(gse))
        colors = [CATEGORICAL_SLOTS[0] if r == "Efferocytic_LXR_axis" else "#9a9992" for r in gse["role"]]
        axes[1].barh(y_pos, gse["hc3_tumor_vs_adj_beta"], color=colors, height=0.55)
        axes[1].axvline(0.0, color=INK_SECONDARY, linewidth=0.8, linestyle="--")
        axes[1].set_yticks(y_pos)
        axes[1].set_yticklabels(gse["gene"])
        axes[1].set_xlabel("Depth-adjusted beta (Tumour vs Adj)")
        axes[1].set_title("GSE181294 untreated")
        style_axis(axes[1], "B", grid_axis="x")

    if tube_csv.exists():
        tubes = pd.read_csv(tube_csv).rename(columns={"group": "condition"})
        grp_order = ("Control", "Apop_TRAMPC2", "Apop_TRAMPC2_UNC2025")
        plot_stage_box_strip(axes[2], tubes, "cfse_positive_pct", "CFSE+ F4/80+ macrophages (%)", stages=grp_order)
        axes[2].set_title("Efferocytic uptake (%)")
        axes[2].tick_params(axis="x", rotation=20)
        style_axis(axes[2], "D")

        plot_stage_box_strip(axes[3], tubes, "cfse_mean_mfi", "CFSE MFI (a.u.)", stages=grp_order)
        axes[3].set_title("CFSE fluorescence intensity")
        axes[3].tick_params(axis="x", rotation=20)
        style_axis(axes[3], "E")

    fig.tight_layout()
    save_dual_format(fig, fig_dir / "Figure_3_Quantitative_Panels")


def render_figure4(in_dir: Path, fig_dir: Path) -> None:
    """Render Figure 4 IMC validation, checkpoint correlations, and CD8+ co-culture panels."""
    roi_csv = in_dir / "fig4_imc_roi_spatial_metrics.csv"
    corr_csv = in_dir / "fig4_visium_m2d_checkpoint_correlations.csv"
    coc_csv = in_dir / "fig4i_cd8_coculture_tubes.csv"
    if not (roi_csv.exists() or corr_csv.exists() or coc_csv.exists()):
        return

    fig, axes = plt.subplots(1, 4, figsize=(13.5, 3.3))

    if roi_csv.exists():
        roi = pd.read_csv(roi_csv)
        long_p = pd.concat(
            [
                roi[["ROI", "m2d_peri_pct"]].rename(columns={"m2d_peri_pct": "pct"}).assign(zone="Peri"),
                roi[["ROI", "m2d_distal_pct"]].rename(columns={"m2d_distal_pct": "pct"}).assign(zone="Distal"),
            ],
            ignore_index=True,
        )
        plot_paired_slope(axes[0], long_p, "ROI", "zone", "pct", ("Peri", "Distal"), ("<=50 um", ">50 um"), "CD163+ macrophages (%)")
        axes[0].set_title("IMC peritumoral M2d")
        style_axis(axes[0], "B")

        sub_c = roi.dropna(subset=["m2d_density_per_mm2", "cd8_median_dist_um"])
        axes[1].scatter(
            sub_c["m2d_density_per_mm2"],
            sub_c["cd8_median_dist_um"],
            s=24,
            facecolor=CATEGORICAL_SLOTS[0],
            edgecolor=SURFACE_LIGHT,
            linewidth=0.7,
        )
        axes[1].set_xlabel("CD163+ density (cells / mm2)")
        axes[1].set_ylabel("Median CD8+ to tumour (um)")
        axes[1].set_title("IMC CD8+ exclusion")
        style_axis(axes[1], "C", grid_axis="both")

    if corr_csv.exists():
        corr = pd.read_csv(corr_csv).sort_values("spearman_rho", ascending=True)
        y_pos = np.arange(len(corr))
        axes[2].barh(y_pos, corr["spearman_rho"], color=CATEGORICAL_SLOTS[2], height=0.58)
        axes[2].set_yticks(y_pos)
        axes[2].set_yticklabels(corr["feature"])
        axes[2].set_xlabel("Spearman rho with M2d score")
        axes[2].set_title("Visium checkpoint coupling")
        style_axis(axes[2], "E", grid_axis="x")

    if coc_csv.exists():
        coc = pd.read_csv(coc_csv).rename(columns={"group": "condition"})
        order_coc = tuple(coc["condition"].drop_duplicates())
        plot_stage_box_strip(axes[3], coc, "effector_positive_pct", "Effector+ CD8+ T cells (%)", stages=order_coc)
        axes[3].tick_params(axis="x", rotation=25)
        axes[3].set_title("Anti-TREM2 CD8+ rescue")
        style_axis(axes[3], "I")

    fig.tight_layout()
    save_dual_format(fig, fig_dir / "Figure_4_Quantitative_Panels")


def render_figure5(in_dir: Path, fig_dir: Path) -> None:
    """Render Figure 5 TRIP topological, chemotactic, and optimal-transport panels."""
    trip_csv = in_dir / "trip_per_sample.csv"
    ot_csv = in_dir / "trip_ot_transitions.csv"
    if not trip_csv.exists():
        return

    trip = pd.read_csv(trip_csv)
    fig, axes = plt.subplots(1, 5, figsize=(16.0, 3.3))

    plot_stage_box_strip(axes[0], trip, "TAC", "Tumour Angular Coverage (TAC)", stages=STAGE_ORDER_5)
    axes[0].set_title("Angular coverage")
    style_axis(axes[0], "B")

    plot_stage_box_strip(axes[1], trip, "BCInorm", "Normalized Betti-1 (BCInorm)", stages=STAGE_ORDER_5)
    axes[1].set_title("Persistent ring loop")
    style_axis(axes[1], "C")

    plot_stage_box_strip(axes[2], trip, "chi_over_D", "Chemotactic drift index (chi/D)", stages=STAGE_ORDER_5)
    axes[2].set_title("Continuum drift-diffusion")
    style_axis(axes[2], "D")

    if ot_csv.exists():
        ot = pd.read_csv(ot_csv)
        x_pos = np.arange(len(ot))
        axes[3].errorbar(x_pos - 0.08, ot["w2_m2d"], yerr=[ot["w2_m2d"] - ot["m2d_ci_low"], ot["m2d_ci_high"] - ot["w2_m2d"]], fmt="-o", color=CATEGORICAL_SLOTS[1], capsize=2.5, label="M2d")
        axes[3].errorbar(x_pos + 0.08, ot["w2_ctl"], yerr=[ot["w2_ctl"] - ot["ctl_ci_low"], ot["ctl_ci_high"] - ot["w2_ctl"]], fmt="-s", color=CATEGORICAL_SLOTS[0], capsize=2.5, label="CD8+ T")
        axes[3].set_xticks(x_pos)
        axes[3].set_xticklabels(ot["transition"], rotation=25, ha="right")
        axes[3].set_ylabel("Squared 2-Wasserstein W2")
        axes[3].set_title("Optimal transport")
        axes[3].legend(loc="upper left")
        style_axis(axes[3], "F")

    if "barrier_ratio" in trip.columns:
        sub_g = trip.dropna(subset=["TRIP_composite_z", "barrier_ratio"])
        for st in STAGE_ORDER_5:
            st_rows = sub_g[sub_g["condition"] == st]
            if len(st_rows):
                axes[4].scatter(
                    st_rows["TRIP_composite_z"],
                    st_rows["barrier_ratio"],
                    s=28,
                    facecolor=STAGE_PALETTE[st],
                    edgecolor=SURFACE_LIGHT,
                    linewidth=0.8,
                    label=st,
                )
        axes[4].set_xlabel("Composite TRIP z-score")
        axes[4].set_ylabel("Peritumoral barrier index")
        axes[4].set_title("TRIP-barrier coupling")
        axes[4].legend(loc="best")
        style_axis(axes[4], "G", grid_axis="both")

    fig.tight_layout()
    save_dual_format(fig, fig_dir / "Figure_5_Quantitative_Panels")


def render_figure6(in_dir: Path, fig_dir: Path) -> None:
    """Render Figure 6 stage heterogeneity, BIC changepoint, NEADT stratification, and descriptive OSDR panels."""
    sec_csv = in_dir / "fig6_section_heterogeneity_51samples.csv"
    cp_csv = in_dir / "fig6a_bic_changepoint.csv"
    neadt_csv = in_dir / "fig6c_neadt_8feature_stratification.csv"
    osdr_csv = in_dir / "fig6ef_osdr_descriptive_state_space.csv"
    if not sec_csv.exists():
        return

    sec = pd.read_csv(sec_csv)
    fig, axes = plt.subplots(1, 5, figsize=(16.0, 3.3))

    x_idx = np.arange(1, len(sec) + 1)
    bar_colors = [STAGE_PALETTE.get(st, CATEGORICAL_SLOTS[0]) for st in sec["condition"]]
    axes[0].bar(x_idx, sec["m2d_pct"], color=bar_colors, width=0.82)
    if cp_csv.exists():
        cp_k = int(pd.read_csv(cp_csv).iloc[0]["changepoint_index_1based"])
        axes[0].axvline(cp_k + 0.5, color=INK_PRIMARY, linestyle="--", linewidth=1.2)
    axes[0].set_xlabel("Ordered Visium sections (1..51)")
    axes[0].set_ylabel("M2d+ spots (%)")
    axes[0].set_title("Ordered M2d trajectory")
    style_axis(axes[0], "A")

    plot_stage_box_strip(axes[1], sec, "m2d_morans_i", "Spatial Moran's I (M2d)", stages=STAGE_ORDER_5)
    axes[1].set_title("Spatial autocorrelation")
    style_axis(axes[1], "B")

    if neadt_csv.exists():
        ndf = pd.read_csv(neadt_csv).sort_values("cohens_d", ascending=True)
        y_pos = np.arange(len(ndf))
        axes[2].barh(y_pos, ndf["cohens_d"], color=CATEGORICAL_SLOTS[1], height=0.58)
        axes[2].axvline(0.0, color=INK_SECONDARY, linestyle="--", linewidth=0.8)
        axes[2].set_yticks(y_pos)
        axes[2].set_yticklabels(ndf["feature"])
        axes[2].set_xlabel("Cohen's d (NEADT High vs Low)")
        axes[2].set_title("NEADT stratification")
        style_axis(axes[2], "C", grid_axis="x")

    for st in STAGE_ORDER_5:
        sub_s = sec[sec["condition"] == st]
        if len(sub_s):
            axes[3].scatter(
                sub_s["m2d_pct"],
                sub_s["mki67_pos_pct"],
                s=28,
                facecolor=STAGE_PALETTE[st],
                edgecolor=SURFACE_LIGHT,
                linewidth=0.8,
                label=st,
            )
    axes[3].set_xlabel("M2d+ spots (%)")
    axes[3].set_ylabel("MKI67+ spots (%)")
    axes[3].set_title("Proliferation vs M2d%")
    style_axis(axes[3], "D", grid_axis="both")

    if osdr_csv.exists():
        osdr = pd.read_csv(osdr_csv)
        for st in STAGE_ORDER_5:
            sub_o = osdr[osdr["condition"] == st]
            if len(sub_o):
                axes[4].scatter(
                    sub_o["OSDR_order_z"],
                    sub_o["OSDR_density_z"],
                    s=30,
                    facecolor=STAGE_PALETTE[st],
                    edgecolor=SURFACE_LIGHT,
                    linewidth=0.8,
                    label=st,
                )
        axes[4].set_xlabel("OSDR topological order (z)")
        axes[4].set_ylabel("OSDR M2d density (z)")
        axes[4].set_title("Descriptive OSDR space")
        axes[4].legend(loc="best")
        style_axis(axes[4], "E", grid_axis="both")

    fig.tight_layout()
    save_dual_format(fig, fig_dir / "Figure_6_Quantitative_Panels")


def render_figure7(in_dir: Path, fig_dir: Path) -> None:
    """Render Figure 7 clinical AUC, macrophage TREM2 DE, Bliss virtual KO, and LNCaP apoptosis panels."""
    tcga_csv = in_dir / "fig7a_tcga_prad_single_gene_auc.csv"
    gse_csv = in_dir / "fig7b_gse46602_official_probe_auc.csv"
    de_csv = in_dir / "table_s3_trem2_pos_vs_neg_macrophage_de.csv"
    ko_csv = in_dir / "table_s2b_bliss_virtual_trem2_ko.csv"
    apop_csv = in_dir / "fig7i_lncap_apoptosis_tubes.csv"
    if not any(p.exists() for p in (tcga_csv, gse_csv, de_csv, ko_csv, apop_csv)):
        return

    fig, axes = plt.subplots(1, 5, figsize=(16.0, 3.3))

    if tcga_csv.exists():
        tdf = pd.read_csv(tcga_csv).sort_values("roc_auc", ascending=True)
        y_pos = np.arange(len(tdf))
        axes[0].errorbar(
            tdf["roc_auc"],
            y_pos,
            xerr=[tdf["roc_auc"] - tdf["ci95_low"], tdf["ci95_high"] - tdf["roc_auc"]],
            fmt="o",
            color=CATEGORICAL_SLOTS[0],
            capsize=2.5,
        )
        axes[0].axvline(0.5, color=INK_SECONDARY, linestyle="--", linewidth=0.8)
        axes[0].set_yticks(y_pos)
        axes[0].set_yticklabels(tdf["gene"])
        axes[0].set_xlabel("DFS ROC AUC (95% CI)")
        axes[0].set_title("TCGA-PRAD (n=492)")
        style_axis(axes[0], "A", grid_axis="x")

    if gse_csv.exists():
        gdf = pd.read_csv(gse_csv).sort_values("roc_auc", ascending=True)
        y_pos = np.arange(len(gdf))
        axes[1].errorbar(
            gdf["roc_auc"],
            y_pos,
            xerr=[gdf["roc_auc"] - gdf["ci95_low"], gdf["ci95_high"] - gdf["roc_auc"]],
            fmt="o",
            color=CATEGORICAL_SLOTS[1],
            capsize=2.5,
        )
        axes[1].axvline(0.5, color=INK_SECONDARY, linestyle="--", linewidth=0.8)
        axes[1].set_yticks(y_pos)
        axes[1].set_yticklabels([f"{r['gene']} ({r['gpl570_probe_id']})" for _, r in gdf.iterrows()])
        axes[1].set_xlabel("BCR ROC AUC (95% CI)")
        axes[1].set_title("GSE46602 (n=36)")
        style_axis(axes[1], "B", grid_axis="x")

    if de_csv.exists():
        de = pd.read_csv(de_csv)
        neg_log_p = -np.log10(np.clip(de["fdr_bh"].to_numpy(dtype=float), 1e-50, 1.0))
        sig = (de["fdr_bh"] < 0.05) & (np.abs(de["log2FC"]) > 0.35)
        axes[2].scatter(de.loc[~sig, "log2FC"], neg_log_p[~sig], s=10, color="#c4c3bd", alpha=0.7)
        axes[2].scatter(de.loc[sig, "log2FC"], neg_log_p[sig], s=18, facecolor=CATEGORICAL_SLOTS[1], edgecolor=SURFACE_LIGHT, linewidth=0.5)
        axes[2].set_xlabel("log2FC (TREM2+ vs TREM2- CD163+)")
        axes[2].set_ylabel("-log10(FDR)")
        axes[2].set_title("Macrophage TREM2 state")
        style_axis(axes[2], "D", grid_axis="both")

    if ko_csv.exists():
        ko = pd.read_csv(ko_csv)
        long_ko = pd.concat(
            [
                ko[["sample_id", "exhaustion_WT"]].rename(columns={"exhaustion_WT": "exh"}).assign(state="WT"),
                ko[["sample_id", "exhaustion_Bliss_KO"]].rename(columns={"exhaustion_Bliss_KO": "exh"}).assign(state="Bliss_KO"),
            ],
            ignore_index=True,
        )
        plot_paired_slope(axes[3], long_ko, "sample_id", "state", "exh", ("WT", "Bliss_KO"), ("Observed WT", "Bliss TREM2-KO"), "Predicted exhaustion score")
        axes[3].set_title("Analytical virtual KO")
        style_axis(axes[3], "F")

    if apop_csv.exists():
        apop = pd.read_csv(apop_csv).rename(columns={"group": "condition"})
        grp_ord = tuple(apop["condition"].drop_duplicates())
        plot_stage_box_strip(axes[4], apop, "total_apoptotic_pct", "Total Annexin V+ LNCaP (%)", stages=grp_ord)
        axes[4].tick_params(axis="x", rotation=25)
        axes[4].set_title("LNCaP apoptosis")
        style_axis(axes[4], "I")

    fig.tight_layout()
    save_dual_format(fig, fig_dir / "Figure_7_Quantitative_Panels")


def main() -> None:
    parser = argparse.ArgumentParser(description="Render Main Figures 1 and 3-7 quantitative panels.")
    parser.add_argument("--output-root", type=Path, default=Path("output"))
    parser.add_argument("--figures-dir", type=Path, default=Path("output/figures_main"))
    args = parser.parse_args()

    apply_publication_style()
    render_figure1(args.output_root / "fig1_spatial_barrier", args.figures_dir)
    render_figure3(args.output_root / "fig3_receptor_programmes", args.output_root / "fig3_efferocytosis_flow", args.figures_dir)
    render_figure4(args.output_root / "fig4_checkpoint_exclusion", args.figures_dir)
    render_figure5(args.output_root / "fig5_trip_visium", args.figures_dir)
    render_figure6(args.output_root / "fig6_heterogeneity_osdr", args.figures_dir)
    render_figure7(args.output_root / "fig7_clinical_trem2", args.figures_dir)
    print(f"Rendered Main Figures 1 and 3-7 -> {args.figures_dir}")


if __name__ == "__main__":
    main()
