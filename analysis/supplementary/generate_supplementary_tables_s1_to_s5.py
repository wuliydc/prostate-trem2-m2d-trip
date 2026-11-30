#!/usr/bin/env python3
"""Supplementary Analysis — Compile Supplementary Tables S1–S5.

Generates a single multi-sheet workbook (`Supplementary_Tables_S1_to_S5.xlsx`):
- Table S1A: GSE278936 10x Visium cohort metadata and per-section barrier/TRIP metrics (51 sections).
- Table S1B: Dryad IMC single-cell cohort metadata and QC status (85 patients, 123 ROIs).
- Table S2B: First-order Bliss multiplicative virtual TREM2 knockout sensitivity across Visium sections.
- Table S3: Differential expression between TREM2+CD163+ and TREM2-CD163+ macrophages.
- Table S4A: Verified 30-marker Imaging Mass Cytometry (IMC) antibody panel.
- Table S4B: Multivariable Cox proportional hazards regression in TCGA-PRAD (n = 492).
- Table S5: Consolidated master summary of statistical tests across Figures 1, 3–7 and ED2–ED4.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import anndata as ad
import pandas as pd


def build_table_s1a(barrier_csv: Path, trip_csv: Path) -> pd.DataFrame:
    """Merge per-section Visium barrier and TRIP metrics for the 51 QC-passing sections."""
    if not barrier_csv.exists():
        return pd.DataFrame()
    df = pd.read_csv(barrier_csv)
    if trip_csv.exists():
        tdf = pd.read_csv(trip_csv)[["sample_id", "TAC", "BCInorm", "chi_over_D", "TRIP_composite_z"]]
        df = df.merge(tdf, on="sample_id", how="left")
    return df


def build_table_s1b(imc_h5ad: Path) -> pd.DataFrame:
    """Summarize all 123 IMC ROIs across 85 patients with spatial-QC flags."""
    if not imc_h5ad.exists():
        return pd.DataFrame()
    adata = ad.read_h5ad(imc_h5ad)
    obs = adata.obs.copy()
    rows = []
    for roi_id, idx in obs.groupby("ROI", observed=True).groups.items():
        sub = obs.loc[idx]
        ct = sub["cell_type"].astype(str)
        rows.append(
            {
                "ROI": str(roi_id),
                "Patient": str(sub["Patient"].iloc[0]),
                "condition": str(sub["condition"].iloc[0]) if "condition" in sub.columns else "Unassigned",
                "n_cells": int(len(sub)),
                "passes_spatial_qc": bool(sub["passes_spatial_qc"].iloc[0]) if "passes_spatial_qc" in sub.columns else True,
                "cd163_mp_pct": float(100.0 * (ct == "CD163 MP").mean()),
                "cd8_t_pct": float(100.0 * ct.isin(["CD8 T", "CD8+ T"]).mean()),
            }
        )
    return pd.DataFrame(rows)


def collect_master_table_s5(output_root: Path) -> pd.DataFrame:
    """Aggregate all exported statistical test summary CSVs into Table S5."""
    stat_files = [
        ("Figure 1", output_root / "fig1_spatial_barrier" / "fig1_statistical_summary.csv"),
        ("Figure 3B", output_root / "fig3_receptor_programmes" / "fig3b_gse181294_receptor_tf_stats.csv"),
        ("Figure 3D-E", output_root / "fig3_efferocytosis_flow" / "fig3de_efferocytosis_stats.csv"),
        ("Figure 4A-C", output_root / "fig4_checkpoint_exclusion" / "fig4_imc_summary_stats.csv"),
        ("Figure 4I", output_root / "fig4_checkpoint_exclusion" / "fig4i_cd8_coculture_stats.csv"),
        ("Figure 5B-E", output_root / "fig5_trip_visium" / "fig5_trip_stage_stats.csv"),
        ("Figure 6A", output_root / "fig6_heterogeneity_osdr" / "fig6a_bic_changepoint.csv"),
        ("Figure 6C", output_root / "fig6_heterogeneity_osdr" / "fig6c_neadt_8feature_stratification.csv"),
        ("Figure 6D-F", output_root / "fig6_heterogeneity_osdr" / "fig6df_proliferation_and_osdr_summary.csv"),
        ("Figure 7A", output_root / "fig7_clinical_trem2" / "fig7a_tcga_prad_single_gene_auc.csv"),
        ("Figure 7B", output_root / "fig7_clinical_trem2" / "fig7b_gse46602_official_probe_auc.csv"),
        ("Figure 7I", output_root / "fig7_clinical_trem2" / "fig7i_lncap_apoptosis_stats.csv"),
    ]
    collected = []
    for source_label, csv_path in stat_files:
        if csv_path.exists():
            sub = pd.read_csv(csv_path)
            sub.insert(0, "source_figure", source_label)
            collected.append(sub)
    return pd.concat(collected, ignore_index=True) if collected else pd.DataFrame()


def compile_supplementary_tables(data_processed: Path, output_root: Path, tables_dir: Path) -> None:
    """Assemble Tables S1A–S5 into CSV sheets and a single Excel workbook."""
    tables_dir.mkdir(parents=True, exist_ok=True)

    sheets: dict[str, pd.DataFrame] = {
        "Table_S1A_Visium_51": build_table_s1a(
            output_root / "fig1_spatial_barrier" / "visium_barrier_per_sample.csv",
            output_root / "fig5_trip_visium" / "trip_per_sample.csv",
        ),
        "Table_S1B_IMC_123_ROIs": build_table_s1b(data_processed / "imc_qc.h5ad"),
        "Table_S2B_Bliss_TREM2_KO": (
            pd.read_csv(output_root / "fig7_clinical_trem2" / "table_s2b_bliss_virtual_trem2_ko.csv")
            if (output_root / "fig7_clinical_trem2" / "table_s2b_bliss_virtual_trem2_ko.csv").exists()
            else pd.DataFrame()
        ),
        "Table_S3_TREM2_DE": (
            pd.read_csv(output_root / "fig7_clinical_trem2" / "table_s3_trem2_pos_vs_neg_macrophage_de.csv")
            if (output_root / "fig7_clinical_trem2" / "table_s3_trem2_pos_vs_neg_macrophage_de.csv").exists()
            else pd.DataFrame()
        ),
        "Table_S4A_IMC_30Markers": (
            pd.read_csv(data_processed / "table_s4a_imc_30marker_panel.csv")
            if (data_processed / "table_s4a_imc_30marker_panel.csv").exists()
            else pd.DataFrame()
        ),
        "Table_S4B_TCGA_Cox": (
            pd.read_csv(output_root / "fig7_clinical_trem2" / "table_s4b_tcga_multivariable_cox.csv")
            if (output_root / "fig7_clinical_trem2" / "table_s4b_tcga_multivariable_cox.csv").exists()
            else pd.DataFrame()
        ),
        "Table_S5_Master_Stats": collect_master_table_s5(output_root),
    }

    xlsx_path = tables_dir / "Supplementary_Tables_S1_to_S5.xlsx"
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        for sheet_name, df in sheets.items():
            df.to_csv(tables_dir / f"{sheet_name}.csv", index=False)
            df.to_excel(writer, sheet_name=sheet_name[:31], index=False)
    print(f"Compiled Supplementary Tables S1-S5 -> {xlsx_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compile Supplementary Tables S1-S5.")
    parser.add_argument("--data-processed", type=Path, default=Path("data/processed"))
    parser.add_argument("--output-root", type=Path, default=Path("output"))
    parser.add_argument("--tables-dir", type=Path, default=Path("output/supplementary_tables"))
    args = parser.parse_args()
    compile_supplementary_tables(args.data_processed, args.output_root, args.tables_dir)


if __name__ == "__main__":
    main()
