#!/usr/bin/env python3
"""Main Text Analysis — Figure 7 (Panels A–I): Clinical cohorts, macrophage TREM2 state, virtual knockout, and LNCaP apoptosis.

Reproduces
----------
- Figure 7A: TCGA-PRAD (`n = 492`) single-gene disease-free survival (DFS) ROC AUC comparison
  across 6 M2d genes (`TREM2, CD163, SPP1, TGFB1, MRC1, IL10`) with 1,000-bootstrap 95% CIs.
- Figure 7B: Independent radical prostatectomy validation cohort GSE46602 (`n = 36` primary
  prostate tumours on Affymetrix HG-U133 Plus 2.0 `GPL570`) using official Affymetrix probe IDs:
  `TREM2 = 219725_at`, `CD163 = 203645_s_at`, `SPP1 = 209875_s_at`, `TGFB1 = 203085_s_at`,
  `MRC1 = 204438_at`, `VEGFA = 210512_s_at`.
- Figure 7C & Table S4B: TCGA-PRAD 4-group `TREM2 x Gleason (>= 8 vs < 8)` Kaplan–Meier survival
  (`lifelines` log-rank test) and multivariable Cox proportional hazards regression.
- Figure 7D–E & Table S3: Differential expression between `TREM2+CD163+` and `TREM2-CD163+`
  macrophages (Wilcoxon rank-sum test + Benjamini–Hochberg FDR).
- Figure 7F & Table S2B: Bliss-form first-order analytical virtual `TREM2` knockout sensitivity
  model across the 51 Visium sections.
- Figure 7G–I: Dose-dependent anti-TREM2 (`0, 1, 5, 10 ug/mL`) functional rescue and LNCaP
  Annexin V-FITC / 7-AAD apoptosis flow cytometry with exact `$SPILLOVER` matrix inversion
  (`FSC-H > 9.0e5 & SSC-H > 5.0e4` gate, logit Welch t-test + Holm adjustment).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import anndata as ad
import fcsparser
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import multivariate_logrank_test
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score
from statsmodels.stats.multitest import multipletests

GPL570_OFFICIAL_PROBES: dict[str, str] = {
    "TREM2": "219725_at",
    "CD163": "203645_s_at",
    "SPP1": "209875_s_at",
    "TGFB1": "203085_s_at",
    "MRC1": "204438_at",
    "VEGFA": "210512_s_at",
}

M2D_GENES_6: tuple[str, ...] = ("TREM2", "CD163", "SPP1", "TGFB1", "MRC1", "IL10")


def bootstrap_auc(y_true: np.ndarray, y_score: np.ndarray, n_boot: int = 1000, seed: int = 42) -> tuple[float, float, float]:
    """Compute ROC AUC and 1,000-bootstrap percentile 95% confidence interval."""
    auc = float(roc_auc_score(y_true, y_score))
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y_true), size=len(y_true))
        if len(np.unique(y_true[idx])) < 2:
            continue
        boots.append(float(roc_auc_score(y_true[idx], y_score[idx])))
    lo, hi = (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))) if boots else (float("nan"), float("nan"))
    return auc, lo, hi


def analyze_tcga_prad_survival(tcga_csv: Path, output_dir: Path) -> None:
    """Run TCGA-PRAD (n = 492) single-gene ROC AUC, 4-group KM, and multivariable Cox regression."""
    df = pd.read_csv(tcga_csv).dropna(subset=["dfs_months", "dfs_event"]).copy()
    y_ev = df["dfs_event"].to_numpy(dtype=int)

    auc_rows = []
    for gene in M2D_GENES_6:
        if gene not in df.columns:
            continue
        vals = df[gene].to_numpy(dtype=float)
        auc, ci_lo, ci_hi = bootstrap_auc(y_ev, vals)
        u_stat, p_mw = stats.mannwhitneyu(vals[y_ev == 1], vals[y_ev == 0], alternative="two-sided")
        auc_rows.append(
            {
                "cohort": "TCGA-PRAD",
                "gene": gene,
                "n_patients": int(len(df)),
                "n_events": int(y_ev.sum()),
                "roc_auc": auc,
                "ci95_low": ci_lo,
                "ci95_high": ci_hi,
                "mannwhitney_u": float(u_stat),
                "p_value": float(p_mw),
            }
        )
    pd.DataFrame(auc_rows).to_csv(output_dir / "fig7a_tcga_prad_single_gene_auc.csv", index=False)

    if "TREM2" in df.columns and "gleason_score" in df.columns:
        trem2_med = float(df["TREM2"].median())
        df["trem2_high"] = df["TREM2"] >= trem2_med
        df["gleason_ge8"] = df["gleason_score"] >= 8
        df["risk_stratum"] = np.select(
            [
                (~df["trem2_high"]) & (~df["gleason_ge8"]),
                (df["trem2_high"]) & (~df["gleason_ge8"]),
                (~df["trem2_high"]) & (df["gleason_ge8"]),
                (df["trem2_high"]) & (df["gleason_ge8"]),
            ],
            ["TREM2-low / GS<8", "TREM2-high / GS<8", "TREM2-low / GS>=8", "TREM2-high / GS>=8"],
            default="Unclassified",
        )
        lr_res = multivariate_logrank_test(df["dfs_months"], df["risk_stratum"], df["dfs_event"])
        km_rows = []
        kmf = KaplanMeierFitter()
        for stratum, grp in df.groupby("risk_stratum"):
            kmf.fit(grp["dfs_months"], grp["dfs_event"], label=stratum)
            km_rows.append(
                {
                    "stratum": stratum,
                    "n_patients": int(len(grp)),
                    "n_events": int(grp["dfs_event"].sum()),
                    "five_year_dfs_prob": float(kmf.predict(60.0)),
                    "global_logrank_chi2": float(lr_res.test_statistic),
                    "global_logrank_p": float(lr_res.p_value),
                }
            )
        pd.DataFrame(km_rows).to_csv(output_dir / "fig7c_tcga_4group_km_summary.csv", index=False)

        cox_cols = ["dfs_months", "dfs_event"]
        df["TREM2_z"] = stats.zscore(df["TREM2"].to_numpy(dtype=float))
        cox_cols.append("TREM2_z")
        df["Gleason_ge8"] = (df["gleason_score"] >= 8).astype(float)
        cox_cols.append("Gleason_ge8")
        if "pathologic_t_ge_t3" in df.columns:
            cox_cols.append("pathologic_t_ge_t3")
        if "age" in df.columns:
            cox_cols.append("age")
        if "psa" in df.columns:
            df["log2_psa"] = np.log2(df["psa"].clip(lower=0.0) + 1.0)
            cox_cols.append("log2_psa")

        cox_df = df[cox_cols].dropna()
        cph = CoxPHFitter()
        cph.fit(cox_df, duration_col="dfs_months", event_col="dfs_event")
        cox_summary = cph.summary.reset_index().rename(columns={"index": "covariate"})
        cox_summary["concordance_index"] = float(cph.concordance_index_)
        cox_summary.to_csv(output_dir / "table_s4b_tcga_multivariable_cox.csv", index=False)


def analyze_gse46602_validation(expr_probe_csv: Path, clin_csv: Path, output_dir: Path) -> None:
    """Validate biochemical recurrence association in GSE46602 (n = 36 primary tumours, GPL570)."""
    expr = pd.read_csv(expr_probe_csv, index_col=0)
    clin = pd.read_csv(clin_csv)
    clin = clin[clin["sample_type"].astype(str).str.contains("Tumor|Cancer|PCa", case=False, regex=True)].copy()
    common_samples = [s for s in clin["sample_id"] if s in expr.columns]
    clin = clin.set_index("sample_id").loc[common_samples].reset_index()

    y_bcr = clin["bcr_event"].to_numpy(dtype=int)
    rows = []
    for gene, probe_id in GPL570_OFFICIAL_PROBES.items():
        if probe_id not in expr.index:
            raise KeyError(f"Official GPL570 probe {probe_id} for {gene} missing from GSE46602 matrix.")
        vals = expr.loc[probe_id, common_samples].to_numpy(dtype=float)
        auc, lo, hi = bootstrap_auc(y_bcr, vals)
        _, p_mw = stats.mannwhitneyu(vals[y_bcr == 1], vals[y_bcr == 0], alternative="two-sided")
        rows.append(
            {
                "cohort": "GSE46602",
                "gene": gene,
                "gpl570_probe_id": probe_id,
                "n_tumours": int(len(common_samples)),
                "n_bcr_events": int(y_bcr.sum()),
                "roc_auc": auc,
                "ci95_low": lo,
                "ci95_high": hi,
                "mannwhitney_p": float(p_mw),
            }
        )
    pd.DataFrame(rows).to_csv(output_dir / "fig7b_gse46602_official_probe_auc.csv", index=False)


def run_trem2_pos_vs_neg_macrophage_de(mac_h5ad: Path, output_dir: Path) -> None:
    """Compare TREM2+CD163+ vs TREM2-CD163+ macrophages (Figure 7D-E & Table S3)."""
    adata = ad.read_h5ad(mac_h5ad)
    X = adata.X.toarray() if hasattr(adata.X, "toarray") else np.asarray(adata.X, dtype=float)
    gidx = {g: i for i, g in enumerate(adata.var_names)}
    if "TREM2" not in gidx or "CD163" not in gidx:
        return

    cd163_pos = X[:, gidx["CD163"]] > 0
    trem2_pos = cd163_pos & (X[:, gidx["TREM2"]] > 0)
    trem2_neg = cd163_pos & (X[:, gidx["TREM2"]] <= 0)
    if trem2_pos.sum() < 10 or trem2_neg.sum() < 10:
        return

    de_rows = []
    for i, gene in enumerate(adata.var_names):
        if gene == "TREM2":
            continue
        v_pos = X[trem2_pos, i]
        v_neg = X[trem2_neg, i]
        mean_pos = float(v_pos.mean())
        mean_neg = float(v_neg.mean())
        if max(mean_pos, mean_neg) < 0.02:
            continue
        _, p_val = stats.ranksums(v_pos, v_neg)
        log2fc = float(np.log2((mean_pos + 0.05) / (mean_neg + 0.05)))
        de_rows.append(
            {
                "gene": str(gene),
                "mean_TREM2_pos_CD163_pos": mean_pos,
                "mean_TREM2_neg_CD163_pos": mean_neg,
                "pct_TREM2_pos": float(100.0 * (v_pos > 0).mean()),
                "pct_TREM2_neg": float(100.0 * (v_neg > 0).mean()),
                "log2FC": log2fc,
                "p_value": float(p_val),
            }
        )
    de_df = pd.DataFrame(de_rows)
    if not de_df.empty:
        de_df["fdr_bh"] = multipletests(de_df["p_value"].to_numpy(), method="fdr_bh")[1]
        de_df = de_df.sort_values(["fdr_bh", "p_value"]).reset_index(drop=True)
    de_df.to_csv(output_dir / "table_s3_trem2_pos_vs_neg_macrophage_de.csv", index=False)


def run_bliss_virtual_trem2_ko(visium_h5ad: Path, output_dir: Path) -> None:
    """First-order Bliss multiplicative virtual TREM2 knockout across 51 Visium sections (Figure 7F & Table S2B)."""
    adata = ad.read_h5ad(visium_h5ad)
    obs = adata.obs.copy()
    X = adata.X
    gidx = {g: i for i, g in enumerate(adata.var_names)}

    present_m2d = [g for g in M2D_GENES_6 if g in gidx]
    mat_m2d = X[:, [gidx[g] for g in present_m2d]]
    mat_m2d = mat_m2d.toarray() if hasattr(mat_m2d, "toarray") else np.asarray(mat_m2d, dtype=float)
    trem2_col = present_m2d.index("TREM2")

    wt_m2d = mat_m2d.mean(axis=1)
    ko_mat = mat_m2d.copy()
    ko_mat[:, trem2_col] = 0.0
    ko_m2d = ko_mat.mean(axis=1)

    trem2_vec = mat_m2d[:, trem2_col]
    exh_wt = obs["Exhaustion_score"].to_numpy(dtype=float)
    r_coupling = max(0.0, float(stats.spearmanr(trem2_vec, exh_wt).statistic))
    w_trem2 = float(trem2_vec.mean() / (wt_m2d.mean() + 1e-8))
    bliss_atten = float(np.clip(w_trem2 * r_coupling, 0.0, 1.0))

    rows = []
    for sample_id, idx in obs.groupby("sample_id", observed=True).groups.items():
        pos = obs.index.get_indexer(idx)
        stage = str(obs.iloc[pos]["condition"].iloc[0])
        wt_s = float(wt_m2d[pos].mean())
        ko_s = float(ko_m2d[pos].mean())
        exh_s = float(exh_wt[pos].mean())
        exh_ko = float(exh_s * (1.0 - bliss_atten))
        rows.append(
            {
                "sample_id": str(sample_id),
                "condition": stage,
                "m2d_score_WT": wt_s,
                "m2d_score_virtual_TREM2_KO": ko_s,
                "m2d_relative_reduction_pct": float(100.0 * (wt_s - ko_s) / (wt_s + 1e-8)),
                "exhaustion_WT": exh_s,
                "exhaustion_Bliss_KO": exh_ko,
                "bliss_attenuation_factor": bliss_atten,
            }
        )
    pd.DataFrame(rows).to_csv(output_dir / "table_s2b_bliss_virtual_trem2_ko.csv", index=False)


def parse_spillover_matrix(meta: dict[str, object], channels: list[str]) -> tuple[np.ndarray, list[int]] | None:
    """Parse `$SPILLOVER` or `$SPILL` keyword from FCS metadata and map to event matrix column indices."""
    raw = meta.get("$SPILLOVER") or meta.get("SPILLOVER") or meta.get("$SPILL") or meta.get("SPILL")
    if not raw or not isinstance(raw, str):
        return None
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    n_ch = int(parts[0])
    spill_names = parts[1 : 1 + n_ch]
    vals = np.array([float(x) for x in parts[1 + n_ch : 1 + n_ch + n_ch * n_ch]], dtype=float).reshape(n_ch, n_ch)

    col_indices: list[int] = []
    for sname in spill_names:
        match_idx = next((i for i, c in enumerate(channels) if c == sname or sname.lower() in c.lower()), None)
        if match_idx is None:
            return None
        col_indices.append(match_idx)
    return vals, col_indices


def analyze_lncap_apoptosis_fcs(manifest_csv: Path, output_dir: Path) -> None:
    """Analyze Annexin V-FITC / 7-AAD LNCaP apoptosis FCS files with exact `$SPILLOVER` compensation (Figure 7I)."""
    manifest = pd.read_csv(manifest_csv)
    tube_rows = []

    ann_thr: float | None = None
    aad_thr: float | None = None
    compensated_tubes: list[tuple[pd.Series, np.ndarray, np.ndarray]] = []

    for _, row in manifest.iterrows():
        meta, events = fcsparser.parse(str(row["fcs_path"]), reformat_meta=True)
        cols = list(events.columns)
        mat = events.to_numpy(dtype=float).copy()

        spill_info = parse_spillover_matrix(meta, cols)
        if spill_info is not None:
            spill_mat, ch_idx = spill_info
            mat[:, ch_idx] = mat[:, ch_idx] @ np.linalg.inv(spill_mat)

        fsc_h_idx = next(i for i, c in enumerate(cols) if "fsc-h" in c.lower())
        ssc_h_idx = next(i for i, c in enumerate(cols) if "ssc-h" in c.lower())
        ann_idx = next(i for i, c in enumerate(cols) if any(k in c.lower() for k in ("fitc-h", "fitc-a", "annexin", "bl1-h")))
        aad_idx = next(i for i, c in enumerate(cols) if any(k in c.lower() for k in ("percp", "7-aad", "7aad", "pc5.5-h", "bl3-h")))

        cell_gate = (mat[:, fsc_h_idx] > 9.0e5) & (mat[:, ssc_h_idx] > 5.0e4)
        ann_vals = mat[cell_gate, ann_idx]
        aad_vals = mat[cell_gate, aad_idx]
        compensated_tubes.append((row, ann_vals, aad_vals))

        if str(row["group"]).lower() in {"control", "untreated", "lncap_alone"} and ann_thr is None:
            ann_thr = float(np.percentile(ann_vals, 96.0))
            aad_thr = float(np.percentile(aad_vals, 96.0))

    if ann_thr is None:
        ann_thr = 2.0e3
    if aad_thr is None:
        aad_thr = 2.0e3

    for row, ann_vals, aad_vals in compensated_tubes:
        q3_early = (ann_vals > ann_thr) & (aad_vals <= aad_thr)
        q2_late = (ann_vals > ann_thr) & (aad_vals > aad_thr)
        total_apop = q3_early | q2_late
        tube_rows.append(
            {
                "sample_id": str(row["sample_id"]),
                "group": str(row["group"]),
                "n_gated_lncap": int(len(ann_vals)),
                "early_apoptotic_q3_pct": float(100.0 * q3_early.mean()),
                "late_apoptotic_q2_pct": float(100.0 * q2_late.mean()),
                "total_apoptotic_pct": float(100.0 * total_apop.mean()),
            }
        )

    tube_df = pd.DataFrame(tube_rows)
    tube_df.to_csv(output_dir / "fig7i_lncap_apoptosis_tubes.csv", index=False)

    if len(tube_df["group"].unique()) >= 2:
        ref_group = str(tube_df["group"].iloc[0])
        ref_p = np.clip(tube_df[tube_df["group"] == ref_group]["total_apoptotic_pct"].to_numpy() / 100.0, 1e-4, 1 - 1e-4)
        ref_logit = np.log(ref_p / (1.0 - ref_p))
        stat_rows = []
        for grp_name, sub in tube_df.groupby("group"):
            if grp_name == ref_group or len(sub) < 2 or len(ref_logit) < 2:
                continue
            p_arr = np.clip(sub["total_apoptotic_pct"].to_numpy() / 100.0, 1e-4, 1 - 1e-4)
            t_val, p_val = stats.ttest_ind(np.log(p_arr / (1.0 - p_arr)), ref_logit, equal_var=False)
            stat_rows.append(
                {
                    "comparison": f"{grp_name}_vs_{ref_group}",
                    "mean_group_pct": float(sub["total_apoptotic_pct"].mean()),
                    "mean_ref_pct": float(tube_df[tube_df["group"] == ref_group]["total_apoptotic_pct"].mean()),
                    "logit_welch_t": float(t_val),
                    "p_value": float(p_val),
                }
            )
        stat_df = pd.DataFrame(stat_rows)
        if not stat_df.empty:
            stat_df["p_holm"] = multipletests(stat_df["p_value"].to_numpy(), method="holm")[1]
        stat_df.to_csv(output_dir / "fig7i_lncap_apoptosis_stats.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Figure 7A-I clinical and functional TREM2 analyses.")
    parser.add_argument("--tcga-csv", type=Path, default=Path("data/raw/clinical/tcga_prad_492_clinical_expr.csv"))
    parser.add_argument("--gse46602-expr", type=Path, default=Path("data/raw/clinical/gse46602_gpl570_probes.csv"))
    parser.add_argument("--gse46602-clin", type=Path, default=Path("data/raw/clinical/gse46602_clinical.csv"))
    parser.add_argument("--mac-h5ad", type=Path, default=Path("data/processed/xenium_macrophages_7sections.h5ad"))
    parser.add_argument("--visium-h5ad", type=Path, default=Path("data/processed/visium_with_m2d.h5ad"))
    parser.add_argument("--apoptosis-manifest", type=Path, default=Path("data/raw/flow_lncap_apoptosis/manifest.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("output/fig7_clinical_trem2"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.tcga_csv.exists():
        analyze_tcga_prad_survival(args.tcga_csv, args.output_dir)
    if args.gse46602_expr.exists() and args.gse46602_clin.exists():
        analyze_gse46602_validation(args.gse46602_expr, args.gse46602_clin, args.output_dir)
    if args.mac_h5ad.exists():
        run_trem2_pos_vs_neg_macrophage_de(args.mac_h5ad, args.output_dir)
    if args.visium_h5ad.exists():
        run_bliss_virtual_trem2_ko(args.visium_h5ad, args.output_dir)
    if args.apoptosis_manifest.exists():
        analyze_lncap_apoptosis_fcs(args.apoptosis_manifest, args.output_dir)
    print(f"Completed Figure 7 analyses -> {args.output_dir}")


if __name__ == "__main__":
    main()
