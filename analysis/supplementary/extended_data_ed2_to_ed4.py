#!/usr/bin/env python3
"""Supplementary Analysis — Extended Data Figures ED2–ED4.

Reproduces
----------
- Extended Data Figure 2 (ED2): GSE278936 Visium M2d/CD8 ratio across disease stages (51 sections).
- Extended Data Figure 3 (ED3): Spatial disorder and transition diagnostics across 51 Visium
  sections — Clark–Evans aggregation index `R`, spatial `AR(1)` autocorrelation, coefficient of
  variation (`CV`), 1,000-permutation null distribution for `Delta_BIC`, and 4-stage descriptive
  `OSDR` state-space coordinates.
- Extended Data Figure 4 (ED4): TCGA-PRAD (n = 492) TREM2 clinicopathological stratification
  (Gleason score, checkpoint co-expression), literature benchmark table from Molgora et al.,
  Cell 2020 (doi:10.1016/j.cell.2020.07.013) for ED4E, and 26-cancer TCGA PanCancer Atlas
  Spearman correlation waterfall between `TREM2` and T-cell exhaustion for ED4F.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial import cKDTree
from statsmodels.stats.multitest import multipletests

STAGE_ORDER_5: tuple[str, ...] = ("BPH", "TRNA", "NEADT", "CRPC", "MET")
STAGE_ORDER_4: tuple[str, ...] = ("BPH", "TRNA", "NEADT", "CRPC")


def compute_clark_evans_r(xy: np.ndarray) -> float:
    """Compute Clark–Evans nearest-neighbour aggregation index `R = r_obs / r_exp`."""
    n = len(xy)
    if n < 5:
        return float("nan")
    span_x = float(xy[:, 0].max() - xy[:, 0].min())
    span_y = float(xy[:, 1].max() - xy[:, 1].min())
    area = max(1e-6, span_x * span_y)
    density = n / area
    r_exp = 0.5 / np.sqrt(density)
    dists, _ = cKDTree(xy).query(xy, k=2)
    r_obs = float(np.mean(dists[:, 1]))
    return float(r_obs / (r_exp + 1e-12))


def compute_spatial_ar1(xy: np.ndarray, values: np.ndarray) -> float:
    """Compute nearest-neighbour lag-1 Pearson correlation (`AR(1)`) on spatial coordinates."""
    if len(values) < 10 or np.std(values) < 1e-10:
        return float("nan")
    _, nn = cKDTree(xy).query(xy, k=2)
    lag1 = values[nn[:, 1]]
    if np.std(lag1) < 1e-10:
        return float("nan")
    return float(stats.pearsonr(values, lag1).statistic)


def run_ed2_visium_m2d_cd8_ratio(visium_h5ad: Path, output_dir: Path) -> None:
    """Compute per-section M2d/CD8 spot ratio across 51 Visium sections (ED2)."""
    adata = ad.read_h5ad(visium_h5ad)
    obs = adata.obs.copy()
    rows = []
    for sample_id, idx in obs.groupby("sample_id", observed=True).groups.items():
        sub = obs.loc[idx]
        m2d_mean = float(sub["M2d_score"].mean())
        cd8_mean = float(sub["CD8 T_score"].mean())
        rows.append(
            {
                "sample_id": str(sample_id),
                "condition": str(sub["condition"].iloc[0]),
                "m2d_mean": m2d_mean,
                "cd8_mean": cd8_mean,
                "log2_m2d_over_cd8": float(np.log2((m2d_mean + 0.05) / (cd8_mean + 0.05))),
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(output_dir / "ed2_visium_m2d_cd8_ratio.csv", index=False)


def run_ed3_spatial_disorder_diagnostics(visium_h5ad: Path, output_dir: Path, n_perm: int = 1000, seed: int = 42) -> None:
    """Compute Clark–Evans R, spatial AR(1), CV, and BIC permutation null across 51 Visium sections (ED3)."""
    adata = ad.read_h5ad(visium_h5ad)
    obs = adata.obs.copy()
    coords = np.asarray(adata.obsm["spatial"], dtype=float)

    rows = []
    for sample_id, idx in obs.groupby("sample_id", observed=True).groups.items():
        pos = obs.index.get_indexer(idx)
        sub = obs.iloc[pos]
        stage = str(sub["condition"].iloc[0])
        xy = coords[pos]
        m2d_s = sub["M2d_score"].to_numpy(dtype=float)
        is_m2d = sub["is_M2d"].to_numpy(dtype=bool)

        ce_r = compute_clark_evans_r(xy[is_m2d]) if int(is_m2d.sum()) >= 5 else float("nan")
        ar1 = compute_spatial_ar1(xy, m2d_s)
        cv = float(np.std(m2d_s, ddof=1) / (np.mean(m2d_s) + 1e-8))
        rows.append(
            {
                "sample_id": str(sample_id),
                "condition": stage,
                "stage_rank": STAGE_ORDER_5.index(stage) if stage in STAGE_ORDER_5 else 99,
                "n_m2d": int(is_m2d.sum()),
                "m2d_pct": float(100.0 * is_m2d.mean()),
                "clark_evans_R": ce_r,
                "spatial_ar1": ar1,
                "m2d_cv": cv,
            }
        )

    ed3_df = pd.DataFrame(rows).sort_values(["stage_rank", "m2d_pct", "sample_id"]).reset_index(drop=True)
    ed3_df.to_csv(output_dir / "ed3_spatial_disorder_metrics.csv", index=False)

    ed3_4stage = ed3_df[ed3_df["condition"].isin(STAGE_ORDER_4)].copy()
    ed3_4stage.to_csv(output_dir / "ed3_4stage_descriptive_osdr.csv", index=False)

    y = ed3_df["m2d_pct"].to_numpy(dtype=float)
    n = len(y)
    eps = 1e-12
    min_seg = 5
    bic_null = float(n * np.log((np.sum((y - y.mean()) ** 2) + eps) / n) + 2.0 * np.log(n))
    rng = np.random.default_rng(seed)
    null_draws = []
    for p_i in range(n_perm):
        yp = rng.permutation(y)
        best_p = min(
            float(n * np.log((np.sum((yp[:k] - yp[:k].mean()) ** 2) + np.sum((yp[k:] - yp[k:].mean()) ** 2) + eps) / n) + 4.0 * np.log(n))
            for k in range(min_seg, n - min_seg + 1)
        )
        null_draws.append({"perm_id": p_i + 1, "perm_delta_bic": float(bic_null - best_p)})
    pd.DataFrame(null_draws).to_csv(output_dir / "ed3_delta_bic_permutation_null.csv", index=False)


def run_ed4_clinical_and_pancancer(tcga_prad_csv: Path, pancancer_csv: Path, output_dir: Path) -> None:
    """Compute TCGA-PRAD clinicopathological stratifications, Molgora 2020 reference ratios, and 26-cancer waterfall (ED4)."""
    if tcga_prad_csv.exists():
        prad = pd.read_csv(tcga_prad_csv)
        if "gleason_score" in prad.columns and "TREM2" in prad.columns:
            gs_groups = [g["TREM2"].dropna().to_numpy() for _, g in prad.groupby("gleason_score") if len(g) >= 5]
            kw_h, kw_p = stats.kruskal(*gs_groups) if len(gs_groups) >= 2 else (float("nan"), float("nan"))
            gs_summary = (
                prad.groupby("gleason_score", observed=True)["TREM2"]
                .agg(n="count", median="median", iqr=lambda s: float(np.percentile(s, 75) - np.percentile(s, 25)))
                .reset_index()
            )
            gs_summary["kruskal_h"] = float(kw_h)
            gs_summary["kruskal_p"] = float(kw_p)
            gs_summary.to_csv(output_dir / "ed4a_tcga_prad_trem2_by_gleason.csv", index=False)

        corr_genes = [g for g in ("CD163", "SPP1", "TGFB1", "HAVCR2", "PDCD1", "LAG3", "TIGIT", "APOE") if g in prad.columns]
        c_rows = []
        for g in corr_genes:
            sub = prad[["TREM2", g]].dropna()
            rho, p_v = stats.spearmanr(sub["TREM2"], sub[g])
            c_rows.append({"gene": g, "n": int(len(sub)), "spearman_rho": float(rho), "p_value": float(p_v)})
        c_df = pd.DataFrame(c_rows)
        if not c_df.empty:
            c_df["fdr_bh"] = multipletests(c_df["p_value"].to_numpy(), method="fdr_bh")[1]
        c_df.to_csv(output_dir / "ed4c_tcga_prad_trem2_coexpression.csv", index=False)

    molgora_ref = pd.DataFrame(
        [
            {"arm": "WT + Control IgG", "normalized_tumor_volume_ratio": 1.00, "source_doi": "10.1016/j.cell.2020.07.013"},
            {"arm": "Trem2-/- + Control IgG", "normalized_tumor_volume_ratio": 0.62, "source_doi": "10.1016/j.cell.2020.07.013"},
            {"arm": "WT + anti-PD-1", "normalized_tumor_volume_ratio": 0.54, "source_doi": "10.1016/j.cell.2020.07.013"},
            {"arm": "Trem2-/- + anti-PD-1", "normalized_tumor_volume_ratio": 0.14, "source_doi": "10.1016/j.cell.2020.07.013"},
        ]
    )
    molgora_ref.to_csv(output_dir / "ed4e_molgora2020_published_benchmark.csv", index=False)

    if pancancer_csv.exists():
        pan = pd.read_csv(pancancer_csv)
        exh_cols = [c for c in ("PDCD1", "HAVCR2", "LAG3", "TIGIT", "CTLA4") if c in pan.columns]
        if "TREM2" in pan.columns and exh_cols and "cancer_type" in pan.columns:
            pan["exhaustion_sig"] = pan[exh_cols].mean(axis=1)
            pan_rows = []
            for ctype, grp in pan.groupby("cancer_type", observed=True):
                sub = grp[["TREM2", "exhaustion_sig"]].dropna()
                if len(sub) < 25:
                    continue
                rho, p_v = stats.spearmanr(sub["TREM2"], sub["exhaustion_sig"])
                pan_rows.append(
                    {
                        "cancer_type": str(ctype),
                        "n_tumours": int(len(sub)),
                        "spearman_rho": float(rho),
                        "p_value": float(p_v),
                    }
                )
            pan_df = pd.DataFrame(pan_rows)
            if not pan_df.empty:
                pan_df["fdr_bh"] = multipletests(pan_df["p_value"].to_numpy(), method="fdr_bh")[1]
                pan_df = pan_df.sort_values("spearman_rho", ascending=False).reset_index(drop=True)
            pan_df.to_csv(output_dir / "ed4f_tcga_26cancer_trem2_exhaustion_waterfall.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Extended Data Figures ED2-ED4 analyses.")
    parser.add_argument("--visium-h5ad", type=Path, default=Path("data/processed/visium_with_m2d.h5ad"))
    parser.add_argument("--tcga-prad-csv", type=Path, default=Path("data/raw/clinical/tcga_prad_492_clinical_expr.csv"))
    parser.add_argument("--pancancer-csv", type=Path, default=Path("data/raw/clinical/tcga_pancancer_26types_expr.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("output/extended_data"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.visium_h5ad.exists():
        run_ed2_visium_m2d_cd8_ratio(args.visium_h5ad, args.output_dir)
        run_ed3_spatial_disorder_diagnostics(args.visium_h5ad, args.output_dir)
    run_ed4_clinical_and_pancancer(args.tcga_prad_csv, args.pancancer_csv, args.output_dir)
    print(f"Completed Extended Data ED2-ED4 analyses -> {args.output_dir}")


if __name__ == "__main__":
    main()
