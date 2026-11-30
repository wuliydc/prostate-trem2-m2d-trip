#!/usr/bin/env python3
"""Main Text Analysis — Figure 1 (Panels B–I): Peritumoral M2d macrophage spatial barrier metrics.

Reproduces
----------
- Figure 1C: PSMA+ tumour-zone M2d macrophage density across clinical stages (Kruskal–Wallis +
  Bonferroni-adjusted Mann–Whitney U test for TRNA vs NEADT).
- Figure 1D: CD8+ T-cell distance to nearest PSMA+ tumour spot across stages (spot-level
  Kruskal–Wallis + section-median and linear mixed-effects sensitivity analysis).
- Figure 1F: Paired peri-tumoral (<= 200 um) vs distal (> 200 um) M2d enrichment (Wilcoxon
  signed-rank test) and Barrier Index per Visium section.
- Figure 1H: Radial exponential decay fit `M2d(d) = A * exp(-d / lambda)` across 25 um bins
  (50–275 um) from nearest M2d+ core, reporting characteristic 1/e length `lambda`, half-decay
  distance `d_half = lambda * ln(2)`, and coefficient of determination `R^2`.
- Figure 1G & 1I: Distance-cutoff sensitivity analysis (50, 100, 150, 200, 300 um) and
  cross-method standardized effect sizes.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import curve_fit
from scipy.spatial import cKDTree
import statsmodels.formula.api as smf

STAGE_ORDER_4: tuple[str, ...] = ("BPH", "TRNA", "NEADT", "CRPC")
VISIUM_SPOT_PITCH_UM: float = 100.0
PERI_CUTOFF_DEFAULT_UM: float = 200.0
SENSITIVITY_CUTOFFS_UM: tuple[float, ...] = (50.0, 100.0, 150.0, 200.0, 300.0)


def infer_px_to_um(xy: np.ndarray) -> float:
    """Estimate pixel-to-micrometre conversion factor from median nearest-spot pitch (~100 um)."""
    if len(xy) < 10:
        return 1.0
    dists, _ = cKDTree(xy).query(xy, k=2)
    nn_px = float(np.median(dists[:, 1]))
    return VISIUM_SPOT_PITCH_UM / nn_px if nn_px > 0 else 1.0


def exp_decay_model(distance_um: np.ndarray, amplitude: float, decay_lambda: float) -> np.ndarray:
    """Single-exponential radial decay `A * exp(-d / lambda)`."""
    return amplitude * np.exp(-distance_um / decay_lambda)


def compute_section_barrier_table(
    adata: ad.AnnData,
    peri_cutoff_um: float = PERI_CUTOFF_DEFAULT_UM,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute per-section M2d density, CD8+ distance to tumour, and peri/distal enrichment."""
    obs = adata.obs.copy()
    spatial_all = np.asarray(adata.obsm["spatial"], dtype=float)

    section_rows: list[dict[str, object]] = []
    cd8_spot_rows: list[dict[str, object]] = []
    radial_bin_edges = np.arange(37.5, 287.6, 25.0)
    radial_bin_centers = 0.5 * (radial_bin_edges[:-1] + radial_bin_edges[1:])
    radial_accum: list[pd.DataFrame] = []

    for sample_id, idx in obs.groupby("sample_id", observed=True).groups.items():
        pos = obs.index.get_indexer(idx)
        sub = obs.iloc[pos]
        stage = str(sub["condition"].iloc[0])
        xy_px = spatial_all[pos]
        px_to_um = infer_px_to_um(xy_px)
        xy_um = xy_px * px_to_um

        tum_scores = sub["Luminal PSMA+_score"].to_numpy(dtype=float)
        m2d_scores = sub["M2d_score"].to_numpy(dtype=float)
        cd8_scores = sub["CD8 T_score"].to_numpy(dtype=float)
        is_m2d = sub["is_M2d"].to_numpy(dtype=bool)

        pos_tum = tum_scores[tum_scores > 0]
        tum_thresh = float(np.quantile(pos_tum, 0.60)) if len(pos_tum) >= 5 else 0.5
        is_tum = tum_scores >= tum_thresh

        pos_cd8 = cd8_scores[cd8_scores > 0]
        cd8_thresh = float(np.quantile(pos_cd8, 0.75)) if len(pos_cd8) >= 5 else 0.25
        is_cd8 = cd8_scores >= cd8_thresh

        psma_m2d_pct = float(100.0 * is_m2d[is_tum].mean()) if is_tum.sum() >= 3 else float("nan")

        if is_tum.sum() >= 3 and (~is_tum).sum() >= 5:
            tum_tree = cKDTree(xy_um[is_tum])
            dist_to_tum, _ = tum_tree.query(xy_um, k=1)
            stroma_mask = ~is_tum
            peri_mask = stroma_mask & (dist_to_tum <= peri_cutoff_um)
            distal_mask = stroma_mask & (dist_to_tum > peri_cutoff_um)

            m2d_peri = float(100.0 * is_m2d[peri_mask].mean()) if peri_mask.sum() >= 3 else float("nan")
            m2d_distal = float(100.0 * is_m2d[distal_mask].mean()) if distal_mask.sum() >= 3 else float("nan")
            ctl_peri = float(100.0 * is_cd8[peri_mask].mean()) if peri_mask.sum() >= 3 else float("nan")
            ctl_distal = float(100.0 * is_cd8[distal_mask].mean()) if distal_mask.sum() >= 3 else float("nan")

            m2d_enrich = float(np.log2((m2d_peri + 0.1) / (m2d_distal + 0.1))) if np.isfinite(m2d_peri * m2d_distal) else float("nan")
            ctl_enrich = float(np.log2((ctl_peri + 0.1) / (ctl_distal + 0.1))) if np.isfinite(ctl_peri * ctl_distal) else float("nan")
            barrier_ratio = float(m2d_enrich - ctl_enrich) if np.isfinite(m2d_enrich) and np.isfinite(ctl_enrich) else float("nan")

            cd8_stroma = is_cd8 & stroma_mask
            for d_val in dist_to_tum[cd8_stroma]:
                cd8_spot_rows.append(
                    {
                        "sample_id": str(sample_id),
                        "condition": stage,
                        "cd8_dist_to_tumor_um": float(d_val),
                    }
                )
            median_cd8_dist = float(np.median(dist_to_tum[cd8_stroma])) if cd8_stroma.any() else float("nan")
        else:
            peri_mask = np.zeros(len(sub), dtype=bool)
            m2d_peri = m2d_distal = ctl_peri = ctl_distal = float("nan")
            m2d_enrich = ctl_enrich = barrier_ratio = median_cd8_dist = float("nan")

        if is_m2d.sum() >= 3:
            m2d_tree = cKDTree(xy_um[is_m2d])
            dist_from_m2d, _ = m2d_tree.query(xy_um, k=1)
            bin_idx = np.digitize(dist_from_m2d, radial_bin_edges) - 1
            valid_b = (bin_idx >= 0) & (bin_idx < len(radial_bin_centers))
            if valid_b.any():
                radial_accum.append(
                    pd.DataFrame(
                        {
                            "distance_bin": radial_bin_centers[bin_idx[valid_b]],
                            "m2d_signal": m2d_scores[valid_b],
                        }
                    )
                )

        section_rows.append(
            {
                "sample_id": str(sample_id),
                "condition": stage,
                "n_spots": int(len(sub)),
                "n_tumor": int(is_tum.sum()),
                "n_peri": int(peri_mask.sum()),
                "psma_m2d_density_pct": psma_m2d_pct,
                "m2d_peri": m2d_peri,
                "m2d_distal": m2d_distal,
                "m2d_enrich": m2d_enrich,
                "ctl_peri": ctl_peri,
                "ctl_distal": ctl_distal,
                "ctl_enrich": ctl_enrich,
                "barrier_ratio": barrier_ratio,
                "median_cd8_dist_um": median_cd8_dist,
            }
        )

    sec_df = pd.DataFrame(section_rows)
    cd8_df = pd.DataFrame(cd8_spot_rows)

    if radial_accum:
        all_rad = pd.concat(radial_accum, ignore_index=True)
        rad_df = (
            all_rad.groupby("distance_bin", observed=True)["m2d_signal"]
            .agg(mean="mean", sem="sem", count="count")
            .reset_index()
            .sort_values("distance_bin")
        )
    else:
        rad_df = pd.DataFrame(columns=["distance_bin", "mean", "sem", "count"])

    return sec_df, cd8_df, rad_df


def fit_radial_decay(rad_df: pd.DataFrame) -> dict[str, float]:
    """Fit `M2d(d) = A * exp(-d / lambda)` across 25 um radial bins."""
    df_pos = rad_df[rad_df["mean"] > 0].sort_values("distance_bin")
    x = df_pos["distance_bin"].to_numpy(dtype=float)
    y = df_pos["mean"].to_numpy(dtype=float)
    popt, _ = curve_fit(exp_decay_model, x, y, p0=[float(y[0]), 40.0], maxfev=10000)
    a_fit, lam_fit = float(popt[0]), float(popt[1])
    y_hat = exp_decay_model(x, a_fit, lam_fit)
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return {
        "amplitude_A": a_fit,
        "lambda_1e_um": lam_fit,
        "d_half_um": float(lam_fit * np.log(2.0)),
        "R2": r2,
        "n_bins": int(len(df_pos)),
    }


def run_distance_sensitivity(adata: ad.AnnData) -> pd.DataFrame:
    """Evaluate paired peri-tumoral vs distal M2d enrichment across multiple distance cutoffs."""
    rows = []
    for cutoff in SENSITIVITY_CUTOFFS_UM:
        sec_df, _, _ = compute_section_barrier_table(adata, peri_cutoff_um=cutoff)
        valid = sec_df.dropna(subset=["m2d_peri", "m2d_distal"])
        if len(valid) >= 5:
            stat_w, p_w = stats.wilcoxon(valid["m2d_peri"], valid["m2d_distal"], alternative="two-sided")
            diff = valid["m2d_peri"] - valid["m2d_distal"]
            dz = float(diff.mean() / (diff.std(ddof=1) + 1e-12))
        else:
            stat_w = p_w = dz = float("nan")
        rows.append(
            {
                "peri_cutoff_um": cutoff,
                "n_sections": int(len(valid)),
                "median_peri_pct": float(valid["m2d_peri"].median()) if len(valid) else float("nan"),
                "median_distal_pct": float(valid["m2d_distal"].median()) if len(valid) else float("nan"),
                "cohens_dz": dz,
                "wilcoxon_stat": float(stat_w),
                "p_value": float(p_w),
            }
        )
    return pd.DataFrame(rows)


def run_fig1_analysis(visium_h5ad: Path, output_dir: Path) -> None:
    """Execute Figure 1B–I statistical analyses and export tidy CSV tables."""
    output_dir.mkdir(parents=True, exist_ok=True)
    adata = ad.read_h5ad(visium_h5ad)

    sec_df, cd8_df, rad_df = compute_section_barrier_table(adata, peri_cutoff_um=PERI_CUTOFF_DEFAULT_UM)
    sec_df.to_csv(output_dir / "visium_barrier_per_sample.csv", index=False)
    cd8_df.to_csv(output_dir / "fig1d_cd8_spot_distances.csv", index=False)
    rad_df.to_csv(output_dir / "fig1h_radial_decay_bins.csv", index=False)

    stat_rows: list[dict[str, object]] = []

    sub_4stage = sec_df[sec_df["condition"].isin(STAGE_ORDER_4)].dropna(subset=["psma_m2d_density_pct"])
    groups_1c = [sub_4stage[sub_4stage["condition"] == s]["psma_m2d_density_pct"].to_numpy() for s in STAGE_ORDER_4]
    groups_1c = [g for g in groups_1c if len(g) > 0]
    if len(groups_1c) >= 2:
        kw_h, kw_p = stats.kruskal(*groups_1c)
        trna_vals = sub_4stage[sub_4stage["condition"] == "TRNA"]["psma_m2d_density_pct"].to_numpy()
        neadt_vals = sub_4stage[sub_4stage["condition"] == "NEADT"]["psma_m2d_density_pct"].to_numpy()
        _, p_mw = stats.mannwhitneyu(trna_vals, neadt_vals, alternative="two-sided")
        stat_rows.append(
            {
                "panel": "1C",
                "analysis": "PSMA+ M2d density across 4 clinical stages",
                "n_units": int(len(sub_4stage)),
                "statistic": float(kw_h),
                "p_value": float(kw_p),
                "posthoc_TRNA_vs_NEADT_bonferroni_p": float(min(1.0, p_mw * 6.0)),
            }
        )

    cd8_4stage = cd8_df[cd8_df["condition"].isin(STAGE_ORDER_4)]
    groups_1d_spot = [cd8_4stage[cd8_4stage["condition"] == s]["cd8_dist_to_tumor_um"].to_numpy() for s in STAGE_ORDER_4]
    groups_1d_spot = [g for g in groups_1d_spot if len(g) > 0]
    if len(groups_1d_spot) >= 2:
        kw_spot_h, kw_spot_p = stats.kruskal(*groups_1d_spot)
        stat_rows.append(
            {
                "panel": "1D_spot",
                "analysis": "Spot-level CD8+ distance to PSMA+ tumour across 4 stages",
                "n_units": int(len(cd8_4stage)),
                "statistic": float(kw_spot_h),
                "p_value": float(kw_spot_p),
            }
        )

        sec_med = sec_df[sec_df["condition"].isin(STAGE_ORDER_4)].dropna(subset=["median_cd8_dist_um"])
        groups_1d_sec = [sec_med[sec_med["condition"] == s]["median_cd8_dist_um"].to_numpy() for s in STAGE_ORDER_4]
        groups_1d_sec = [g for g in groups_1d_sec if len(g) > 0]
        kw_sec_h, kw_sec_p = stats.kruskal(*groups_1d_sec)
        lmm_p = float("nan")
        try:
            lmm = smf.mixedlm("cd8_dist_to_tumor_um ~ C(condition)", data=cd8_4stage, groups=cd8_4stage["sample_id"]).fit(reml=False)
            null_lmm = smf.mixedlm("cd8_dist_to_tumor_um ~ 1", data=cd8_4stage, groups=cd8_4stage["sample_id"]).fit(reml=False)
            lr_stat = max(0.0, 2.0 * float(lmm.llf - null_lmm.llf))
            lmm_p = float(stats.chi2.sf(lr_stat, df=len(groups_1d_sec) - 1))
        except Exception:
            pass
        stat_rows.append(
            {
                "panel": "1D_section_sensitivity",
                "analysis": "Section-median KW and random-intercept mixed model for CD8+ distance",
                "n_units": int(len(sec_med)),
                "statistic": float(kw_sec_h),
                "p_value": float(kw_sec_p),
                "lmm_lrt_p_value": lmm_p,
            }
        )

    paired_1f = sec_df.dropna(subset=["m2d_peri", "m2d_distal"])
    if len(paired_1f) >= 5:
        w_stat, w_p = stats.wilcoxon(paired_1f["m2d_peri"], paired_1f["m2d_distal"], alternative="two-sided")
        stat_rows.append(
            {
                "panel": "1F",
                "analysis": "Paired peri-tumoral (<=200 um) vs distal (>200 um) M2d density",
                "n_units": int(len(paired_1f)),
                "statistic": float(w_stat),
                "p_value": float(w_p),
            }
        )

    if len(rad_df) >= 4:
        decay = fit_radial_decay(rad_df)
        pd.DataFrame([decay]).to_csv(output_dir / "fig1h_radial_decay_fit.csv", index=False)
        stat_rows.append(
            {
                "panel": "1H",
                "analysis": "Radial exponential decay from M2d+ core (25 um bins)",
                "n_units": decay["n_bins"],
                "statistic": decay["lambda_1e_um"],
                "p_value": decay["R2"],
            }
        )

    sens_df = run_distance_sensitivity(adata)
    sens_df.to_csv(output_dir / "fig1i_distance_cutoff_sensitivity.csv", index=False)
    pd.DataFrame(stat_rows).to_csv(output_dir / "fig1_statistical_summary.csv", index=False)
    print(f"Saved Figure 1 statistical outputs -> {output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Figure 1B-I spatial barrier analyses.")
    parser.add_argument("--visium-h5ad", type=Path, default=Path("data/processed/visium_with_m2d.h5ad"))
    parser.add_argument("--output-dir", type=Path, default=Path("output/fig1_spatial_barrier"))
    args = parser.parse_args()
    run_fig1_analysis(args.visium_h5ad, args.output_dir)


if __name__ == "__main__":
    main()
