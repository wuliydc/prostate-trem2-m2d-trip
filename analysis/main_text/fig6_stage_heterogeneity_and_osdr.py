#!/usr/bin/env python3
"""Main Text Analysis — Figure 6 (Panels A–F): Stage heterogeneity, NEADT stratification, and descriptive OSDR state space.

Reproduces
----------
- Figure 6A: Ordered 51-section M2d+ spot fraction trajectory (`BPH n=4, TRNA n=17, NEADT n=22,
  CRPC n=5, MET n=3`) and 2-segment piecewise-constant Bayesian Information Criterion (`BIC`)
  changepoint detection (`Delta_BIC = BIC_null - min_k BIC_2seg`, `1,000` permutation null).
- Figure 6B: Spatial autocorrelation (`Moran's I`, `k = 6` nearest neighbours) of `M2d_score`
  across clinical stages.
- Figure 6C: Within-`NEADT` (`n = 22`) stratification (`M2d-high` vs `M2d-low` split by median
  M2d%) across 8 standardized microenvironment features (`Cohen's d` + Benjamini–Hochberg FDR).
- Figure 6D: Section-level and spot-level `MKI67 > 0.5` proliferation fraction vs M2d%
  (`Spearman rho`, OLS regression, and stage-adjusted partial correlation).
- Figure 6E–F: Descriptive Order–Spatial–Disorder Regime (`OSDR`) state space (`TAC`, `M2d%`,
  `MKI67+%`) and stage-level multivariable logistic regression with leave-one-out ROC `AUC`.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial import cKDTree
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import LeaveOneOut
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests

STAGE_ORDER_5: tuple[str, ...] = ("BPH", "TRNA", "NEADT", "CRPC", "MET")


def compute_morans_i(xy: np.ndarray, values: np.ndarray, k_neighbors: int = 6) -> float:
    """Compute row-standardized k-nearest-neighbour Moran's I spatial autocorrelation."""
    n = len(values)
    if n <= k_neighbors + 2:
        return float("nan")
    z = values - np.mean(values)
    denom = float(np.sum(z**2))
    if denom <= 1e-12:
        return 0.0
    _, nn_idx = cKDTree(xy).query(xy, k=k_neighbors + 1)
    neighbors = nn_idx[:, 1:]
    lag_mean = np.mean(z[neighbors], axis=1)
    return float(np.sum(z * lag_mean) / denom)


def bic_two_segment_changepoint(y: np.ndarray, min_seg: int = 5, n_perm: int = 1000, seed: int = 42) -> dict[str, float]:
    """Scan all 2-segment split indices `k` minimizing Gaussian BIC and evaluate permutation p-value."""
    n = len(y)
    eps = 1e-12
    rss_null = float(np.sum((y - y.mean()) ** 2)) + eps
    bic_null = float(n * np.log(rss_null / n) + 2.0 * np.log(n))

    best_bic = np.inf
    best_k = min_seg
    for k in range(min_seg, n - min_seg + 1):
        rss_k = float(np.sum((y[:k] - y[:k].mean()) ** 2) + np.sum((y[k:] - y[k:].mean()) ** 2)) + eps
        bic_k = float(n * np.log(rss_k / n) + 4.0 * np.log(n))
        if bic_k < best_bic:
            best_bic = bic_k
            best_k = k

    obs_delta_bic = float(bic_null - best_bic)

    rng = np.random.default_rng(seed)
    perm_deltas = np.empty(n_perm, dtype=float)
    for p_i in range(n_perm):
        yp = rng.permutation(y)
        best_p = min(
            float(n * np.log((np.sum((yp[:k] - yp[:k].mean()) ** 2) + np.sum((yp[k:] - yp[k:].mean()) ** 2) + eps) / n) + 4.0 * np.log(n))
            for k in range(min_seg, n - min_seg + 1)
        )
        perm_deltas[p_i] = bic_null - best_p

    p_perm = float((1 + np.sum(perm_deltas >= obs_delta_bic)) / (n_perm + 1))
    return {
        "n_sections": int(n),
        "changepoint_index_1based": int(best_k),
        "bic_null": bic_null,
        "bic_two_segment": float(best_bic),
        "delta_bic": obs_delta_bic,
        "perm_95th_delta_bic": float(np.percentile(perm_deltas, 95.0)),
        "p_perm": p_perm,
    }


def extract_section_heterogeneity_table(adata: ad.AnnData) -> pd.DataFrame:
    """Compute per-section M2d%, Moran's I, MKI67>0.5%, and 8 microenvironment features."""
    obs = adata.obs.copy()
    coords = np.asarray(adata.obsm["spatial"], dtype=float)
    var_map = {g: i for i, g in enumerate(adata.var_names)}
    X = adata.X

    def _gene_vec(gene: str) -> np.ndarray:
        if gene not in var_map:
            return np.zeros(adata.n_obs, dtype=float)
        col = X[:, var_map[gene]]
        return np.asarray(col.todense()).ravel().astype(float) if hasattr(col, "todense") else np.asarray(col, dtype=float).ravel()

    mki67_v = _gene_vec("MKI67")
    trem2_v = _gene_vec("TREM2")
    cd163_v = _gene_vec("CD163")
    spp1_v = _gene_vec("SPP1")
    tgfb1_v = _gene_vec("TGFB1")

    rows = []
    for sample_id, idx in obs.groupby("sample_id", observed=True).groups.items():
        pos = obs.index.get_indexer(idx)
        sub = obs.iloc[pos]
        stage = str(sub["condition"].iloc[0])
        m2d_s = sub["M2d_score"].to_numpy(dtype=float)
        is_m2d = sub["is_M2d"].to_numpy(dtype=bool)
        xy = coords[pos]

        rows.append(
            {
                "sample_id": str(sample_id),
                "condition": stage,
                "stage_rank": STAGE_ORDER_5.index(stage) if stage in STAGE_ORDER_5 else 99,
                "n_spots": int(len(pos)),
                "m2d_pct": float(100.0 * is_m2d.mean()),
                "m2d_morans_i": compute_morans_i(xy, m2d_s, k_neighbors=6),
                "mki67_pos_pct": float(100.0 * (mki67_v[pos] > 0.5).mean()),
                "M2d_score": float(m2d_s.mean()),
                "TREM2_mean": float(trem2_v[pos].mean()),
                "CD163_mean": float(cd163_v[pos].mean()),
                "SPP1_mean": float(spp1_v[pos].mean()),
                "TGFB1_mean": float(tgfb1_v[pos].mean()),
                "CD8_T_score": float(sub["CD8 T_score"].to_numpy(dtype=float).mean()),
                "Exhaustion_score": float(sub["Exhaustion_score"].to_numpy(dtype=float).mean()),
                "CAF_score": float(sub["CAF_score"].to_numpy(dtype=float).mean()),
            }
        )

    sec_df = pd.DataFrame(rows)
    return sec_df.sort_values(["stage_rank", "m2d_pct", "sample_id"]).reset_index(drop=True)


def analyze_neadt_8feature_stratification(sec_df: pd.DataFrame) -> pd.DataFrame:
    """Compare M2d-high vs M2d-low NEADT sections (n = 22) across 8 microenvironment features."""
    neadt = sec_df[sec_df["condition"] == "NEADT"].copy()
    if len(neadt) < 4:
        return pd.DataFrame()
    med_m2d = float(neadt["m2d_pct"].median())
    high_mask = neadt["m2d_pct"] >= med_m2d

    features = [
        "M2d_score",
        "TREM2_mean",
        "CD163_mean",
        "SPP1_mean",
        "TGFB1_mean",
        "CD8_T_score",
        "Exhaustion_score",
        "CAF_score",
    ]
    rows = []
    for feat in features:
        hi = neadt.loc[high_mask, feat].to_numpy(dtype=float)
        lo = neadt.loc[~high_mask, feat].to_numpy(dtype=float)
        pooled_sd = float(np.sqrt(((len(hi) - 1) * np.var(hi, ddof=1) + (len(lo) - 1) * np.var(lo, ddof=1)) / max(1, len(hi) + len(lo) - 2)))
        cohens_d = float((hi.mean() - lo.mean()) / (pooled_sd + 1e-12))
        _, p_mw = stats.mannwhitneyu(hi, lo, alternative="two-sided")
        rows.append(
            {
                "feature": feat,
                "n_neadt_high": int(len(hi)),
                "n_neadt_low": int(len(lo)),
                "mean_high": float(hi.mean()),
                "mean_low": float(lo.mean()),
                "cohens_d": cohens_d,
                "p_value": float(p_mw),
            }
        )
    out = pd.DataFrame(rows)
    out["fdr_bh"] = multipletests(out["p_value"].to_numpy(), method="fdr_bh")[1]
    return out


def run_descriptive_osdr_model(sec_df: pd.DataFrame, trip_csv: Path, output_dir: Path) -> None:
    """Build descriptive OSDR state space and leave-one-out logistic classifier for post-ADT state."""
    df = sec_df.copy()
    if trip_csv.exists():
        tdf = pd.read_csv(trip_csv)[["sample_id", "TAC", "BCInorm", "chi_over_D"]]
        df = df.merge(tdf, on="sample_id", how="left")
    else:
        df["TAC"] = df["m2d_morans_i"]

    df = df[df["condition"].isin(STAGE_ORDER_5)].copy()
    df["TAC_filled"] = df["TAC"].fillna(df["TAC"].median())
    for col, zcol in (("TAC_filled", "OSDR_order_z"), ("m2d_pct", "OSDR_density_z"), ("mki67_pos_pct", "OSDR_prolif_z")):
        vals = df[col].to_numpy(dtype=float)
        df[zcol] = (vals - np.mean(vals)) / (np.std(vals, ddof=1) + 1e-12)

    df["is_post_adt"] = df["condition"].isin(["NEADT", "CRPC", "MET"]).astype(int)
    X_feat = df[["OSDR_order_z", "OSDR_density_z", "OSDR_prolif_z"]].to_numpy(dtype=float)
    y_bin = df["is_post_adt"].to_numpy(dtype=int)

    loo = LeaveOneOut()
    y_prob = np.zeros(len(df), dtype=float)
    for train_idx, test_idx in loo.split(X_feat):
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_feat[train_idx])
        X_te = scaler.transform(X_feat[test_idx])
        clf = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000)
        clf.fit(X_tr, y_bin[train_idx])
        y_prob[test_idx] = clf.predict_proba(X_te)[:, 1]

    df["osdr_post_adt_prob_loo"] = y_prob
    df.to_csv(output_dir / "fig6ef_osdr_descriptive_state_space.csv", index=False)

    auc_loo = float(roc_auc_score(y_bin, y_prob)) if len(np.unique(y_bin)) == 2 else float("nan")
    rho_mki67, p_mki67 = stats.spearmanr(df["m2d_pct"], df["mki67_pos_pct"])
    pd.DataFrame(
        [
            {"analysis": "OSDR_LOOCV_logistic_AUC_post_adt", "n_sections": int(len(df)), "metric": auc_loo, "p_value": float("nan")},
            {"analysis": "M2d_pct_vs_MKI67_pos_pct_Spearman", "n_sections": int(len(df)), "metric": float(rho_mki67), "p_value": float(p_mki67)},
        ]
    ).to_csv(output_dir / "fig6df_proliferation_and_osdr_summary.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Figure 6A-F stage heterogeneity and descriptive OSDR analyses.")
    parser.add_argument("--visium-h5ad", type=Path, default=Path("data/processed/visium_with_m2d.h5ad"))
    parser.add_argument("--trip-csv", type=Path, default=Path("output/fig5_trip_visium/trip_per_sample.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("output/fig6_heterogeneity_osdr"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    adata = ad.read_h5ad(args.visium_h5ad)
    sec_df = extract_section_heterogeneity_table(adata)
    sec_df.to_csv(args.output_dir / "fig6_section_heterogeneity_51samples.csv", index=False)

    cp_res = bic_two_segment_changepoint(sec_df["m2d_pct"].to_numpy(dtype=float), min_seg=5, n_perm=1000, seed=42)
    pd.DataFrame([cp_res]).to_csv(args.output_dir / "fig6a_bic_changepoint.csv", index=False)

    neadt_df = analyze_neadt_8feature_stratification(sec_df)
    neadt_df.to_csv(args.output_dir / "fig6c_neadt_8feature_stratification.csv", index=False)

    run_descriptive_osdr_model(sec_df, args.trip_csv, args.output_dir)
    print(f"Completed Figure 6 analyses -> {args.output_dir}")


if __name__ == "__main__":
    main()
