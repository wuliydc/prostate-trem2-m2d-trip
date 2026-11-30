#!/usr/bin/env python3
"""Main Text Analysis — Figure 3 (Panels A–B): Macrophage efferocytic receptor-coupled transcriptional programmes.

Reproduces
----------
- Figure 3A: Across macrophages in human prostate Xenium sections (42,609 macrophages across 7
  sections), pathway and transcription-factor activities are inferred using univariate linear
  models (`decoupler` ULM) on PROGENy (top 500 target weights), CollecTRI, and curated LXR,
  efferocytic resolution, and TREM2-DAM gene sets with receptor and 12-gene M2d signature genes
  excluded to avoid circularity. Within each section, standardized activity is regressed on
  standardized receptor expression (`MERTK, TREM2, CXCR4, HAVCR2`) controlling for `log_total`
  transcripts and `m2d_score` using HC3 robust standard errors, pooled by fixed-effect inverse-
  variance weighting, and benchmarked against 50 detection-matched placebo genes.
- Figure 3B: Untreated human scRNA-seq cohort (GSE181294: 5 healthy, 14 adjacent-normal, 18
  tumour samples with >= 20 macrophages) paired Wilcoxon signed-rank test (`n = 14` matched
  pairs), HC3 depth-adjusted linear model, and IMC cleaved caspase-3+ apoptotic cell to CD163+
  M2d macrophage nearest-neighbour permutation ratio (`399` label permutations across 72 ROIs).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial import cKDTree
import statsmodels.api as sm

try:
    import decoupler as dc
except ImportError:  # pragma: no cover - optional if pre-fetched network TSVs are supplied
    dc = None

RECEPTORS_OF_INTEREST: tuple[str, ...] = ("MERTK", "TREM2", "CXCR4", "HAVCR2")
REGULON_TFS: tuple[str, ...] = (
    "NR1H3",
    "NR1H2",
    "PPARG",
    "PPARD",
    "MITF",
    "TFE3",
    "SPI1",
    "MAFB",
    "STAT1",
    "STAT3",
    "NFKB1",
    "RELA",
    "CEBPB",
    "SMAD3",
    "HIF1A",
)
XENIUM_M2D_OVERLAP_GENES: set[str] = {
    "TREM2",
    "CD163",
    "MRC1",
    "FOLR2",
    "CYP27A1",
    "LPL",
    "ACP5",
    "SOAT1",
    "NR1H3",
    "LIPA",
    "CD36",
    "MSR1",
    "MERTK",
    "CXCR4",
    "HAVCR2",
}

CURATED_PROGRAMMES: dict[str, tuple[str, ...]] = {
    "curated:LXR_efferocytosis": ("ABCA1", "ABCG1", "MYLIP", "SREBF1", "PLTP", "ABCA7"),
    "curated:Resolution": ("IL10", "TGFB1", "SOCS1", "SOCS3", "NR4A1", "PTGS2", "SPHK1", "ARG1"),
    "curated:TREM2_DAM": ("CST7", "ITGAX", "CLEC7A", "CTSL", "AXL", "CH25H", "IGF1", "LILRB4", "LAMP1"),
}


def build_noncircular_gene_network(panel_genes: set[str], net_dir: Path | None = None) -> pd.DataFrame:
    """Assemble PROGENy, CollecTRI, and curated macrophage sets while excluding M2d/receptor genes."""
    net_parts: list[pd.DataFrame] = []
    if net_dir is not None and (net_dir / "progeny_human_top500.tsv").exists():
        progeny = pd.read_csv(net_dir / "progeny_human_top500.tsv", sep="\t")[["source", "target", "weight"]].copy()
        progeny["source"] = "PROGENy:" + progeny["source"].astype(str)
        net_parts.append(progeny)
    elif dc is not None:
        progeny = dc.op.progeny(organism="human", top=500)[["source", "target", "weight"]].copy()
        progeny["source"] = "PROGENy:" + progeny["source"].astype(str)
        net_parts.append(progeny)

    if net_dir is not None and (net_dir / "collectri_human.tsv").exists():
        collectri = pd.read_csv(net_dir / "collectri_human.tsv", sep="\t")
        collectri = collectri.loc[collectri["source"].isin(REGULON_TFS), ["source", "target", "weight"]].copy()
        collectri["source"] = "TF:" + collectri["source"].astype(str)
        net_parts.append(collectri)
    elif dc is not None:
        collectri = dc.op.collectri(organism="human")
        collectri = collectri.loc[collectri["source"].isin(REGULON_TFS), ["source", "target", "weight"]].copy()
        collectri["source"] = "TF:" + collectri["source"].astype(str)
        net_parts.append(collectri)

    for prog_name, targets in CURATED_PROGRAMMES.items():
        for tg in targets:
            net_parts.append(pd.DataFrame([{"source": prog_name, "target": tg, "weight": 1.0}]))

    net = pd.concat(net_parts, ignore_index=True)
    net = net[net["target"].isin(panel_genes - XENIUM_M2D_OVERLAP_GENES)].drop_duplicates(subset=["source", "target"])
    counts = net.groupby("source")["target"].transform("count")
    return net[counts >= 5].reset_index(drop=True)


def run_ulm_activities(mac_adata: ad.AnnData, net: pd.DataFrame) -> pd.DataFrame:
    """Compute per-cell univariate linear model (ULM) t-statistics using decoupler or exact vectorized OLS."""
    if dc is not None:
        adata_copy = mac_adata.copy()
        res = dc.mt.ulm(adata_copy, net, tmin=5, verbose=False)
        if res is not None:
            scores = res[0]
        else:
            obsm_key = next(k for k in adata_copy.obsm if k.endswith("estimate") or k.startswith("score"))
            scores = adata_copy.obsm[obsm_key]
        return pd.DataFrame(scores, index=mac_adata.obs_names)

    genes = list(mac_adata.var_names)
    gidx = {g: i for i, g in enumerate(genes)}
    X = mac_adata.X.toarray() if hasattr(mac_adata.X, "toarray") else np.asarray(mac_adata.X, dtype=float)
    n_genes = X.shape[1]
    df_dof = max(1, n_genes - 2)
    X_centered = X - X.mean(axis=1, keepdims=True)
    X_ss = np.sqrt(np.maximum(np.sum(X_centered**2, axis=1, keepdims=True), 1e-12))

    out_cols: dict[str, np.ndarray] = {}
    for src, grp in net.groupby("source", observed=True):
        w = np.zeros(n_genes, dtype=float)
        for _, r in grp.iterrows():
            if r["target"] in gidx:
                w[gidx[r["target"]]] = float(r["weight"])
        w_c = w - w.mean()
        w_ss = float(np.sqrt(np.maximum(np.sum(w_c**2), 1e-12)))
        r_corr = (X_centered @ w_c) / (X_ss.ravel() * w_ss)
        r_clip = np.clip(r_corr, -0.999999, 0.999999)
        out_cols[str(src)] = r_clip * np.sqrt(df_dof / (1.0 - r_clip**2))
    return pd.DataFrame(out_cols, index=mac_adata.obs_names)


def fit_hc3_section_slopes(
    mac_adata: ad.AnnData,
    activities: pd.DataFrame,
    receptors: tuple[str, ...] = RECEPTORS_OF_INTEREST,
    n_placebo: int = 50,
    seed: int = 42,
) -> pd.DataFrame:
    """Estimate per-section HC3 adjusted slopes and inverse-variance pooled meta-analytic effects."""
    obs = mac_adata.obs.copy()
    X_dense = mac_adata.X.toarray() if hasattr(mac_adata.X, "toarray") else np.asarray(mac_adata.X, dtype=float)
    gene_to_idx = {g: i for i, g in enumerate(mac_adata.var_names)}
    det_rate = (X_dense > 0).mean(axis=0)

    rng = np.random.default_rng(seed)
    candidate_placebos = [
        g
        for g in mac_adata.var_names
        if g not in XENIUM_M2D_OVERLAP_GENES and 0.05 <= det_rate[gene_to_idx[g]] <= 0.60
    ]
    placebo_genes = list(rng.choice(candidate_placebos, size=min(n_placebo, len(candidate_placebos)), replace=False))
    tested_features = list(receptors) + placebo_genes

    sec_estimates: list[dict[str, object]] = []
    for sec_id, idx in obs.groupby("section_id", observed=True).groups.items():
        pos = obs.index.get_indexer(idx)
        if len(pos) < 50:
            continue
        log_tot = sm.tools.tools.add_constant(
            np.column_stack(
                [
                    stats.zscore(obs["log_total"].to_numpy(dtype=float)[pos]),
                    stats.zscore(obs["m2d_score"].to_numpy(dtype=float)[pos]),
                ]
            )
        )

        for feat in tested_features:
            if feat not in gene_to_idx:
                continue
            r_vec = X_dense[pos, gene_to_idx[feat]]
            if np.std(r_vec) < 1e-8:
                continue
            r_z = stats.zscore(r_vec)
            design = np.column_stack([log_tot, r_z])

            for prog in activities.columns:
                y_vec = activities.iloc[pos][prog].to_numpy(dtype=float)
                if np.std(y_vec) < 1e-8:
                    continue
                y_z = stats.zscore(y_vec)
                fit = sm.OLS(y_z, design).fit(cov_type="HC3")
                beta = float(fit.params[-1])
                se = float(fit.bse[-1])
                if np.isfinite(beta) and np.isfinite(se) and se > 0:
                    sec_estimates.append(
                        {
                            "section_id": str(sec_id),
                            "feature": feat,
                            "is_placebo": feat not in receptors,
                            "programme": prog,
                            "beta": beta,
                            "se": se,
                        }
                    )

    est_df = pd.DataFrame(sec_estimates)
    pooled_rows: list[dict[str, object]] = []
    for (feat, is_plac, prog), grp in est_df.groupby(["feature", "is_placebo", "programme"], observed=True):
        w = 1.0 / (grp["se"].to_numpy(dtype=float) ** 2)
        b_pool = float(np.sum(w * grp["beta"].to_numpy(dtype=float)) / np.sum(w))
        se_pool = float(np.sqrt(1.0 / np.sum(w)))
        z_val = b_pool / se_pool
        p_val = float(2.0 * stats.norm.sf(abs(z_val)))
        pooled_rows.append(
            {
                "feature": str(feat),
                "is_placebo": bool(is_plac),
                "programme": str(prog),
                "n_sections": int(len(grp)),
                "pooled_beta": b_pool,
                "pooled_se": se_pool,
                "z_score": z_val,
                "p_value": p_val,
            }
        )
    out_df = pd.DataFrame(pooled_rows)
    if not out_df.empty:
        from statsmodels.stats.multitest import multipletests

        out_df["fdr_bh"] = multipletests(out_df["p_value"].to_numpy(), method="fdr_bh")[1]
    return out_df


def analyze_gse181294_donor_validation(summary_csv: Path, output_dir: Path) -> None:
    """Run paired adjacent-normal vs tumour Wilcoxon and HC3 depth-adjusted tests on GSE181294."""
    df = pd.read_csv(summary_csv)
    piv = df.pivot_table(index="donor_id", columns="tissue_group", values=["MERTK", "NR1H3", "RXRA", "RELA", "STAT3"])
    rows = []
    for gene in ("MERTK", "NR1H3", "RXRA", "RELA", "STAT3"):
        if gene not in df.columns:
            continue
        adj_col = next((c for c in piv[gene].columns if "adj" in str(c).lower() or "normal" in str(c).lower()), None)
        tum_col = next((c for c in piv[gene].columns if "tum" in str(c).lower()), None)
        if adj_col is not None and tum_col is not None:
            paired = piv[gene][[adj_col, tum_col]].dropna()
            w_stat, p_pair = stats.wilcoxon(paired[tum_col], paired[adj_col], alternative="two-sided")
            n_pairs = int(len(paired))
        else:
            w_stat = p_pair = float("nan")
            n_pairs = 0

        sub = df[df["tissue_group"].str.contains("Adj|Normal|Tum", case=False, regex=True)].copy()
        sub["is_tumor"] = sub["tissue_group"].str.contains("Tum", case=False).astype(float)
        X_mat = sm.add_constant(sub[["is_tumor", "mean_log_umi"]])
        hc3 = sm.OLS(sub[gene].to_numpy(dtype=float), X_mat).fit(cov_type="HC3")
        rows.append(
            {
                "gene": gene,
                "role": "Negative_control" if gene in {"RELA", "STAT3"} else "Efferocytic_LXR_axis",
                "n_matched_pairs": n_pairs,
                "paired_wilcoxon_stat": float(w_stat),
                "paired_wilcoxon_p": float(p_pair),
                "hc3_tumor_vs_adj_beta": float(hc3.params["is_tumor"]),
                "hc3_p_value": float(hc3.pvalues["is_tumor"]),
            }
        )
    pd.DataFrame(rows).to_csv(output_dir / "fig3b_gse181294_receptor_tf_stats.csv", index=False)


def analyze_imc_caspase3_proximity(imc_h5ad: Path, output_dir: Path, n_perm: int = 399, seed: int = 0) -> None:
    """Evaluate cleaved caspase-3+ cell to CD163+ M2d NND permutation ratio across IMC ROIs."""
    adata = ad.read_h5ad(imc_h5ad)
    obs = adata.obs.copy()
    X = np.asarray(adata.X, dtype=float)
    xy_all = np.asarray(adata.obsm["spatial"] if "spatial" in adata.obsm else obs[["x", "y"]], dtype=float)

    casp_col = next((i for i, m in enumerate(adata.var_names) if "casp" in m.lower()), None)
    if casp_col is None:
        return
    casp_vals = X[:, casp_col]
    casp_thresh = float(np.percentile(casp_vals, 90.0))

    rng = np.random.default_rng(seed)
    roi_rows = []
    for roi_id, idx in obs.groupby("ROI", observed=True).groups.items():
        pos = obs.index.get_indexer(idx)
        ct = obs.iloc[pos]["cell_type"].astype(str).to_numpy()
        xy = xy_all[pos]
        is_apop = casp_vals[pos] >= casp_thresh
        is_mac = np.isin(ct, ["CD163 MP", "CD68 MP", "Macrophage"])
        is_m2d = ct == "CD163 MP"

        n_m2d = int(is_m2d.sum())
        n_other_mac = int(is_mac.sum() - n_m2d)
        if int(is_apop.sum()) < 5 or n_m2d < 5 or n_other_mac < 5:
            continue

        obs_nnd = float(np.median(cKDTree(xy[is_m2d]).query(xy[is_apop], k=1)[0]))
        mac_indices = np.where(is_mac)[0]
        null_nnds = np.empty(n_perm, dtype=float)
        for p_idx in range(n_perm):
            perm_m2d = rng.choice(mac_indices, size=n_m2d, replace=False)
            null_nnds[p_idx] = float(np.median(cKDTree(xy[perm_m2d]).query(xy[is_apop], k=1)[0]))

        roi_rows.append(
            {
                "ROI": str(roi_id),
                "Patient": str(obs.iloc[pos]["Patient"].iloc[0]),
                "observed_nnd": obs_nnd,
                "null_median_nnd": float(np.median(null_nnds)),
                "log2_obs_over_null": float(np.log2((obs_nnd + 1e-6) / (np.median(null_nnds) + 1e-6))),
            }
        )

    roi_df = pd.DataFrame(roi_rows)
    roi_df.to_csv(output_dir / "fig3b_imc_caspase3_nnd_per_roi.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Figure 3A-B macrophage receptor-coupled programme analyses.")
    parser.add_argument("--xenium-mac-h5ad", type=Path, default=Path("data/processed/xenium_macrophages_7sections.h5ad"))
    parser.add_argument("--gse181294-csv", type=Path, default=Path("data/processed/gse181294_donor_macrophage_summary.csv"))
    parser.add_argument("--imc-h5ad", type=Path, default=Path("data/processed/imc_qc.h5ad"))
    parser.add_argument("--output-dir", type=Path, default=Path("output/fig3_receptor_programmes"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.xenium_mac_h5ad.exists():
        mac_adata = ad.read_h5ad(args.xenium_mac_h5ad)
        net = build_noncircular_gene_network(set(mac_adata.var_names))
        act_df = run_ulm_activities(mac_adata, net)
        pooled = fit_hc3_section_slopes(mac_adata, act_df)
        pooled.to_csv(args.output_dir / "fig3a_xenium_receptor_ulm_pooled.csv", index=False)

    if args.gse181294_csv.exists():
        analyze_gse181294_donor_validation(args.gse181294_csv, args.output_dir)

    if args.imc_h5ad.exists():
        analyze_imc_caspase3_proximity(args.imc_h5ad, args.output_dir)

    print(f"Completed Figure 3A-B analyses -> {args.output_dir}")


if __name__ == "__main__":
    main()
