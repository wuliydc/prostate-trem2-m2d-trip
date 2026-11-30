#!/usr/bin/env python3
"""Preprocessing 03: Donor-level macrophage extraction for untreated human prostate scRNA-seq (GSE181294).

Dataset
-------
GSE181294 (untreated human localized prostate cancer, matched benign adjacent-normal prostate,
and healthy donor prostate): extracts myeloid/macrophage cells and aggregates donor/sample-level
log-normalized receptor and transcription-factor expression across samples with >= 20 macrophages
(5 healthy, 14 adjacent-normal, 18 tumour samples).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

HUMAN_RECEPTOR_TF_GENES: tuple[str, ...] = (
    "MERTK",
    "TREM2",
    "CD163",
    "MRC1",
    "NR1H3",
    "RXRA",
    "ABCA1",
    "ABCG1",
    "APOE",
    "RELA",
    "STAT3",
)
MIN_MACROPHAGES_PER_SAMPLE: int = 20


def process_gse181294(h5ad_path: Path, output_dir: Path) -> None:
    """Build donor-level macrophage expression summaries (>= 20 macrophages/sample) for GSE181294."""
    adata = ad.read_h5ad(h5ad_path)
    obs = adata.obs.copy()
    ct_col = next((c for c in ("cell_type", "celltype", "major_cell_type", "annotation") if c in obs.columns), None)
    if ct_col is None:
        raise KeyError("Could not find cell-type annotation column in GSE181294 AnnData.")

    mac_mask = obs[ct_col].astype(str).str.contains("Macrophage|Mac|Myeloid|Mono", case=False, regex=True)
    mac_adata = adata[mac_mask].copy()

    sample_col = next((c for c in ("sample_id", "sample", "orig.ident") if c in mac_adata.obs.columns), "sample_id")
    donor_col = next((c for c in ("patient_id", "donor", "patient") if c in mac_adata.obs.columns), sample_col)
    tissue_col = next((c for c in ("tissue_type", "condition", "group", "sample_type") if c in mac_adata.obs.columns), None)
    if tissue_col is None:
        raise KeyError("Could not find tissue-state column (healthy / adjacent-normal / tumour) in GSE181294.")

    X = mac_adata.X
    totals = np.asarray(X.sum(axis=1)).ravel().astype(float)
    if float(np.nanmax(X.data if sp.issparse(X) else X)) > 30.0:
        norm_X = sp.diags(np.where(totals > 0, 1e4 / totals, 0.0)) @ (X if sp.issparse(X) else sp.csr_matrix(X))
        norm_X = norm_X.tocsr()
        norm_X.data = np.log1p(norm_X.data)
    else:
        norm_X = X.tocsr() if sp.issparse(X) else sp.csr_matrix(X)

    var_lookup = {g: i for i, g in enumerate(mac_adata.var_names)}
    rows = []
    for sample_id, idx_series in mac_adata.obs.groupby(sample_col, observed=True).groups.items():
        pos = mac_adata.obs.index.get_indexer(idx_series)
        if len(pos) < MIN_MACROPHAGES_PER_SAMPLE:
            continue
        sub_obs = mac_adata.obs.iloc[pos]
        rec: dict[str, object] = {
            "sample_id": str(sample_id),
            "donor_id": str(sub_obs[donor_col].iloc[0]),
            "tissue_group": str(sub_obs[tissue_col].iloc[0]),
            "n_macrophages": int(len(pos)),
            "mean_log_umi": float(np.log1p(totals[pos]).mean()),
        }
        for gene in HUMAN_RECEPTOR_TF_GENES:
            if gene in var_lookup:
                vals = np.asarray(norm_X[pos, var_lookup[gene]].todense()).ravel().astype(float)
                rec[gene] = float(vals.mean())
        rows.append(rec)

    out_csv = output_dir / "gse181294_donor_macrophage_summary.csv"
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"Saved GSE181294 macrophage sample summary ({len(rows)} samples >= 20 macrophages) -> {out_csv}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess untreated human scRNA-seq cohort GSE181294.")
    parser.add_argument("--gse181294-h5ad", type=Path, default=Path("data/raw/GSE181294/gse181294_prostate.h5ad"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.gse181294_h5ad.exists():
        process_gse181294(args.gse181294_h5ad, args.output_dir)


if __name__ == "__main__":
    main()
