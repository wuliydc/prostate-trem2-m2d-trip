#!/usr/bin/env python3
"""Preprocessing 01: Quality control, normalization, and M2d signature scoring for GSE278936 Visium cohort.

Input
-----
Raw Space Ranger directories downloaded from NCBI GEO accession GSE278936
(52 GEO records; GSM8558024 fails minimum spot quality control, leaving 51 QC-passing
sections and 122,117 spots across BPH n=4, TRNA n=17, NEADT n=22, CRPC n=5, MET n=3).

Output
------
- `<output_dir>/visium_with_m2d.h5ad`: Combined QC-passing AnnData with normalized log1p
  expression, spatial coordinates (`obsm['spatial']`), and cell-type signature scores.
- `<output_dir>/m2d_by_sample.csv`: Per-section spot counts and M2d macrophage percentages.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp

M2D_SIGNATURE_6GENE: tuple[str, ...] = ("TREM2", "CD163", "SPP1", "TGFB1", "MRC1", "IL10")

CELLTYPE_SIGNATURES: dict[str, tuple[str, ...]] = {
    "M2d_score": M2D_SIGNATURE_6GENE,
    "Macrophage_score": ("CD68", "CSF1R", "C1QA", "APOE"),
    "CD8 T_score": ("CD8A", "CD8B"),
    "CD4 T_score": ("CD4", "IL7R", "CCR7"),
    "B cell_score": ("CD79A", "MS4A1", "CD19"),
    "Luminal PSMA+_score": ("FOLH1", "KLK3", "AR", "KRT8", "KRT18"),
    "Fibroblast_score": ("COL1A1", "COL1A2", "DCN", "ACTA2"),
}

MIN_GENES_PER_SPOT: int = 200
MAX_MITO_PCT: float = 20.0
MIN_SPOTS_PER_SECTION: int = 500
M2D_SCORE_THRESHOLD: float = 0.20
EXCLUDED_LOW_QUALITY_GSM: set[str] = {"GSM8558024"}


def parse_stage_from_sample_name(sample_name: str) -> str:
    """Extract clinical disease stage (BPH, TRNA, NEADT, CRPC, MET) from sample identifier."""
    match = re.search(r"(BPH|TRNA|NEADT|CRPC|MET)", sample_name.upper())
    if not match:
        raise ValueError(f"Could not infer disease stage from sample name: {sample_name}")
    return match.group(1)


def read_spaceranger_h5(h5_path: Path) -> tuple[sp.csr_matrix, list[str], list[str]]:
    """Load 10x Space Ranger filtered_feature_bc_matrix.h5 into CSR (spots x genes) format."""
    with h5py.File(h5_path, "r") as handle:
        grp = handle["matrix"]
        data = grp["data"][:]
        indices = grp["indices"][:]
        indptr = grp["indptr"][:]
        shape = tuple(grp["shape"][:])
        barcodes = [b.decode("utf-8") if isinstance(b, bytes) else str(b) for b in grp["barcodes"][:]]
        genes = [g.decode("utf-8") if isinstance(g, bytes) else str(g) for g in grp["features"]["name"][:]]
    mat = sp.csc_matrix((data, indices, indptr), shape=shape).T.tocsr()
    return mat, barcodes, genes


def load_tissue_positions(spatial_dir: Path, barcodes: list[str]) -> np.ndarray:
    """Read Visium spot pixel coordinates aligned to `barcodes`."""
    candidates = [
        spatial_dir / "tissue_positions.csv",
        spatial_dir / "tissue_positions_list.csv",
    ]
    pos_path = next((p for p in candidates if p.exists()), None)
    if pos_path is None:
        raise FileNotFoundError(f"No tissue_positions CSV found inside {spatial_dir}")

    first_line = pos_path.read_text(encoding="utf-8", errors="ignore").splitlines()[0]
    if "pxl_row_in_fullres" in first_line:
        df = pd.read_csv(pos_path)
        df = df.set_index("barcode")
        xy = df.loc[barcodes, ["pxl_col_in_fullres", "pxl_row_in_fullres"]].to_numpy(dtype=float)
    else:
        df = pd.read_csv(
            pos_path,
            header=None,
            names=["barcode", "in_tissue", "array_row", "array_col", "pxl_row", "pxl_col"],
        ).set_index("barcode")
        xy = df.loc[barcodes, ["pxl_col", "pxl_row"]].to_numpy(dtype=float)
    return xy


def deduplicate_genes(mat: sp.csr_matrix, genes: list[str]) -> tuple[sp.csr_matrix, list[str]]:
    """Retain the first occurrence of duplicate gene symbols."""
    seen: set[str] = set()
    keep_idx: list[int] = []
    unique_genes: list[str] = []
    for idx, g in enumerate(genes):
        if g not in seen:
            seen.add(g)
            keep_idx.append(idx)
            unique_genes.append(g)
    return mat[:, keep_idx].tocsr(), unique_genes


def normalize_log1p_csr(mat: sp.csr_matrix, target_sum: float = 1e4) -> sp.csr_matrix:
    """Library-size normalize counts to `target_sum` per spot and apply natural log1p."""
    totals = np.asarray(mat.sum(axis=1)).ravel().astype(float)
    scale = np.where(totals > 0, target_sum / totals, 0.0)
    normed = sp.diags(scale) @ mat
    normed = normed.tocsr()
    normed.data = np.log1p(normed.data)
    return normed


def compute_mean_signature(mat_log1p: sp.csr_matrix, gene_to_idx: dict[str, int], genes: tuple[str, ...]) -> np.ndarray:
    """Compute mean log1p-normalized expression across available signature genes."""
    cols = [gene_to_idx[g] for g in genes if g in gene_to_idx]
    if not cols:
        return np.zeros(mat_log1p.shape[0], dtype=float)
    sub = mat_log1p[:, cols]
    return np.asarray(sub.mean(axis=1)).ravel().astype(float)


def process_visium_cohort(raw_dir: Path, output_dir: Path) -> None:
    """Run spot/section QC, normalization, and signature scoring across GSE278936 sections."""
    output_dir.mkdir(parents=True, exist_ok=True)
    section_dirs = sorted([p for p in raw_dir.iterdir() if p.is_dir()])
    if not section_dirs:
        raise FileNotFoundError(f"No Space Ranger sample directories found in {raw_dir}")

    adatas: list[ad.AnnData] = []
    summary_rows: list[dict[str, object]] = []

    for sec_dir in section_dirs:
        sample_id = sec_dir.name
        if any(gsm in sample_id for gsm in EXCLUDED_LOW_QUALITY_GSM):
            continue

        h5_files = list(sec_dir.glob("*filtered_feature_bc_matrix.h5"))
        if not h5_files:
            continue
        mat, barcodes, genes = read_spaceranger_h5(h5_files[0])
        mat, genes = deduplicate_genes(mat, genes)
        xy = load_tissue_positions(sec_dir / "spatial", barcodes)

        n_genes = np.asarray((mat > 0).sum(axis=1)).ravel()
        mito_cols = [i for i, g in enumerate(genes) if g.upper().startswith("MT-")]
        total_counts = np.asarray(mat.sum(axis=1)).ravel().astype(float)
        if mito_cols:
            mito_counts = np.asarray(mat[:, mito_cols].sum(axis=1)).ravel().astype(float)
            mito_pct = np.where(total_counts > 0, 100.0 * mito_counts / total_counts, 0.0)
        else:
            mito_pct = np.zeros(len(barcodes), dtype=float)

        spot_keep = (n_genes >= MIN_GENES_PER_SPOT) & (mito_pct <= MAX_MITO_PCT)
        if int(spot_keep.sum()) < MIN_SPOTS_PER_SECTION:
            continue

        mat_qc = mat[spot_keep].tocsr()
        xy_qc = xy[spot_keep]
        bc_qc = [f"{sample_id}_{barcodes[i]}" for i in np.where(spot_keep)[0]]
        stage = parse_stage_from_sample_name(sample_id)

        mat_norm = normalize_log1p_csr(mat_qc, target_sum=1e4)
        gene_to_idx = {g: i for i, g in enumerate(genes)}

        obs = pd.DataFrame(
            {
                "sample_id": sample_id,
                "condition": stage,
                "n_genes": n_genes[spot_keep],
                "total_counts": total_counts[spot_keep],
                "pct_counts_mt": mito_pct[spot_keep],
            },
            index=bc_qc,
        )
        for sig_name, sig_genes in CELLTYPE_SIGNATURES.items():
            obs[sig_name] = compute_mean_signature(mat_norm, gene_to_idx, sig_genes)
        obs["is_M2d"] = obs["M2d_score"] > M2D_SCORE_THRESHOLD

        sec_adata = ad.AnnData(X=mat_norm, obs=obs, var=pd.DataFrame(index=genes))
        sec_adata.obsm["spatial"] = xy_qc
        adatas.append(sec_adata)

        summary_rows.append(
            {
                "sample_id": sample_id,
                "condition": stage,
                "n_spots": int(len(obs)),
                "n_m2d_spots": int(obs["is_M2d"].sum()),
                "m2d_percentage": float(100.0 * obs["is_M2d"].mean()),
                "mean_m2d_score": float(obs["M2d_score"].mean()),
            }
        )

    combined = ad.concat(adatas, join="inner", merge="same")
    combined.obs["sample_id"] = combined.obs["sample_id"].astype("category")
    combined.obs["condition"] = combined.obs["condition"].astype("category")

    h5ad_out = output_dir / "visium_with_m2d.h5ad"
    csv_out = output_dir / "m2d_by_sample.csv"
    combined.write_h5ad(h5ad_out)
    pd.DataFrame(summary_rows).to_csv(csv_out, index=False)
    print(f"Saved {len(adatas)} QC-passing sections ({combined.n_obs:,} spots) -> {h5ad_out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess GSE278936 Visium spatial transcriptomics cohort.")
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("data/raw/GSE278936"),
        help="Directory containing per-sample Space Ranger outputs from GSE278936.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/processed"),
        help="Output directory for visium_with_m2d.h5ad and m2d_by_sample.csv.",
    )
    args = parser.parse_args()
    process_visium_cohort(args.raw_dir, args.output_dir)


if __name__ == "__main__":
    main()
