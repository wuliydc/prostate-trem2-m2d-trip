#!/usr/bin/env python3
"""Preprocessing 02: Single-cell Imaging Mass Cytometry (IMC) QC, arcsinh scaling, and 30-marker annotation.

Input
-----
Single-cell IMC expression and spatial coordinate table from Dryad
(doi:10.5061/dryad.tqjq2bwb3; 85 patients, 123 ROIs, 108,416 cells, 30 protein markers).

Output
------
- `<output_dir>/imc_qc.h5ad`: Processed AnnData with arcsinh(x / 5) intensities, spatial
  coordinates, clinical stage mapping, and spatial-QC ROI indicator (79 patients, 107 ROIs).
- `<output_dir>/supp_table_s4a_imc_30marker_panel.csv`: Exact 30-marker antibody panel manifest.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

STAGE_MAP: dict[str, str] = {
    "2A": "BPH",
    "2B": "BPH",
    "2C": "BPH",
    "3A": "TRNA",
    "3B": "NEADT",
    "3C": "NEADT",
    "4A": "CRPC",
}

IMC_30_MARKER_PANEL: list[tuple[str, str]] = [
    ("SMA", "Myofibroblast / smooth muscle"),
    ("Vimentin", "Mesenchymal / stroma"),
    ("CD163", "M2d / scavenger macrophage"),
    ("Collagen_I", "Extracellular matrix / CAF"),
    ("CD11b", "Myeloid lineage"),
    ("CD45RA", "Naive lymphocyte"),
    ("CD45", "Pan-leukocyte"),
    ("FOXP3", "Regulatory T cell"),
    ("CD4", "Helper T cell"),
    ("E_cadherin", "Epithelial / luminal tumour"),
    ("CD68", "Pan-macrophage"),
    ("CD20", "B cell"),
    ("CD8a", "Cytotoxic T cell"),
    ("CD31", "Vascular endothelium"),
    ("Ki67", "Proliferation"),
    ("Granzyme_B", "Cytotoxic effector"),
    ("PD_1", "T-cell inhibitory receptor"),
    ("LAG_3", "T-cell inhibitory receptor"),
    ("CD3", "Pan-T cell"),
    ("VISTA", "Myeloid checkpoint"),
    ("PD_L1", "Immune checkpoint ligand"),
    ("HLA_DR", "Antigen presentation"),
    ("PSMA", "Luminal prostate tumour"),
    ("PanCK", "Epithelial / tumour"),
    ("Cleaved_Caspase3", "Apoptotic cell"),
    ("AR", "Androgen receptor"),
    ("CD11c", "Dendritic / myeloid cell"),
    ("CD206", "Mannose receptor / M2 macrophage"),
    ("H3", "Nuclear DNA / segmentation"),
    ("Ir191_193", "Nuclear intercalator"),
]

ARCSINH_COFACTOR: float = 5.0
MIN_TUMOR_CELLS_ROI: int = 10
MIN_IMMUNE_CELLS_ROI: int = 5


def export_marker_panel_table(marker_names: list[str], out_csv: Path) -> None:
    """Write Table S4A documenting the 30-marker IMC panel."""
    role_lookup = {m.lower().replace("-", "_"): role for m, role in IMC_30_MARKER_PANEL}
    rows = []
    for idx, marker in enumerate(marker_names, start=1):
        key = marker.lower().replace("-", "_").replace(" ", "_")
        rows.append(
            {
                "Channel_Order": idx,
                "Marker_Name": marker,
                "Functional_Category": role_lookup.get(key, "Single-cell IMC phenotyping panel"),
            }
        )
    pd.DataFrame(rows).to_csv(out_csv, index=False)


def process_imc_dataset(input_path: Path, output_dir: Path) -> None:
    """Apply arcsinh normalization, stage mapping, and spatial-QC annotation to the IMC cohort."""
    output_dir.mkdir(parents=True, exist_ok=True)
    if input_path.suffix == ".h5ad":
        adata = ad.read_h5ad(input_path)
        X_raw = np.asarray(adata.X, dtype=float)
        if float(np.nanmax(X_raw)) > 25.0:
            adata.X = np.arcsinh(X_raw / ARCSINH_COFACTOR)
    else:
        df = pd.read_csv(input_path)
        meta_cols = [c for c in ("Patient", "ROI", "Stage", "GG", "Grade", "cell_type", "x", "y") if c in df.columns]
        marker_cols = [c for c in df.columns if c not in meta_cols]
        if len(marker_cols) != 30:
            raise ValueError(f"Expected 30 protein markers in IMC matrix, found {len(marker_cols)}.")
        X_norm = np.arcsinh(df[marker_cols].to_numpy(dtype=float) / ARCSINH_COFACTOR)
        adata = ad.AnnData(X=X_norm, obs=df[meta_cols].copy(), var=pd.DataFrame(index=marker_cols))
        if {"x", "y"}.issubset(df.columns):
            adata.obsm["spatial"] = df[["x", "y"]].to_numpy(dtype=float)

    if adata.n_vars != 30:
        raise ValueError(f"Expected 30 IMC markers, found {adata.n_vars}.")

    if "Stage" in adata.obs.columns and "disease_stage" not in adata.obs.columns:
        adata.obs["disease_stage"] = adata.obs["Stage"].astype(str).map(STAGE_MAP).fillna("Other")

    roi_flags: dict[str, bool] = {}
    for roi_id, grp in adata.obs.groupby("ROI", observed=True):
        ct = grp["cell_type"].astype(str)
        n_tum = int(ct.str.contains("Tumor|Epithelial|PanCK|Luminal", case=False, regex=True).sum())
        n_m2d = int((ct == "CD163 MP").sum())
        n_cd8 = int((ct == "CD8 T").sum())
        roi_flags[str(roi_id)] = (n_tum >= MIN_TUMOR_CELLS_ROI) and ((n_m2d + n_cd8) >= MIN_IMMUNE_CELLS_ROI)

    adata.obs["passes_spatial_qc"] = adata.obs["ROI"].astype(str).map(roi_flags).fillna(False)

    out_h5ad = output_dir / "imc_qc.h5ad"
    out_panel = output_dir / "table_s4a_imc_30marker_panel.csv"
    adata.write_h5ad(out_h5ad)
    export_marker_panel_table(list(adata.var_names), out_panel)

    n_rois_total = adata.obs["ROI"].nunique()
    qc_obs = adata.obs[adata.obs["passes_spatial_qc"]]
    print(
        f"Saved IMC AnnData ({adata.n_obs:,} cells, {n_rois_total} total ROIs; "
        f"spatial-QC subset: {qc_obs['Patient'].nunique()} patients, {qc_obs['ROI'].nunique()} ROIs) -> {out_h5ad}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess single-cell IMC dataset (Dryad doi:10.5061/dryad.tqjq2bwb3).")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/raw/imc/imc_single_cell_table.csv"),
        help="Path to raw IMC single-cell CSV or h5ad.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/processed"),
        help="Directory for imc_qc.h5ad and table_s4a_imc_30marker_panel.csv.",
    )
    args = parser.parse_args()
    process_imc_dataset(args.input, args.output_dir)


if __name__ == "__main__":
    main()
