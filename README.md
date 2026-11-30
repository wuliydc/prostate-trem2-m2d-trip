# Androgen Deprivation Therapy Paradoxically Reinforces a TREM2+ M2d Macrophage 'Wall' That Bars Cytotoxic T Cells from Prostate Tumours

Analysis pipelines, computational spatial algorithms (**TRIP** — *Topological–Reaction-diffusion–Immunophysics with optimal transport*), statistical validation scripts, and figure-rendering code accompanying the *Theranostics* manuscript:

> **Wu L, Wang H, Pan K, Liu Y, Xing N, Liu F, Zhou F, Yang F.**  
> *Androgen deprivation therapy paradoxically reinforces a TREM2+ M2d macrophage 'wall' that bars cytotoxic T cells from prostate tumours.*

---

## Repository Structure

```text
.
├── algorithm/
│   ├── __init__.py
│   └── trip/                                         # Reusable TRIP spatial-topological package
│       ├── __init__.py
│       ├── topology.py                               # Tumour Angular Coverage (TAC) & normalized Betti-1 (BCInorm)
│       ├── pde.py                                    # Inverse-distance continuum field & chemotactic drift index (chi/D)
│       ├── optimal_transport.py                      # Squared 2-Wasserstein (W2) stage-transition distance
│       └── pipeline.py                               # Cohort-level TRIP and optimal-transport runners
├── preprocessing/
│   ├── 01_visium_qc_and_m2d_scoring.py               # GSE278936 10x Visium QC (51 sections, 122,117 spots) & 6-gene M2d score
│   ├── 02_imc_qc_and_30marker_panel.py               # Dryad IMC (85 patients, 123 ROIs, 30 protein markers, arcsinh cofactor 5)
│   └── 03_scrna_macrophage_extraction.py             # GSE181294 untreated human scRNA-seq donor macrophage extraction
├── analysis/
│   ├── main_text/
│   │   ├── fig1_spatial_barrier_metrics.py           # Figure 1B-I: Peritumoral M2d enrichment, CD8+ distance & radial decay
│   │   ├── fig3_macrophage_receptor_programmes.py    # Figure 3A-B: Macrophage ULM regulons (MERTK/TREM2/CXCR4) & Caspase-3 NND
│   │   ├── fig3_efferocytosis_flow_cytometry.py      # Figure 3C-E: RAW 264.7 + CFSE TRAMP-C2 +/- UNC2025 FCS flow cytometry
│   │   ├── fig4_dual_checkpoint_exclusion.py         # Figure 4A-G, I: IMC spatial contact & CD8+ T + THP-1 M2 +/- anti-TREM2
│   │   ├── fig5_trip_visium_cohort.py                # Figure 5B-G: Cohort TRIP metrics (TAC, BCInorm, chi/D, W2)
│   │   ├── fig6_stage_heterogeneity_and_osdr.py      # Figure 6A-F: 2-segment BIC changepoint, NEADT stratification & OSDR space
│   │   └── fig7_clinical_cohorts_and_trem2_assays.py # Figure 7A-I: TCGA-PRAD, GSE46602 (GPL570), virtual KO & LNCaP apoptosis
│   └── supplementary/
│       ├── extended_data_ed2_to_ed4.py               # Extended Data Figures ED2-ED4 analyses
│       └── generate_supplementary_tables_s1_to_s5.py # Compiles Supplementary Tables S1A-S5 into CSV and Excel
├── figures/
│   ├── plot_style.py                                 # Shared publication style & colorblind-validated stage palette
│   ├── generate_main_figures.py                      # Renders quantitative panels for Main Figures 1 and 3-7 (PDF + 600 DPI PNG)
│   └── generate_extended_data_figures.py             # Renders Extended Data Figures ED2-ED4 (PDF + 600 DPI PNG)
├── tests/
│   ├── __init__.py
│   └── test_trip.py                                  # Deterministic synthetic geometry & analytical PDE unit tests for TRIP
├── CITATION.cff
├── LICENSE
├── README.md
└── requirements.txt
```

*Note:* Conceptual biological and methodological illustrations (**Figures 1A, 4H, and 5A**) are schematic diagrams rather than data-computed plots.

---

## Manuscript Correspondence

| Manuscript Element | Script | Key Quantitative Outputs |
|---|---|---|
| **Figure 1 (B–I)** | `analysis/main_text/fig1_spatial_barrier_metrics.py` | Per-section PSMA+ M2d density, CD8+ exclusion distance, paired `<=200 um` vs `>200 um` M2d enrichment, `25 um` radial exponential decay (`lambda`), cutoff sensitivity |
| **Figure 3 (A–B)** | `analysis/main_text/fig3_macrophage_receptor_programmes.py` | Non-circular `decoupler` ULM activity slopes (`HC3` depth/state-adjusted, inverse-variance pooled across 7 Xenium sections), `GSE181294` paired donor validation, IMC cleaved caspase-3 `NND` |
| **Figure 3 (C–E)** | `analysis/main_text/fig3_efferocytosis_flow_cytometry.py` | `F4/80+` macrophage gating and `CFSE+` apoptotic `TRAMP-C2` uptake +/- `2 uM UNC2025` (logit Welch *t*-test + Holm adjustment) |
| **Figure 4 (A–G, I)** | `analysis/main_text/fig4_dual_checkpoint_exclusion.py` | IMC `CD163+` peritumoral enrichment (`<=50 um`), `<=25 um` `CD163+`–`CD8+` contact permutation *z*-scores, Visium checkpoint correlations, `CD8+` + `THP-1 M2` +/- anti-TREM2 `.fcs` rescue |
| **Figure 5 (B–G)** | `analysis/main_text/fig5_trip_visium_cohort.py` | `TAC` (`8 x 45 deg` sectors), `BCInorm` (Vietoris–Rips `H1`), continuum `chi/D`, consecutive-stage `W2` optimal transport (`M2d` vs `CD8+ T`), composite `TRIP` coupling |
| **Figure 6 (A–F)** | `analysis/main_text/fig6_stage_heterogeneity_and_osdr.py` | Ordered 51-section `M2d%` trajectory, 2-segment `BIC` changepoint (`1,000` permutations), `Moran's I`, `NEADT` (`n=22`) 8-feature stratification, `MKI67+` coupling, descriptive `OSDR` state space |
| **Figure 7 (A–I)** | `analysis/main_text/fig7_clinical_cohorts_and_trem2_assays.py` | `TCGA-PRAD` (`n=492`) ROC AUC & 4-group `TREM2 x Gleason` survival (`Table S4B`), `GSE46602` (`n=36`, official `GPL570` probes), `TREM2+` vs `TREM2-` macrophage DE (`Table S3`), Bliss virtual `TREM2-KO` (`Table S2B`), `$SPILLOVER`-compensated `LNCaP` Annexin V / 7-AAD apoptosis |
| **Extended Data ED2–ED4** | `analysis/supplementary/extended_data_ed2_to_ed4.py` | Visium `M2d/CD8` ratio (`ED2`), `Clark–Evans R`, `AR(1)`, `CV` & `Delta_BIC` null (`ED3`), `TCGA-PRAD` clinicopathological stratification, published `Molgora et al. 2020` benchmark & 26-cancer `TCGA` waterfall (`ED4`) |
| **Supplementary Tables S1–S5** | `analysis/supplementary/generate_supplementary_tables_s1_to_s5.py` | Multi-sheet `Supplementary_Tables_S1_to_S5.xlsx` and individual CSV tables |

---

## Data Availability

No raw or patient-identifiable data are stored in this repository. Place downloaded public datasets and local assay manifests under `data/raw/` before running preprocessing:

1. **Human Prostate 10x Visium Cohort (`BPH, TRNA, NEADT, CRPC, MET`)**: NCBI GEO accession **GSE278936** (52 Space Ranger records; `GSM8558024` excluded by automated count QC, leaving 51 sections and 122,117 spots).
2. **Human Prostate Imaging Mass Cytometry (IMC)**: Dryad repository **doi:10.5061/dryad.tqjq2bwb3** (85 patients, 123 ROIs, 108,416 segmented cells profiled across 30 protein markers).
3. **Untreated Human Prostate scRNA-seq**: NCBI GEO accession **GSE181294** (healthy, matched benign adjacent-normal, and primary tumour tissue).
4. **Human Prostate 10x Xenium Prime 5K (Public Untreated Reference)**: 10x Genomics public human prostate FFPE dataset and **GSE345178**.
5. **Clinical Transcriptomic Cohorts**:
   - **TCGA-PRAD** (`n = 492`) and **TCGA PanCancer Atlas** (26 solid tumour cohorts) via GDC / cBioPortal.
   - **GSE46602** (`n = 36` primary radical prostatectomy tumours on Affymetrix Human Genome U133 Plus 2.0 `GPL570`: `TREM2 = 219725_at`, `CD163 = 203645_s_at`, `SPP1 = 209875_s_at`, `TGFB1 = 203085_s_at`, `MRC1 = 204438_at`, `VEGFA = 210512_s_at`).

---

## Installation & Quick Verification

Requires **Python >= 3.10**.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Run the deterministic unit test suite for the **TRIP** spatial-topological package (no external datasets required):

```bash
python -m unittest discover -s tests -v
```

---

## Reproducing the Full Analysis Pipeline

Once input datasets are placed under `data/raw/`:

```bash
# 1. Cohort quality control and signature scoring
python preprocessing/01_visium_qc_and_m2d_scoring.py
python preprocessing/02_imc_qc_and_30marker_panel.py
python preprocessing/03_scrna_macrophage_extraction.py

# 2. Main text statistical and spatial analyses (Figures 1 and 3-7)
python analysis/main_text/fig1_spatial_barrier_metrics.py
python analysis/main_text/fig3_macrophage_receptor_programmes.py
python analysis/main_text/fig3_efferocytosis_flow_cytometry.py
python analysis/main_text/fig4_dual_checkpoint_exclusion.py
python analysis/main_text/fig5_trip_visium_cohort.py
python analysis/main_text/fig6_stage_heterogeneity_and_osdr.py
python analysis/main_text/fig7_clinical_cohorts_and_trem2_assays.py

# 3. Extended Data analyses (ED2-ED4) and Supplementary Tables S1-S5
python analysis/supplementary/extended_data_ed2_to_ed4.py
python analysis/supplementary/generate_supplementary_tables_s1_to_s5.py

# 4. Vector PDF and 600 DPI PNG figure generation
python figures/generate_main_figures.py
python figures/generate_extended_data_figures.py
```

---

## License

Released under the [MIT License](LICENSE).
