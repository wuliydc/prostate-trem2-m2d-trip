"""Shared publication-grade Matplotlib styling and CVD-validated color tokens.

Design Principles
-----------------
- Colorblind-validated 5-stage categorical palette (`STAGE_PALETTE`) verified for protan,
  deutan, and tritan separation on a light surface (`#fcfcfb` / `#ffffff`).
- Editable TrueType fonts in PDF/SVG exports (`pdf.fonttype = 42`), 600 DPI raster export.
- Strict single-y-axis subplots, recessive axes/gridlines, neutral ink text tokens, and
  white surface rings around overlapping scatter points.
"""

from __future__ import annotations

from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

INK_PRIMARY: str = "#0b0b0b"
INK_SECONDARY: str = "#52514e"
GRID_STROKE: str = "#e5e4e0"
SURFACE_LIGHT: str = "#ffffff"

CATEGORICAL_SLOTS: tuple[str, ...] = (
    "#2a78d6",  # Slot 1: blue
    "#eb6834",  # Slot 2: orange
    "#1baf7a",  # Slot 3: aqua
    "#eda100",  # Slot 4: amber
    "#e87ba4",  # Slot 5: magenta
    "#008300",  # Slot 6: green
    "#6250d6",  # Slot 7: violet
    "#e34948",  # Slot 8: red
)

STAGE_ORDER_5: tuple[str, ...] = ("BPH", "TRNA", "NEADT", "CRPC", "MET")
STAGE_ORDER_4: tuple[str, ...] = ("BPH", "TRNA", "NEADT", "CRPC")

STAGE_PALETTE: dict[str, str] = {
    "BPH": CATEGORICAL_SLOTS[0],
    "TRNA": CATEGORICAL_SLOTS[2],
    "NEADT": CATEGORICAL_SLOTS[1],
    "CRPC": CATEGORICAL_SLOTS[3],
    "MET": CATEGORICAL_SLOTS[4],
}


def apply_publication_style() -> None:
    """Configure Matplotlib rcParams for Theranostics vector PDF and 600 DPI PNG figures."""
    mpl.rcParams.update(
        {
            "figure.facecolor": SURFACE_LIGHT,
            "axes.facecolor": SURFACE_LIGHT,
            "axes.edgecolor": INK_SECONDARY,
            "axes.linewidth": 0.8,
            "axes.labelsize": 8.5,
            "axes.titlesize": 9.0,
            "axes.titleweight": "bold",
            "axes.labelcolor": INK_PRIMARY,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": INK_SECONDARY,
            "ytick.color": INK_SECONDARY,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 7.5,
            "legend.frameon": False,
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 600,
            "savefig.bbox": "tight",
        }
    )


def style_axis(ax: plt.Axes, panel_letter: str | None = None, grid_axis: str = "y") -> None:
    """Apply recessive gridlines and optional bold panel letter annotation."""
    if grid_axis in {"x", "y", "both"}:
        ax.grid(True, axis=grid_axis, color=GRID_STROKE, linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    if panel_letter:
        ax.text(
            -0.14,
            1.06,
            panel_letter,
            transform=ax.transAxes,
            fontsize=11.0,
            fontweight="bold",
            color=INK_PRIMARY,
            va="bottom",
            ha="left",
        )


def plot_stage_box_strip(
    ax: plt.Axes,
    df: pd.DataFrame,
    value_col: str,
    ylabel: str,
    stages: tuple[str, ...] = STAGE_ORDER_5,
    seed: int = 42,
) -> None:
    """Draw median/IQR boxplots overlaid with jittered section points ringed in white."""
    rng = np.random.default_rng(seed)
    present_stages = [s for s in stages if s in set(df["condition"])]
    positions = np.arange(len(present_stages))

    for pos, st in zip(positions, present_stages):
        vals = df.loc[df["condition"] == st, value_col].dropna().to_numpy(dtype=float)
        if len(vals) == 0:
            continue
        color = STAGE_PALETTE.get(st, CATEGORICAL_SLOTS[0])
        bp = ax.boxplot(
            [vals],
            positions=[pos],
            widths=0.48,
            patch_artist=True,
            showfliers=False,
            zorder=2,
        )
        for patch in bp["boxes"]:
            patch.set_facecolor(color)
            patch.set_alpha(0.28)
            patch.set_edgecolor(color)
            patch.set_linewidth(1.0)
        for elem in ("whiskers", "caps", "medians"):
            for line in bp[elem]:
                line.set_color(INK_PRIMARY if elem == "medians" else color)
                line.set_linewidth(1.3 if elem == "medians" else 0.9)

        jitter = rng.uniform(-0.14, 0.14, size=len(vals))
        ax.scatter(
            np.full(len(vals), pos) + jitter,
            vals,
            s=26,
            facecolor=color,
            edgecolor=SURFACE_LIGHT,
            linewidth=0.8,
            zorder=3,
        )

    ax.set_xticks(positions)
    ax.set_xticklabels(present_stages)
    ax.set_ylabel(ylabel)


def plot_paired_slope(
    ax: plt.Axes,
    df: pd.DataFrame,
    id_col: str,
    cond_col: str,
    val_col: str,
    cond_pair: tuple[str, str],
    labels: tuple[str, str],
    ylabel: str,
) -> None:
    """Draw paired patient or section trajectories between two conditions."""
    piv = df.pivot_table(index=id_col, columns=cond_col, values=val_col)
    if cond_pair[0] not in piv.columns or cond_pair[1] not in piv.columns:
        return
    sub = piv[[cond_pair[0], cond_pair[1]]].dropna()
    for _, row in sub.iterrows():
        ax.plot([0, 1], [row[cond_pair[0]], row[cond_pair[1]]], color="#b5b4ae", linewidth=0.9, zorder=1)
    ax.scatter(
        np.zeros(len(sub)),
        sub[cond_pair[0]],
        s=32,
        facecolor=CATEGORICAL_SLOTS[0],
        edgecolor=SURFACE_LIGHT,
        linewidth=0.9,
        zorder=3,
    )
    ax.scatter(
        np.ones(len(sub)),
        sub[cond_pair[1]],
        s=32,
        facecolor=CATEGORICAL_SLOTS[1],
        edgecolor=SURFACE_LIGHT,
        linewidth=0.9,
        zorder=3,
    )
    ax.set_xticks([0, 1])
    ax.set_xticklabels(list(labels))
    ax.set_xlim(-0.35, 1.35)
    ax.set_ylabel(ylabel)


def save_dual_format(fig: plt.Figure, out_stem: Path) -> None:
    """Export figure in both vector PDF and 600 DPI PNG formats and close figure."""
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_stem.with_suffix(".pdf"), format="pdf")
    fig.savefig(out_stem.with_suffix(".png"), format="png", dpi=600)
    plt.close(fig)
