"""Topological–Reaction-diffusion–Immunophysics (TRIP) spatial framework."""

from .optimal_transport import compute_weighted_w2
from .pde import estimate_chi_over_d, score_to_grid_field
from .pipeline import STAGE_ORDER, run_cohort_ot_transitions, run_section_trip_metrics
from .topology import compute_bci_norm, compute_tac

__all__ = [
    "STAGE_ORDER",
    "compute_tac",
    "compute_bci_norm",
    "score_to_grid_field",
    "estimate_chi_over_d",
    "compute_weighted_w2",
    "run_section_trip_metrics",
    "run_cohort_ot_transitions",
]
