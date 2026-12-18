"""Anchor-efficient cross-modal bridging of frozen encoders (orthogonal Procrustes et al.)."""
from .maps import CCA, Procrustes, RandomRotation, Ridge, Shuffled, procrustes, random_orthogonal
from .metrics import anchor_efficiency, calibrated, linear_cka, mean_ci, mutual_knn, retrieval
from .preprocess import Reducer, l2_normalize
from .sweep import SweepConfig, efficiency_table, run_sweep, summarize

__all__ = [
    "CCA", "Procrustes", "RandomRotation", "Ridge", "Shuffled", "procrustes", "random_orthogonal",
    "anchor_efficiency", "calibrated", "linear_cka", "mean_ci", "mutual_knn", "retrieval",
    "Reducer", "l2_normalize", "SweepConfig", "efficiency_table", "run_sweep", "summarize",
]
