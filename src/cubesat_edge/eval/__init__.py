"""Evaluation metrics, Pareto trade-off sweeps, and hard-case slice diagnostics."""

from cubesat_edge.eval.metrics import (
    ScenePrediction,
    analyze_hard_cases,
    compute_binary_cloud_metrics,
    compute_multiclass_miou,
    compute_scene_tradeoff_metrics,
    sweep_tradeoff_curve,
)

__all__ = [
    "ScenePrediction",
    "analyze_hard_cases",
    "compute_binary_cloud_metrics",
    "compute_multiclass_miou",
    "compute_scene_tradeoff_metrics",
    "sweep_tradeoff_curve",
]
