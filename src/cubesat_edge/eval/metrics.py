"""Pixel-level, scene-level, and mission-tradeoff evaluation metrics for onboard cloud screening."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class ScenePrediction:
    """Per-scene ground truth and model prediction summary."""

    sample_id: str
    gt_cloud_frac: float
    pred_cloud_frac: float
    gt_thin_cloud_frac: float
    gt_shadow_frac: float
    mean_rgb_reflectance: float
    binary_tp: int
    binary_fp: int
    binary_fn: int
    binary_tn: int


def update_confusion_matrix(
    cm: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int = 4,
) -> np.ndarray:
    """Accumulate confusion matrix for classes 0..num_classes-1."""
    mask = (y_true >= 0) & (y_true < num_classes)
    bins = num_classes * y_true[mask].astype(np.int64) + y_pred[mask].astype(np.int64)
    cm += np.bincount(bins, minlength=num_classes * num_classes).reshape(num_classes, num_classes)
    return cm


def compute_multiclass_miou(cm: np.ndarray) -> dict[str, Any]:
    """Compute per-class IoU and mean IoU from a (C, C) confusion matrix."""
    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(axis=0).astype(np.float64) - tp
    fn = cm.sum(axis=1).astype(np.float64) - tp
    denom = tp + fp + fn
    per_class = np.where(denom > 0, tp / np.maximum(denom, 1.0), np.nan)
    names = ["clear", "thick_cloud", "thin_cloud", "cloud_shadow"]
    per_class_dict = {
        names[i]: (None if np.isnan(per_class[i]) else round(float(per_class[i]), 4))
        for i in range(min(len(names), len(per_class)))
    }
    valid = per_class[~np.isnan(per_class)]
    return {
        "miou_4class": round(float(np.mean(valid)), 4) if len(valid) > 0 else 0.0,
        "per_class_iou": per_class_dict,
    }


def compute_binary_cloud_metrics(
    tp: int, fp: int, fn: int, tn: int
) -> dict[str, float]:
    """Compute binary cloud (thick + thin) pixel segmentation metrics."""
    eps = 1e-9
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    f1 = 2.0 * precision * recall / (precision + recall + eps)
    iou = tp / (tp + fp + fn + eps)
    acc = (tp + tn) / (tp + fp + fn + tn + eps)
    return {
        "cloud_iou": round(float(iou), 4),
        "cloud_f1": round(float(f1), 4),
        "cloud_precision": round(float(precision), 4),
        "cloud_recall": round(float(recall), 4),
        "pixel_accuracy": round(float(acc), 4),
    }


def compute_scene_tradeoff_metrics(
    predictions: list[ScenePrediction],
    discard_threshold: float = 0.60,
    usable_gt_threshold: float = 0.35,
    scene_size_mb: float = 12.0,
) -> dict[str, float | int]:
    """Compute mission-level onboard screening trade-off metrics.

    Key definitions:
      - A scene is scientifically **usable** if `gt_cloud_frac <= usable_gt_threshold`.
      - A scene is **discarded onboard** if `pred_cloud_frac >= discard_threshold`.
      - **False Discard Rate (FDR)**: fraction of usable scenes mistakenly deleted onboard
        (the most critical failure mode because discarded orbital data is lost forever).
      - **False Retain Rate (FRR)**: fraction of unusable cloudy scenes mistakenly downlinked.
      - **Useful Goodput**: usable scenes downlinked per MB transmitted.
    """
    if not predictions:
        raise ValueError("predictions list must be non-empty")

    gt_arr = np.array([p.gt_cloud_frac for p in predictions], dtype=np.float64)
    pred_arr = np.array([p.pred_cloud_frac for p in predictions], dtype=np.float64)

    usable = gt_arr <= usable_gt_threshold
    unusable = ~usable
    discarded = pred_arr >= discard_threshold
    retained = ~discarded

    n_total = len(predictions)
    n_usable = int(np.sum(usable))
    n_unusable = int(np.sum(unusable))
    n_retained = int(np.sum(retained))
    n_discarded = int(np.sum(discarded))

    false_discards = int(np.sum(usable & discarded))
    false_retains = int(np.sum(unusable & retained))
    usable_retained = int(np.sum(usable & retained))

    fdr = (false_discards / n_usable) if n_usable > 0 else 0.0
    frr = (false_retains / n_unusable) if n_unusable > 0 else 0.0
    bw_saved_pct = 100.0 * (n_discarded / n_total)
    downlinked_mb = n_retained * scene_size_mb
    useful_goodput_per_100mb = (
        (usable_retained / downlinked_mb) * 100.0 if downlinked_mb > 0 else 0.0
    )
    mean_clear_retained = float(np.mean(1.0 - gt_arr[retained])) if n_retained > 0 else 0.0

    tp = sum(p.binary_tp for p in predictions)
    fp = sum(p.binary_fp for p in predictions)
    fn = sum(p.binary_fn for p in predictions)
    tn = sum(p.binary_tn for p in predictions)
    pix = compute_binary_cloud_metrics(tp, fp, fn, tn)

    return {
        "n_scenes": n_total,
        "n_usable_gt": n_usable,
        "n_retained": n_retained,
        "n_discarded": n_discarded,
        "usable_retained": usable_retained,
        "false_discards": false_discards,
        "false_retains": false_retains,
        "discard_threshold": round(float(discard_threshold), 3),
        "cloud_cover_mae": round(float(np.mean(np.abs(pred_arr - gt_arr))), 4),
        "cloud_cover_rmse": round(float(np.sqrt(np.mean((pred_arr - gt_arr) ** 2))), 4),
        "false_discard_rate": round(float(fdr), 4),
        "false_retain_rate": round(float(frr), 4),
        "bandwidth_saved_pct": round(float(bw_saved_pct), 2),
        "downlinked_mb": round(float(downlinked_mb), 2),
        "useful_goodput_per_100mb": round(float(useful_goodput_per_100mb), 4),
        "mean_clear_fraction_retained": round(mean_clear_retained, 4),
        **pix,
    }


def sweep_tradeoff_curve(
    predictions: list[ScenePrediction],
    thresholds: list[float] | None = None,
    usable_gt_threshold: float = 0.35,
    scene_size_mb: float = 12.0,
) -> list[dict[str, float | int]]:
    """Evaluate Pareto trade-off metrics across a sweep of onboard cloud discard thresholds."""
    if thresholds is None:
        thresholds = [0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90]
    return [
        compute_scene_tradeoff_metrics(
            predictions=predictions,
            discard_threshold=t,
            usable_gt_threshold=usable_gt_threshold,
            scene_size_mb=scene_size_mb,
        )
        for t in thresholds
    ]


def analyze_hard_cases(
    predictions: list[ScenePrediction],
    discard_threshold: float = 0.60,
    usable_gt_threshold: float = 0.35,
) -> dict[str, dict[str, float | int]]:
    """Break down performance on domain-specific hard slices where simple heuristics struggle."""
    slices: dict[str, list[ScenePrediction]] = {
        "thin_cloud_dominant": [p for p in predictions if p.gt_thin_cloud_frac >= 0.15],
        "bright_clear_surface": [
            p
            for p in predictions
            if p.gt_cloud_frac <= 0.25 and p.mean_rgb_reflectance >= 0.20
        ],
        "cloud_shadow_heavy": [p for p in predictions if p.gt_shadow_frac >= 0.15],
        "mixed_partly_cloudy": [
            p for p in predictions if 0.20 < p.gt_cloud_frac < 0.70
        ],
    }

    report: dict[str, dict[str, float | int]] = {}
    for name, subset in slices.items():
        if not subset:
            report[name] = {"n_scenes": 0}
            continue
        metrics = compute_scene_tradeoff_metrics(
            subset,
            discard_threshold=discard_threshold,
            usable_gt_threshold=usable_gt_threshold,
        )
        report[name] = {
            "n_scenes": metrics["n_scenes"],
            "cloud_iou": metrics["cloud_iou"],
            "cloud_f1": metrics["cloud_f1"],
            "cloud_cover_mae": metrics["cloud_cover_mae"],
            "false_discard_rate": metrics["false_discard_rate"],
            "false_retain_rate": metrics["false_retain_rate"],
        }
    return report
