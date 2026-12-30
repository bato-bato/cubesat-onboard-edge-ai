"""Unit tests for RGB-NIR heuristic baseline and mission trade-off metrics."""

from __future__ import annotations

import time

import numpy as np
import pytest

from cubesat_edge.eval.metrics import (
    ScenePrediction,
    analyze_hard_cases,
    compute_multiclass_miou,
    compute_scene_tradeoff_metrics,
    sweep_tradeoff_curve,
    update_confusion_matrix,
)
from cubesat_edge.models.baselines import (
    HeuristicParams,
    NoFilterBaseline,
    RGBNIRHeuristicDetector,
)


def test_heuristic_distinguishes_bright_cloud_from_vegetation_and_runs_fast() -> None:
    det = RGBNIRHeuristicDetector(HeuristicParams())

    # Synthetic 256x256: left half bright white cloud, right half dark green vegetation
    img = np.zeros((4, 256, 256), dtype=np.float32)
    # Bright white cloud (high B,G,R,NIR; low whiteness deviation; low NDVI)
    img[:, :, :128] = 0.65
    # Vegetation (low B,R; slightly higher G; high NIR -> high NDVI)
    img[0, :, 128:] = 0.08
    img[1, :, 128:] = 0.12
    img[2, :, 128:] = 0.07
    img[3, :, 128:] = 0.45

    t0 = time.perf_counter()
    pred = det.predict_mask(img)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert pred.shape == (256, 256)
    assert pred[:, :128].mean() == pytest.approx(1.0)
    assert pred[:, 128:].mean() == pytest.approx(0.0)
    assert elapsed_ms < 50.0  # fast CPU heuristic


def test_no_filter_baseline_always_retains() -> None:
    nf = NoFilterBaseline()
    img = np.ones((4, 32, 32), dtype=np.float32) * 0.9
    assert nf.predict_cloud_fraction(img) == 0.0
    assert nf.predict_mask(img).sum() == 0


def test_tradeoff_metrics_and_fdr_exactness() -> None:
    preds = [
        # Usable (gt=0.10), retained (pred=0.15) -> true retain
        ScenePrediction("s1", 0.10, 0.15, 0.05, 0.0, 0.15, 10, 5, 0, 85),
        # Usable (gt=0.20), mistakenly discarded (pred=0.70) -> FALSE DISCARD!
        ScenePrediction("s2", 0.20, 0.70, 0.05, 0.0, 0.35, 20, 50, 0, 30),
        # Unusable (gt=0.80), discarded (pred=0.85) -> true discard
        ScenePrediction("s3", 0.80, 0.85, 0.10, 0.0, 0.65, 80, 5, 0, 15),
        # Unusable (gt=0.75), mistakenly retained (pred=0.40) -> FALSE RETAIN!
        ScenePrediction("s4", 0.75, 0.40, 0.30, 0.0, 0.25, 40, 0, 35, 25),
    ]
    m = compute_scene_tradeoff_metrics(preds, discard_threshold=0.60, usable_gt_threshold=0.35)
    assert m["n_usable_gt"] == 2
    assert m["false_discards"] == 1
    assert m["false_discard_rate"] == pytest.approx(0.5)
    assert m["false_retains"] == 1
    assert m["false_retain_rate"] == pytest.approx(0.5)
    assert m["bandwidth_saved_pct"] == pytest.approx(50.0)

    curve = sweep_tradeoff_curve(preds, thresholds=[0.30, 0.60, 0.90])
    # As discard threshold rises, fewer scenes are discarded -> FDR is monotonically non-increasing
    assert curve[0]["false_discard_rate"] >= curve[1]["false_discard_rate"] >= curve[2]["false_discard_rate"]

    hard = analyze_hard_cases(preds)
    assert hard["thin_cloud_dominant"]["n_scenes"] == 1
    assert hard["bright_clear_surface"]["n_scenes"] == 1


def test_multiclass_miou_computation() -> None:
    cm = np.zeros((4, 4), dtype=np.int64)
    y_true = np.array([0, 1, 2, 3])
    y_pred = np.array([0, 1, 2, 3])
    update_confusion_matrix(cm, y_true, y_pred)
    res = compute_multiclass_miou(cm)
    assert res["miou_4class"] == pytest.approx(1.0)
