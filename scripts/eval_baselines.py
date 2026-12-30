"""Evaluate No-Filter and calibrated RGB-NIR Heuristic baselines on CloudSEN12+ L1C."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from cubesat_edge.data.cloudsen12 import CloudSEN12L1CDataset
from cubesat_edge.data.degradation import DEGRADATION_PRESETS, CubeSatDegradation
from cubesat_edge.eval.metrics import (
    ScenePrediction,
    analyze_hard_cases,
    compute_scene_tradeoff_metrics,
    sweep_tradeoff_curve,
)
from cubesat_edge.models.baselines import NoFilterBaseline, RGBNIRHeuristicDetector


def evaluate_detector_on_split(
    detector: Any,
    dataset: CloudSEN12L1CDataset,
    discard_threshold: float = 0.60,
    usable_gt_threshold: float = 0.35,
) -> dict[str, Any]:
    """Run a binary detector across a split and return metrics, curve, hard cases & timing."""
    preds: list[ScenePrediction] = []
    latencies_ms: list[float] = []

    for idx in range(len(dataset)):
        x_t, y_t = dataset[idx]
        img = x_t.numpy()
        mask = y_t.numpy()
        gt_bin = ((mask == 1) | (mask == 2)).astype(np.uint8)
        meta = dataset.get_metadata(idx)

        t0 = time.perf_counter()
        pred_bin = detector.predict_mask(img)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        preds.append(
            ScenePrediction(
                sample_id=str(meta["sample_id"]),
                gt_cloud_frac=float(np.mean(gt_bin)),
                pred_cloud_frac=float(np.mean(pred_bin)),
                gt_thin_cloud_frac=float(np.mean(mask == 2)),
                gt_shadow_frac=float(np.mean(mask == 3)),
                mean_rgb_reflectance=float(np.mean(img[:3])),
                binary_tp=int(np.sum((pred_bin == 1) & (gt_bin == 1))),
                binary_fp=int(np.sum((pred_bin == 1) & (gt_bin == 0))),
                binary_fn=int(np.sum((pred_bin == 0) & (gt_bin == 1))),
                binary_tn=int(np.sum((pred_bin == 0) & (gt_bin == 0))),
            )
        )

    summary = compute_scene_tradeoff_metrics(
        preds,
        discard_threshold=discard_threshold,
        usable_gt_threshold=usable_gt_threshold,
    )
    summary["latency_p50_ms"] = round(float(np.percentile(latencies_ms, 50)), 3)
    summary["latency_p95_ms"] = round(float(np.percentile(latencies_ms, 95)), 3)

    return {
        "summary": summary,
        "tradeoff_curve": sweep_tradeoff_curve(preds, usable_gt_threshold=usable_gt_threshold),
        "hard_cases": analyze_hard_cases(
            preds,
            discard_threshold=discard_threshold,
            usable_gt_threshold=usable_gt_threshold,
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate and evaluate baselines on CloudSEN12+ L1C.")
    parser.add_argument("--data-dir", type=str, default="data/cloudsen12_l1c_4band")
    parser.add_argument("--out-json", type=str, default="reports/baseline_eval.json")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    val_ds = CloudSEN12L1CDataset(data_dir, split="val")
    val_imgs = [val_ds[i][0].numpy() for i in range(len(val_ds))]
    val_gt = [((val_ds[i][1].numpy() == 1) | (val_ds[i][1].numpy() == 2)).astype(np.uint8) for i in range(len(val_ds))]

    heuristic, cal_info = RGBNIRHeuristicDetector.calibrate(val_imgs, val_gt)
    no_filter = NoFilterBaseline()

    results: dict[str, Any] = {
        "heuristic_calibration": cal_info,
        "test_clean": {
            "no_filter": evaluate_detector_on_split(no_filter, CloudSEN12L1CDataset(data_dir, split="test")),
            "rgb_nir_heuristic": evaluate_detector_on_split(heuristic, CloudSEN12L1CDataset(data_dir, split="test")),
        },
        "test_degradation_sweep": {},
    }

    for preset_name in ("clean", "mild", "moderate", "severe"):
        deg = CubeSatDegradation(DEGRADATION_PRESETS[preset_name])
        ds_deg = CloudSEN12L1CDataset(data_dir, split="test", degradation=deg)
        eval_res = evaluate_detector_on_split(heuristic, ds_deg)
        results["test_degradation_sweep"][preset_name] = eval_res["summary"]

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    print("Heuristic Calibration:", json.dumps(cal_info))
    print("No Filter (test clean):", json.dumps(results["test_clean"]["no_filter"]["summary"]))
    print("Heuristic (test clean):", json.dumps(results["test_clean"]["rgb_nir_heuristic"]["summary"]))
    print("Heuristic Hard Cases:", json.dumps(results["test_clean"]["rgb_nir_heuristic"]["hard_cases"], indent=2))


if __name__ == "__main__":
    main()
