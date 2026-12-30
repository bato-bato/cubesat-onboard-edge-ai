"""Export trained 4-band model to ONNX, quantize (FP16/Dynamic/Static INT8), and evaluate accuracy."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from cubesat_edge.data.cloudsen12 import CloudSEN12L1CDataset
from cubesat_edge.edge.onnx_quant import (
    OnnxCloudPredictor,
    export_pytorch_to_onnx,
    quantize_onnx_variants,
)
from cubesat_edge.eval.metrics import (
    ScenePrediction,
    compute_multiclass_miou,
    compute_scene_tradeoff_metrics,
    update_confusion_matrix,
)
from cubesat_edge.models.tiny_unet import build_model


def evaluate_onnx_variant(
    onnx_path: Path,
    dataset: CloudSEN12L1CDataset,
    discard_threshold: float = 0.60,
    usable_gt_threshold: float = 0.35,
) -> dict[str, Any]:
    predictor = OnnxCloudPredictor(onnx_path, num_threads=1)
    cm = np.zeros((4, 4), dtype=np.int64)
    preds: list[ScenePrediction] = []

    for idx in range(len(dataset)):
        x_t, y_t = dataset[idx]
        img = x_t.numpy()
        gt_4c = y_t.numpy().astype(np.uint8)
        meta = dataset.get_metadata(idx)

        pred_4c = predictor.predict_4class_mask(img)
        update_confusion_matrix(cm, gt_4c, pred_4c, num_classes=4)

        gt_bin = ((gt_4c == 1) | (gt_4c == 2)).astype(np.uint8)
        pred_bin = ((pred_4c == 1) | (pred_4c == 2)).astype(np.uint8)
        preds.append(
            ScenePrediction(
                sample_id=str(meta["sample_id"]),
                gt_cloud_frac=float(np.mean(gt_bin)),
                pred_cloud_frac=float(np.mean(pred_bin)),
                gt_thin_cloud_frac=float(np.mean(gt_4c == 2)),
                gt_shadow_frac=float(np.mean(gt_4c == 3)),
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
    summary.update(compute_multiclass_miou(cm))
    summary["model_size_mb"] = round(onnx_path.stat().st_size / (1024.0 * 1024.0), 3)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Export and quantize 4-band model to ONNX.")
    parser.add_argument("--ckpt", type=str, default="checkpoints/mobilenetv2_lite_unet_best.pt")
    parser.add_argument("--data-dir", type=str, default="data/cloudsen12_l1c_4band")
    parser.add_argument("--onnx-dir", type=str, default="artifacts/onnx")
    parser.add_argument("--out-json", type=str, default="reports/quantization_eval.json")
    args = parser.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    model = build_model(
        arch=str(ckpt["arch"]),
        in_channels=int(ckpt["in_channels"]),
        num_classes=int(ckpt["num_classes"]),
        pretrained=False,
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    onnx_dir = Path(args.onnx_dir)
    fp32_path = onnx_dir / "mobilenetv2_lite_unet_fp32.onnx"
    parity = export_pytorch_to_onnx(model, fp32_path)
    print("ONNX FP32 Export & Parity:", json.dumps(parity))

    data_dir = Path(args.data_dir)
    val_ds = CloudSEN12L1CDataset(data_dir, split="val")
    test_ds = CloudSEN12L1CDataset(data_dir, split="test")
    vn_ds = CloudSEN12L1CDataset(data_dir, split="vietnam_replay")

    calib_patches = [val_ds[i][0].numpy() for i in range(len(val_ds))]
    variants = quantize_onnx_variants(fp32_path, calib_patches, onnx_dir)

    report: dict[str, Any] = {
        "export_parity": parity,
        "calibration_samples": len(calib_patches),
        "variants_test_clean": {},
        "variants_vietnam_holdout": {},
    }

    fp32_iou = None
    fp32_fdr = None
    for name, path in variants.items():
        test_metrics = evaluate_onnx_variant(path, test_ds)
        vn_metrics = evaluate_onnx_variant(path, vn_ds)
        if name == "fp32":
            fp32_iou = float(test_metrics["cloud_iou"])
            fp32_fdr = float(test_metrics["false_discard_rate"])
        test_metrics["cloud_iou_delta_vs_fp32"] = round(float(test_metrics["cloud_iou"]) - (fp32_iou or 0.0), 4)
        test_metrics["fdr_delta_vs_fp32"] = round(float(test_metrics["false_discard_rate"]) - (fp32_fdr or 0.0), 4)
        report["variants_test_clean"][name] = test_metrics
        report["variants_vietnam_holdout"][name] = vn_metrics
        print(
            f"  [{name:12s}] size={test_metrics['model_size_mb']:.3f} MB | "
            f"test_cloud_iou={test_metrics['cloud_iou']:.4f} (delta={test_metrics['cloud_iou_delta_vs_fp32']:+.4f}) | "
            f"test_fdr={test_metrics['false_discard_rate']:.4f} | "
            f"vn_cloud_iou={vn_metrics['cloud_iou']:.4f} | vn_fdr={vn_metrics['false_discard_rate']:.4f}"
        )

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved quantization accuracy report to {out_p}")


if __name__ == "__main__":
    main()
