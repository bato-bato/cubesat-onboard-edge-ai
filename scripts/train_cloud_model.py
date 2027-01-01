"""Train and thoroughly evaluate the lightweight 4-band L1C cloud screening model."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

from cubesat_edge.data.cloudsen12 import CloudSEN12L1CDataset
from cubesat_edge.data.degradation import DEGRADATION_PRESETS, CubeSatDegradation
from cubesat_edge.eval.metrics import (
    ScenePrediction,
    analyze_hard_cases,
    compute_multiclass_miou,
    compute_scene_tradeoff_metrics,
    sweep_tradeoff_curve,
    update_confusion_matrix,
)
from cubesat_edge.models.baselines import HeuristicParams, RGBNIRHeuristicDetector
from cubesat_edge.models.profiler import profile_model_complexity
from cubesat_edge.models.tiny_unet import build_model

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class CombinedCEDiceLoss(nn.Module):
    """Weighted Cross-Entropy + Multi-class Soft Dice Loss."""

    def __init__(self, class_weights: list[float], dice_weight: float = 0.5) -> None:
        super().__init__()
        self.register_buffer("weights", torch.tensor(class_weights, dtype=torch.float32))
        self.dice_weight = dice_weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(logits, targets, weight=self.weights)
        probs = torch.softmax(logits, dim=1)
        one_hot = F.one_hot(targets, num_classes=logits.shape[1]).permute(0, 3, 1, 2).float()
        dims = (0, 2, 3)
        inter = (probs * one_hot).sum(dim=dims)
        denom = probs.sum(dim=dims) + one_hot.sum(dim=dims) + 1e-6
        dice_loss = 1.0 - ((2.0 * inter + 1e-6) / denom).mean()
        return (1.0 - self.dice_weight) * ce + self.dice_weight * dice_loss


def _gaussian_psf_blur_gpu(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable depthwise Gaussian PSF blur on (N, C, H, W) tensor."""
    if sigma <= 0.0:
        return x
    radius = max(1, int(round(2.5 * sigma)))
    coords = torch.arange(-radius, radius + 1, device=x.device, dtype=x.dtype)
    kernel_1d = torch.exp(-0.5 * (coords / sigma) ** 2)
    kernel_1d = kernel_1d / kernel_1d.sum()
    c = x.shape[1]
    k_x = kernel_1d.view(1, 1, 1, -1).expand(c, 1, 1, -1)
    k_y = kernel_1d.view(1, 1, -1, 1).expand(c, 1, -1, 1)
    x_pad = F.pad(x, (radius, radius, 0, 0), mode="reflect")
    x_blur = F.conv2d(x_pad, k_x, groups=c)
    x_pad = F.pad(x_blur, (0, 0, radius, radius), mode="reflect")
    return F.conv2d(x_pad, k_y, groups=c)


def apply_batch_sensor_aug_gpu(x: torch.Tensor, prob: float) -> torch.Tensor:
    """Fast vectorized GPU approximation of CubeSat sensor perturbations during training.

    Simulates optical PSF Gaussian blur, GSD downgrade, gain drift, and shot/readout noise
    without CPU bottlenecks. Evaluation still uses the exact deterministic `CubeSatDegradation`.
    """
    if prob <= 0.0:
        return x
    b, c, h, w = x.shape
    out = x.clone()
    apply_mask = torch.rand(b, device=x.device) < prob
    if not apply_mask.any():
        return out

    idx = apply_mask.nonzero(as_tuple=False).squeeze(1)
    sub = out[idx]
    # 1. Randomized optical PSF blur matching mild-to-severe presets (sigma in [0.6, 1.6])
    sigma = float(torch.empty(1).uniform_(0.6, 1.6).item())
    sub = _gaussian_psf_blur_gpu(sub, sigma=sigma)
    # 2. GSD blur via randomized downsample -> upsample (1.5x to 2.5x)
    ds_factor = float(torch.empty(1).uniform_(1.5, 2.5).item())
    low_h = max(8, int(round(h / ds_factor)))
    low_w = max(8, int(round(w / ds_factor)))
    low = F.interpolate(sub, size=(low_h, low_w), mode="bilinear", align_corners=False)
    sub = F.interpolate(low, size=(h, w), mode="bilinear", align_corners=False)
    # 3. Per-channel gain drift (+-8%)
    gains = 1.0 + (torch.rand(sub.shape[0], c, 1, 1, device=x.device) * 2.0 - 1.0) * 0.08
    sub = sub * gains
    # 4. Photon shot + readout noise
    shot_std = 0.015 * torch.sqrt(sub.clamp(min=0.0, max=1.5))
    sub = sub + torch.randn_like(sub) * shot_std + torch.randn_like(sub) * 0.008
    out[idx] = sub.clamp(0.0, 1.5)
    return out


@torch.no_grad()
def evaluate_pytorch_model(
    model: nn.Module,
    dataset: CloudSEN12L1CDataset,
    device: torch.device,
    discard_threshold: float = 0.60,
    usable_gt_threshold: float = 0.35,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Evaluate 4-class segmentation & mission trade-off metrics on a split."""
    model.eval()
    cm = np.zeros((4, 4), dtype=np.int64)
    preds: list[ScenePrediction] = []
    vis_records: list[dict[str, Any]] = []

    for idx in range(len(dataset)):
        x_t, y_t = dataset[idx]
        meta = dataset.get_metadata(idx)
        logits = model(x_t.unsqueeze(0).to(device))
        pred_4c = logits.argmax(dim=1).squeeze(0).cpu().numpy().astype(np.uint8)
        gt_4c = y_t.numpy().astype(np.uint8)
        update_confusion_matrix(cm, gt_4c, pred_4c, num_classes=4)

        gt_bin = ((gt_4c == 1) | (gt_4c == 2)).astype(np.uint8)
        pred_bin = ((pred_4c == 1) | (pred_4c == 2)).astype(np.uint8)
        img_np = x_t.numpy()

        sp = ScenePrediction(
            sample_id=str(meta["sample_id"]),
            gt_cloud_frac=float(np.mean(gt_bin)),
            pred_cloud_frac=float(np.mean(pred_bin)),
            gt_thin_cloud_frac=float(np.mean(gt_4c == 2)),
            gt_shadow_frac=float(np.mean(gt_4c == 3)),
            mean_rgb_reflectance=float(np.mean(img_np[:3])),
            binary_tp=int(np.sum((pred_bin == 1) & (gt_bin == 1))),
            binary_fp=int(np.sum((pred_bin == 1) & (gt_bin == 0))),
            binary_fn=int(np.sum((pred_bin == 0) & (gt_bin == 1))),
            binary_tn=int(np.sum((pred_bin == 0) & (gt_bin == 0))),
        )
        preds.append(sp)
        vis_records.append(
            {
                "idx": idx,
                "sample_id": sp.sample_id,
                "img": img_np,
                "gt_bin": gt_bin,
                "pred_bin": pred_bin,
                "gt_cloud_frac": sp.gt_cloud_frac,
                "pred_cloud_frac": sp.pred_cloud_frac,
                "gt_thin_cloud_frac": sp.gt_thin_cloud_frac,
                "mean_rgb": sp.mean_rgb_reflectance,
            }
        )

    miou_res = compute_multiclass_miou(cm)
    summary = compute_scene_tradeoff_metrics(
        preds,
        discard_threshold=discard_threshold,
        usable_gt_threshold=usable_gt_threshold,
    )
    summary.update(miou_res)
    return (
        {
            "summary": summary,
            "tradeoff_curve": sweep_tradeoff_curve(preds, usable_gt_threshold=usable_gt_threshold),
            "hard_cases": analyze_hard_cases(
                preds,
                discard_threshold=discard_threshold,
                usable_gt_threshold=usable_gt_threshold,
            ),
        },
        vis_records,
    )


def save_hardcase_figure(
    vis_records: list[dict[str, Any]],
    heuristic: RGBNIRHeuristicDetector,
    out_path: Path,
) -> None:
    """Plot visual side-by-side hard cases where Edge AI outperforms the RGB-NIR Heuristic."""
    bright_clear = [r for r in vis_records if r["gt_cloud_frac"] <= 0.25 and r["mean_rgb"] >= 0.20]
    thin_heavy = [r for r in vis_records if r["gt_thin_cloud_frac"] >= 0.20]
    mixed = [r for r in vis_records if 0.25 < r["gt_cloud_frac"] < 0.70]

    selected: list[tuple[str, dict[str, Any]]] = []
    if bright_clear:
        # Pick the bright clear scene where heuristic errs most
        bright_clear.sort(
            key=lambda r: abs(heuristic.predict_cloud_fraction(r["img"]) - r["gt_cloud_frac"]),
            reverse=True,
        )
        selected.append(("Bright Clear Surface", bright_clear[0]))
    if thin_heavy:
        thin_heavy.sort(
            key=lambda r: abs(heuristic.predict_cloud_fraction(r["img"]) - r["gt_cloud_frac"]),
            reverse=True,
        )
        selected.append(("Thin Cloud Dominant", thin_heavy[0]))
    if mixed:
        selected.append(("Partly Cloudy Mixed", mixed[0]))

    if not selected:
        return

    fig, axes = plt.subplots(len(selected), 4, figsize=(13, 3.2 * len(selected)))
    if len(selected) == 1:
        axes = np.expand_dims(axes, axis=0)

    for row_i, (label, rec) in enumerate(selected):
        img = rec["img"]
        # True-color RGB is [B04, B03, B02] -> indices [2, 1, 0]
        # Per-scene p2-p98 stretch keeps bright clear terrain visible instead of clipping white
        rgb_raw = np.transpose(img[[2, 1, 0]], (1, 2, 0)).astype(np.float32)
        lo = float(np.percentile(rgb_raw, 2))
        hi = float(np.percentile(rgb_raw, 98))
        if hi - lo > 1e-4:
            rgb = np.clip((rgb_raw - lo) / (hi - lo), 0.0, 1.0)
        else:
            rgb = np.clip(rgb_raw * 2.2, 0.0, 1.0)
        heur_mask = heuristic.predict_mask(img)
        heur_cf = float(heur_mask.mean())

        axes[row_i, 0].imshow(rgb)
        axes[row_i, 0].set_title(f"{label}\nL1C RGB (GT={rec['gt_cloud_frac']:.0%})", fontsize=9)
        axes[row_i, 1].imshow(rec["gt_bin"], cmap="gray", vmin=0, vmax=1)
        axes[row_i, 1].set_title("Ground Truth Cloud", fontsize=9)
        axes[row_i, 2].imshow(heur_mask, cmap="magma", vmin=0, vmax=1)
        axes[row_i, 2].set_title(f"RGB-NIR Heuristic (Pred={heur_cf:.0%})", fontsize=9)
        axes[row_i, 3].imshow(rec["pred_bin"], cmap="viridis", vmin=0, vmax=1)
        axes[row_i, 3].set_title(f"Edge AI Model (Pred={rec['pred_cloud_frac']:.0%})", fontsize=9)

        for col_i in range(4):
            axes[row_i, col_i].axis("off")

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train lightweight 4-band L1C cloud model.")
    parser.add_argument("--config", type=str, default="configs/train_l1c_4band.yaml")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    tcfg = cfg["training"]
    seed_everything(int(tcfg["seed"]))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training {cfg['arch']} on device: {device}", flush=True)

    data_dir = Path(cfg["data_dir"])
    train_ds = CloudSEN12L1CDataset(data_dir, split="train", augment=True, seed=int(tcfg["seed"]))
    val_ds = CloudSEN12L1CDataset(data_dir, split="val", augment=False)
    test_ds = CloudSEN12L1CDataset(data_dir, split="test", augment=False)

    train_loader = DataLoader(
        train_ds,
        batch_size=int(tcfg["batch_size"]),
        shuffle=True,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    model = build_model(
        arch=str(cfg["arch"]),
        in_channels=int(cfg["in_channels"]),
        num_classes=int(cfg["num_classes"]),
        pretrained=bool(cfg.get("pretrained", True)),
    ).to(device)

    complexity = profile_model_complexity(model, input_shape=(1, int(cfg["in_channels"]), 256, 256))
    print("Model complexity:", json.dumps(complexity), flush=True)

    criterion = CombinedCEDiceLoss(
        class_weights=list(tcfg["class_weights"]),
        dice_weight=float(tcfg["dice_weight"]),
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(tcfg["lr"]),
        weight_decay=float(tcfg["weight_decay"]),
    )
    epochs = int(tcfg["epochs"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    use_amp = bool(tcfg.get("use_amp", False)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val_iou = -1.0
    best_epoch = 0
    ckpt_path = Path(cfg["checkpoint_path"])
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    history: list[dict[str, float]] = []

    t_start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        steps = 0
        for x_cpu, y_cpu in train_loader:
            x = x_cpu.to(device, non_blocking=True)
            y = y_cpu.to(device, non_blocking=True)
            x = apply_batch_sensor_aug_gpu(x, float(tcfg["degradation_aug_prob"]))

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(x)
                loss = criterion(logits, y)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss encountered at epoch {epoch}: {loss.item()}")
            if use_amp:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            running_loss += float(loss.item())
            steps += 1
        scheduler.step()

        avg_loss = running_loss / max(1, steps)
        val_res, _ = evaluate_pytorch_model(model, val_ds, device)
        val_iou = float(val_res["summary"]["cloud_iou"])
        val_miou = float(val_res["summary"]["miou_4class"])
        val_fdr = float(val_res["summary"]["false_discard_rate"])
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(avg_loss, 4),
                "val_cloud_iou": val_iou,
                "val_miou_4class": val_miou,
                "val_fdr": val_fdr,
            }
        )
        if val_iou > best_val_iou:
            best_val_iou = val_iou
            best_epoch = epoch
            torch.save(
                {
                    "arch": cfg["arch"],
                    "in_channels": cfg["in_channels"],
                    "num_classes": cfg["num_classes"],
                    "state_dict": model.state_dict(),
                    "best_epoch": best_epoch,
                    "best_val_cloud_iou": best_val_iou,
                },
                ckpt_path,
            )
        if epoch % 5 == 0 or epoch == 1 or epoch == epochs:
            print(
                f"Epoch {epoch:02d}/{epochs} | loss={avg_loss:.4f} | "
                f"val_cloud_iou={val_iou:.4f} | val_miou4={val_miou:.4f} | val_fdr={val_fdr:.4f}",
                flush=True,
            )

    train_seconds = round(time.perf_counter() - t_start, 2)
    print(f"Training done in {train_seconds}s. Best val_cloud_iou={best_val_iou:.4f} (epoch {best_epoch})", flush=True)

    # Reload best checkpoint and evaluate thoroughly on test + CubeSat Sensor Degradation Suite
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["state_dict"])

    test_clean_res, vis_records = evaluate_pytorch_model(model, test_ds, device)
    degradation_sweep: dict[str, Any] = {}
    for preset_name in ("clean", "mild", "moderate", "severe"):
        deg_ds = CloudSEN12L1CDataset(
            data_dir,
            split="test",
            degradation=CubeSatDegradation(DEGRADATION_PRESETS[preset_name]),
        )
        deg_res, _ = evaluate_pytorch_model(model, deg_ds, device)
        degradation_sweep[preset_name] = deg_res["summary"]

    # Also evaluate zero-shot geographic generalization on held-out Vietnam L1C scenes!
    vn_ds = CloudSEN12L1CDataset(data_dir, split="vietnam_replay", augment=False)
    vn_res, _ = evaluate_pytorch_model(model, vn_ds, device)

    # Save visual comparison against calibrated heuristic
    baseline_path = Path("reports/baseline_eval.json")
    if baseline_path.exists():
        bcal = json.loads(baseline_path.read_text(encoding="utf-8"))["heuristic_calibration"]
        heur = RGBNIRHeuristicDetector(
            HeuristicParams(
                brightness_thresh=bcal["brightness_thresh"],
                blue_min_thresh=bcal["blue_min_thresh"],
                whiteness_max=bcal["whiteness_max"],
                ndvi_max=bcal["ndvi_max"],
            )
        )
    else:
        heur = RGBNIRHeuristicDetector()
    save_hardcase_figure(vis_records, heur, Path(cfg["figure_path"]))

    ckpt_size_mb = round(ckpt_path.stat().st_size / (1024.0 * 1024.0), 3)
    report: dict[str, Any] = {
        "experiment_name": cfg["experiment_name"],
        "arch": cfg["arch"],
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "training_time_sec": train_seconds,
        "best_epoch": best_epoch,
        "best_val_cloud_iou": best_val_iou,
        "checkpoint_file_mb": ckpt_size_mb,
        "complexity": complexity,
        "test_clean": test_clean_res,
        "test_degradation_sweep": degradation_sweep,
        "vietnam_holdout_zero_shot": vn_res["summary"],
        "history": history,
    }
    eval_out = Path(cfg["eval_report_path"])
    eval_out.parent.mkdir(parents=True, exist_ok=True)
    eval_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print("\n=== TEST CLEAN SUMMARY ===")
    print(json.dumps(test_clean_res["summary"], indent=2))
    print("\n=== TEST HARD CASES ===")
    print(json.dumps(test_clean_res["hard_cases"], indent=2))
    print("\n=== DEGRADATION SWEEP (cloud_iou / fdr) ===")
    for k, v in degradation_sweep.items():
        print(f"  {k:10s}: cloud_iou={v['cloud_iou']:.4f}, mae={v['cloud_cover_mae']:.4f}, fdr={v['false_discard_rate']:.4f}")
    print("\n=== VIETNAM HOLDOUT ZERO-SHOT ===")
    print(json.dumps(vn_res["summary"], indent=2))


if __name__ == "__main__":
    main()
