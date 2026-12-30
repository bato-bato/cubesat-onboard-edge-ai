"""Run 14-day Vietnam Sentinel-2 L1C mission replay across No Filter, Heuristic, and Edge AI."""

from __future__ import annotations

import argparse
import json
import re
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd

from cubesat_edge.config import load_config
from cubesat_edge.data.cloudsen12 import CloudSEN12L1CDataset
from cubesat_edge.edge.onnx_quant import OnnxCloudPredictor
from cubesat_edge.models.baselines import HeuristicParams, RGBNIRHeuristicDetector
from cubesat_edge.sim.downlink_queue import (
    CapturedScene,
    simulate_downlink_mission,
    sweep_mission_pareto,
)
from cubesat_edge.sim.orbit import simulate_hanoi_passes
from cubesat_edge.sim.vietnam_stac import fetch_vietnam_stac_l1c_stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def _parse_wkt_point_to_bbox(wkt: str, half_deg: float = 0.05) -> tuple[float, float, float, float]:
    """Convert WKT `POINT (lon lat)` into a small WGS84 bounding box for handoff metadata."""
    match = re.search(r"POINT\s*\(\s*([-\d.]+)\s+([-\d.]+)\s*\)", str(wkt))
    if not match:
        return (105.75, 20.95, 105.95, 21.15)
    lon = float(match.group(1))
    lat = float(match.group(2))
    return (
        round(max(-180.0, lon - half_deg), 4),
        round(max(-90.0, lat - half_deg), 4),
        round(min(180.0, lon + half_deg), 4),
        round(min(90.0, lat + half_deg), 4),
    )


def plot_pareto_comparison(
    pareto_by_policy: dict[str, list[dict[str, Any]]],
    nominal_rows: list[dict[str, Any]],
    out_path: Path,
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.6))

    styles = {
        "heuristic": ("#f59e0b", "s", "RGB-NIR Heuristic (FIFO)"),
        "edge_ai_fp16_priority": ("#2563eb", "o", "Edge AI FP16 ONNX + Priority Queue"),
        "edge_ai_static_int8_priority": ("#10b981", "^", "Edge AI Static INT8 ONNX + Priority Queue"),
    }
    for key, (color, marker, label) in styles.items():
        pts = pareto_by_policy.get(key, [])
        if not pts:
            continue
        fdrs = [p["filter_false_discard_rate"] * 100.0 for p in pts]
        goodputs = [p["useful_goodput_per_100mb"] for p in pts]
        ax1.plot(fdrs, goodputs, color=color, marker=marker, linewidth=2.0, label=label)
        for p in pts:
            if abs(p["cloud_discard_threshold"] - 0.60) < 1e-6:
                ax1.annotate(
                    "t=0.60",
                    (p["filter_false_discard_rate"] * 100.0, p["useful_goodput_per_100mb"]),
                    textcoords="offset points",
                    xytext=(6, 4),
                    fontsize=8,
                    color=color,
                )

    # Mark No Filter reference line
    nf = next((r for r in nominal_rows if r["policy"] == "no_filter"), None)
    if nf:
        ax1.axhline(
            nf["useful_goodput_per_100mb"],
            color="#64748b",
            linestyle="--",
            label=f"No Filter Baseline ({nf['useful_goodput_per_100mb']:.2f}/100MB)",
        )
    ax1.set_title("Pareto Trade-off: False Discard Rate vs Useful Goodput (Vietnam 14d)", fontsize=10)
    ax1.set_xlabel("Filter False Discard Rate — FDR (%) [Lower is Safer]")
    ax1.set_ylabel("Useful Goodput (Usable Scenes / 100 MB) [Higher is Better]")
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=8)

    # Right: Bar comparison of Usable Yield, Overflow Rate, and Filter FDR at t=0.60
    labels = [r["label"] for r in nominal_rows]
    x = np.arange(len(labels))
    w = 0.26
    ax2.bar(
        x - w,
        [r["end_to_end_usable_yield"] * 100.0 for r in nominal_rows],
        w,
        label="End-to-End Usable Yield (%)",
        color="#2563eb",
    )
    ax2.bar(
        x,
        [r["filter_false_discard_rate"] * 100.0 for r in nominal_rows],
        w,
        label="Filter False Discard Rate (%)",
        color="#ef4444",
    )
    ax2.bar(
        x + w,
        [r["buffer_overflow_rate_pct"] for r in nominal_rows],
        w,
        label="Buffer Overflow Drop Rate (%)",
        color="#f59e0b",
    )
    ax2.set_title("14-Day Vietnam Mission Outcomes (S-band 2 Mbps, 256 MB Buffer)", fontsize=10)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.5)
    ax2.set_ylabel("Percentage (%)")
    ax2.set_ylim(0, 110)
    ax2.grid(axis="y", alpha=0.3)
    ax2.legend(fontsize=8)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 14-day Vietnam L1C mission downlink replay.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--data-dir", type=str, default="data/cloudsen12_l1c_4band")
    parser.add_argument("--onnx-dir", type=str, default="artifacts/onnx")
    parser.add_argument("--downlink-mbps", type=float, default=2.0)
    parser.add_argument("--buffer-mb", type=float, default=256.0)
    parser.add_argument("--scene-size-mb", type=float, default=48.0)
    args = parser.parse_args()

    cfg = load_config(args.config)
    start_utc = datetime(2026, 7, 1, 0, 0, 0, tzinfo=UTC)

    # 1. Live Vietnam Sentinel-2 L1C seasonal STAC cloud statistics
    stac_stats = fetch_vietnam_stac_l1c_stats(
        out_json=Path("reports/vietnam_stac_l1c_stats.json")
    )
    print(
        f"STAC Vietnam L1C audit: {stac_stats['total_scenes_queried']} scenes | "
        f"overall mean cloud={stac_stats['overall_mean_cloud_cover_pct']}% | "
        f"monsoon={stac_stats['monsoon_may_oct_mean_cloud_pct']}% | "
        f"dry={stac_stats['dry_nov_apr_mean_cloud_pct']}%"
    )

    # 2. Propagate 14-day Hanoi pass schedule
    orbit_res = simulate_hanoi_passes(
        config=cfg.orbit,
        start_utc=start_utc,
        downlink_rate_mbps=args.downlink_mbps,
        protocol_overhead=cfg.downlink.protocol_overhead,
    )

    # 3. Run Heuristic + ONNX FP16 + ONNX Static INT8 on held-out Vietnam L1C scenes
    vn_ds = CloudSEN12L1CDataset(args.data_dir, split="vietnam_replay")
    bcal_path = Path("reports/baseline_eval.json")
    if bcal_path.exists():
        bcal = json.loads(bcal_path.read_text(encoding="utf-8"))["heuristic_calibration"]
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

    onnx_dir = Path(args.onnx_dir)
    fp16_pred = OnnxCloudPredictor(onnx_dir / "mobilenetv2_lite_unet_fp16.onnx", num_threads=1)
    int8_pred = OnnxCloudPredictor(onnx_dir / "mobilenetv2_lite_unet_static_int8.onnx", num_threads=1)

    n_vn = len(vn_ds)
    # Spread captures realistically across daytime passes over the 14-day mission
    total_hours = cfg.orbit.duration_days * 24.0 - 6.0
    step_hours = total_hours / max(1, n_vn)

    scene_rows: list[dict[str, Any]] = []
    for idx in range(n_vn):
        x_t, y_t = vn_ds[idx]
        img = x_t.numpy()
        mask = y_t.numpy()
        meta = vn_ds.get_metadata(idx)

        gt_cf = float(np.mean((mask == 1) | (mask == 2)))
        heur_cf = heur.predict_cloud_fraction(img)
        fp16_cf = fp16_pred.predict_cloud_fraction(img)
        int8_cf = int8_pred.predict_cloud_fraction(img)
        cap_time = start_utc + timedelta(hours=3.0 + idx * step_hours)
        bbox = _parse_wkt_point_to_bbox(str(meta.get("centroid_wkt", "")))

        scene_rows.append(
            {
                "scene_id": str(meta["sample_id"]),
                "s2_id": str(meta.get("s2_id", "")),
                "captured_at_utc": cap_time.isoformat(),
                "min_lon": bbox[0],
                "min_lat": bbox[1],
                "max_lon": bbox[2],
                "max_lat": bbox[3],
                "scene_size_mb": args.scene_size_mb,
                "gt_cloud_frac": round(gt_cf, 4),
                "gt_thin_cloud_frac": round(float(np.mean(mask == 2)), 4),
                "mean_rgb_reflectance": round(float(np.mean(img[:3])), 4),
                "pred_no_filter": 0.0,
                "pred_heuristic": round(heur_cf, 4),
                "pred_edge_fp16": round(fp16_cf, 4),
                "pred_edge_static_int8": round(int8_cf, 4),
            }
        )

    scenes_df = pd.DataFrame(scene_rows)
    scenes_csv = Path("reports/vietnam_scene_predictions.csv")
    scenes_csv.parent.mkdir(parents=True, exist_ok=True)
    scenes_df.to_csv(scenes_csv, index=False)

    def _to_captures(pred_col: str) -> list[CapturedScene]:
        return [
            CapturedScene(
                scene_id=str(r["scene_id"]),
                captured_at_utc=datetime.fromisoformat(str(r["captured_at_utc"])),
                bbox_wgs84=(
                    float(r["min_lon"]),
                    float(r["min_lat"]),
                    float(r["max_lon"]),
                    float(r["max_lat"]),
                ),
                gt_cloud_frac=float(r["gt_cloud_frac"]),
                pred_cloud_frac=float(r[pred_col]),
                scene_size_mb=float(r["scene_size_mb"]),
                gt_thin_cloud_frac=float(r["gt_thin_cloud_frac"]),
                mean_rgb_reflectance=float(r["mean_rgb_reflectance"]),
            )
            for _, r in scenes_df.iterrows()
        ]

    # 4. Run 14-day mission replay across all policies at nominal operating point (t=0.60)
    runs = [
        ("No Filter\n(FIFO)", "no_filter", "none", "pred_no_filter"),
        ("RGB-NIR\nHeuristic", "heuristic", "rgb_nir_heuristic", "pred_heuristic"),
        ("Edge AI\nFP16 + PQ", "edge_ai_priority", "mobilenetv2_lite_unet_fp16", "pred_edge_fp16"),
        (
            "Edge AI\nINT8 + PQ",
            "edge_ai_priority",
            "mobilenetv2_lite_unet_static_int8",
            "pred_edge_static_int8",
        ),
    ]

    nominal_summaries: list[dict[str, Any]] = []
    handoff_to_save = None
    for label, pol, variant, col in runs:
        res = simulate_downlink_mission(
            captures=_to_captures(col),
            passes=orbit_res.passes,
            policy=pol,  # type: ignore[arg-type]
            model_variant=variant,
            downlink_rate_mbps=args.downlink_mbps,
            protocol_overhead=cfg.downlink.protocol_overhead,
            onboard_buffer_mb=args.buffer_mb,
            cloud_discard_threshold=cfg.downlink.cloud_discard_threshold,
            usable_gt_threshold=cfg.downlink.usable_ground_truth_threshold,
        )
        row = {"label": label, **res.summary}
        nominal_summaries.append(row)
        if variant == "mobilenetv2_lite_unet_static_int8":
            handoff_to_save = res.handoff_batch

    # 5. Pareto sweeps across thresholds
    pareto = {
        "heuristic": sweep_mission_pareto(
            _to_captures("pred_heuristic"),
            orbit_res.passes,
            policy="heuristic",
            model_variant="rgb_nir_heuristic",
            downlink_rate_mbps=args.downlink_mbps,
            onboard_buffer_mb=args.buffer_mb,
        ),
        "edge_ai_fp16_priority": sweep_mission_pareto(
            _to_captures("pred_edge_fp16"),
            orbit_res.passes,
            policy="edge_ai_priority",
            model_variant="mobilenetv2_lite_unet_fp16",
            downlink_rate_mbps=args.downlink_mbps,
            onboard_buffer_mb=args.buffer_mb,
        ),
        "edge_ai_static_int8_priority": sweep_mission_pareto(
            _to_captures("pred_edge_static_int8"),
            orbit_res.passes,
            policy="edge_ai_priority",
            model_variant="mobilenetv2_lite_unet_static_int8",
            downlink_rate_mbps=args.downlink_mbps,
            onboard_buffer_mb=args.buffer_mb,
        ),
    }

    # Also test constrained vs unconstrained downlink regimes (1.5 / 2.0 / 4.0 / 10.0 Mbps)
    rate_sensitivity: dict[str, Any] = {}
    for rate in (1.0, 2.0, 4.0, 10.0):
        rate_sensitivity[f"{rate}_mbps"] = {
            "no_filter": simulate_downlink_mission(
                _to_captures("pred_no_filter"),
                orbit_res.passes,
                policy="no_filter",
                model_variant="none",
                downlink_rate_mbps=rate,
                onboard_buffer_mb=args.buffer_mb,
            ).summary,
            "heuristic": simulate_downlink_mission(
                _to_captures("pred_heuristic"),
                orbit_res.passes,
                policy="heuristic",
                model_variant="rgb_nir_heuristic",
                downlink_rate_mbps=rate,
                onboard_buffer_mb=args.buffer_mb,
            ).summary,
            "edge_ai_static_int8_priority": simulate_downlink_mission(
                _to_captures("pred_edge_static_int8"),
                orbit_res.passes,
                policy="edge_ai_priority",
                model_variant="mobilenetv2_lite_unet_static_int8",
                downlink_rate_mbps=rate,
                onboard_buffer_mb=args.buffer_mb,
            ).summary,
            "edge_ai_fp16_priority": simulate_downlink_mission(
                _to_captures("pred_edge_fp16"),
                orbit_res.passes,
                policy="edge_ai_priority",
                model_variant="mobilenetv2_lite_unet_fp16",
                downlink_rate_mbps=rate,
                onboard_buffer_mb=args.buffer_mb,
            ).summary,
        }

    replay_report = {
        "mission_config": {
            "vietnam_holdout_scenes": n_vn,
            "downlink_rate_mbps": args.downlink_mbps,
            "onboard_buffer_mb": args.buffer_mb,
            "scene_size_mb": args.scene_size_mb,
            "cloud_discard_threshold": cfg.downlink.cloud_discard_threshold,
            "usable_gt_threshold": cfg.downlink.usable_ground_truth_threshold,
        },
        "vietnam_stac_seasonal_audit": stac_stats,
        "nominal_comparison": nominal_summaries,
        "pareto_sweeps": pareto,
        "downlink_rate_sensitivity": rate_sensitivity,
    }
    Path("reports/vietnam_mission_replay.json").write_text(
        json.dumps(replay_report, indent=2) + "\n", encoding="utf-8"
    )
    if handoff_to_save is not None:
        Path("reports/vietnam_space_to_ground_handoff.json").write_text(
            handoff_to_save.model_dump_json(indent=2) + "\n", encoding="utf-8"
        )

    plot_pareto_comparison(
        pareto, nominal_summaries, Path("reports/figures/vietnam_pareto_tradeoff.png")
    )

    print("\n=== 14-DAY VIETNAM MISSION REPLAY (S-band 2 Mbps, 256 MB buffer, t=0.60) ===")
    for row in nominal_summaries:
        clean_lbl = row["label"].replace("\n", " ")
        print(
            f"  {clean_lbl:22s} | downlinked={row['n_downlinked']:2d}/{row['n_captured']} "
            f"| usable_deliv={row['usable_downlinked']:2d}/{row['n_usable_gt']} "
            f"({row['end_to_end_usable_yield']*100:5.1f}%) | FDR={row['filter_false_discard_rate']*100:5.1f}% "
            f"| overflow={row['buffer_overflow_rate_pct']:4.1f}% "
            f"| goodput={row['useful_goodput_per_100mb']:.2f}/100MB "
            f"| SAR_fallback={row['sar_fallback_triggers']}"
        )


if __name__ == "__main__":
    main()
