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


def _assign_capture_timestamps(
    n_scenes: int,
    start_utc: datetime,
    duration_days: int,
    schedule: str = "daytime_burst",
) -> list[datetime]:
    """Assign realistic capture timestamps across the 14-day mission window.

    - `daytime_burst` (default): All optical L1C captures occur strictly during sunlit
      Vietnam daytime (~10:30 ICT / 03:30 UTC, matching a 10:30 AM LTAN SSO spacecraft),
      arriving as contiguous along-track strip bursts (spaced 25 s apart within each day's
      overpass) rather than impossible midnight optical acquisitions.
    - `uniform`: Legacy evenly spaced captures across the 14-day window (retained for comparison).
    """
    if schedule == "uniform":
        total_hours = duration_days * 24.0 - 6.0
        step_hours = total_hours / max(1, n_scenes)
        return [start_utc + timedelta(hours=3.0 + idx * step_hours) for idx in range(n_scenes)]

    per_day_base = n_scenes // duration_days
    extra = n_scenes % duration_days
    timestamps: list[datetime] = []
    for day in range(duration_days):
        count = per_day_base + (1 if day < extra else 0)
        # 03:30 UTC == 10:30 ICT (Vietnam daytime sunlit LTAN)
        pass_start = start_utc + timedelta(days=day, hours=3, minutes=30)
        for slot in range(count):
            timestamps.append(pass_start + timedelta(seconds=slot * 25))
    return timestamps


def _compute_vietnam_scene_screening_audit(
    df: pd.DataFrame,
    discard_threshold: float,
    usable_gt_threshold: float,
) -> dict[str, Any]:
    """Compute exact 70-scene Vietnam scene-level screening error and FDR summary."""
    gt = df["gt_cloud_frac"].to_numpy(dtype=np.float64)
    usable = gt <= usable_gt_threshold
    n_usable = int(np.sum(usable))
    audit: dict[str, Any] = {
        "n_scenes": int(len(df)),
        "unique_rois": int(df["scene_id"].astype(str).str.split("__").str[0].nunique()),
        "mean_gt_cloud_frac": round(float(np.mean(gt)), 4),
        "n_usable_gt": n_usable,
        "detectors": {},
    }
    for name, col in [
        ("rgb_nir_heuristic", "pred_heuristic"),
        ("mobilenetv2_lite_unet_fp16", "pred_edge_fp16"),
        ("mobilenetv2_lite_unet_static_int8", "pred_edge_static_int8"),
    ]:
        pred = df[col].to_numpy(dtype=np.float64)
        discarded = pred >= discard_threshold
        false_discards = int(np.sum(usable & discarded))
        audit["detectors"][name] = {
            "cloud_cover_mae": round(float(np.mean(np.abs(pred - gt))), 4),
            "cloud_cover_rmse": round(float(np.sqrt(np.mean((pred - gt) ** 2))), 4),
            "n_discarded_at_threshold": int(np.sum(discarded)),
            "false_discards": false_discards,
            "filter_false_discard_rate": round(false_discards / n_usable if n_usable else 0.0, 4),
        }
    return audit


def plot_pareto_comparison(
    pareto_by_policy: dict[str, list[dict[str, Any]]],
    nominal_rows: list[dict[str, Any]],
    out_path: Path,
    downlink_rate_mbps: float = 2.0,
    buffer_mb: float = 256.0,
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 4.9))

    styles = {
        "heuristic": ("#f59e0b", "s", "--", "RGB-NIR Heuristic (FIFO)"),
        "heuristic_priority": ("#d97706", "D", "-", "RGB-NIR Heuristic + Priority Queue"),
        "edge_ai_fp16_fifo": ("#60a5fa", "v", "--", "Edge AI FP16 (FIFO)"),
        "edge_ai_fp16_priority": ("#2563eb", "o", "-", "Edge AI FP16 + Priority Queue"),
        "edge_ai_static_int8_priority": ("#10b981", "^", "-", "Edge AI Static INT8 + Priority Queue"),
    }
    for key, (color, marker, ls, label) in styles.items():
        pts = pareto_by_policy.get(key, [])
        if not pts:
            continue
        fdrs = [p["filter_false_discard_rate"] * 100.0 for p in pts]
        goodputs = [p["useful_goodput_per_100mb"] for p in pts]
        ax1.plot(
            fdrs,
            goodputs,
            color=color,
            marker=marker,
            linestyle=ls,
            linewidth=2.0,
            label=label,
        )
        for p in pts:
            if abs(p["cloud_discard_threshold"] - 0.60) < 1e-6:
                ax1.annotate(
                    "t=0.60",
                    (p["filter_false_discard_rate"] * 100.0, p["useful_goodput_per_100mb"]),
                    textcoords="offset points",
                    xytext=(5, 4),
                    fontsize=7.5,
                    color=color,
                )

    # Mark No Filter reference line
    nf = next((r for r in nominal_rows if r["policy"] == "no_filter"), None)
    if nf:
        ax1.axhline(
            nf["useful_goodput_per_100mb"],
            color="#64748b",
            linestyle=":",
            linewidth=1.5,
            label=f"No Filter Baseline ({nf['useful_goodput_per_100mb']:.2f}/100MB)",
        )
    ax1.set_title("Pareto Trade-off: 2x2 Detector x Queue Ablation (Vietnam 14d)", fontsize=10)
    ax1.set_xlabel("Filter False Discard Rate — FDR (%) [Lower is Safer]")
    ax1.set_ylabel("Useful Goodput (Usable Scenes / 100 MB) [Higher is Better]")
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=7.5, loc="lower right")

    # Right: Bar comparison of Usable Yield, Filter FDR, and Buffer Overflow across 2x2 ablation
    bar_rows = [
        r
        for r in nominal_rows
        if r["label"]
        in {
            "No Filter\n(FIFO)",
            "Heuristic\n(FIFO)",
            "Heuristic\n+ PQ",
            "Edge FP16\n(FIFO)",
            "Edge FP16\n+ PQ",
            "Edge INT8\n+ PQ",
        }
    ]
    labels = [r["label"] for r in bar_rows]
    x = np.arange(len(labels))
    w = 0.26
    ax2.bar(
        x - w,
        [r["end_to_end_usable_yield"] * 100.0 for r in bar_rows],
        w,
        label="End-to-End Usable Yield (%)",
        color="#2563eb",
    )
    ax2.bar(
        x,
        [r["filter_false_discard_rate"] * 100.0 for r in bar_rows],
        w,
        label="Filter False Discard Rate (%)",
        color="#ef4444",
    )
    ax2.bar(
        x + w,
        [r["buffer_overflow_rate_pct"] for r in bar_rows],
        w,
        label="Buffer Overflow Drop Rate (%)",
        color="#f59e0b",
    )
    ax2.set_title(
        f"14-Day Vietnam 2x2 Ablation ({downlink_rate_mbps:g} Mbps, {buffer_mb:.0f} MB Buffer, Daytime Bursts)",
        fontsize=9.5,
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8)
    ax2.set_ylabel("Percentage (%)")
    ax2.set_ylim(0, 115)
    ax2.grid(axis="y", alpha=0.3)
    ax2.legend(fontsize=8, loc="upper left")

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 14-day Vietnam L1C mission downlink replay.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--data-dir", type=str, default="data/cloudsen12_l1c_4band")
    parser.add_argument("--onnx-dir", type=str, default="artifacts/onnx")
    parser.add_argument(
        "--from-predictions-csv",
        type=str,
        default=None,
        help="Optional precomputed predictions CSV (e.g. reports/vietnam_scene_predictions.csv) "
        "to replay downlink/ablation offline without raw rasters or ONNX models.",
    )
    parser.add_argument(
        "--skip-stac",
        action="store_true",
        help="Reuse existing reports/vietnam_stac_l1c_stats.json instead of querying live AWS STAC.",
    )
    parser.add_argument(
        "--capture-schedule",
        type=str,
        choices=["daytime_burst", "uniform"],
        default="daytime_burst",
        help="Capture timestamp model: sunlit 10:30 ICT daily bursts (default) or uniform.",
    )
    parser.add_argument("--downlink-mbps", type=float, default=None)
    parser.add_argument("--buffer-mb", type=float, default=None)
    parser.add_argument("--scene-size-mb", type=float, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    downlink_mbps = (
        args.downlink_mbps if args.downlink_mbps is not None else cfg.downlink.downlink_rate_mbps
    )
    buffer_mb = args.buffer_mb if args.buffer_mb is not None else cfg.downlink.onboard_buffer_mb
    scene_size_mb = (
        args.scene_size_mb if args.scene_size_mb is not None else cfg.downlink.scene_size_mb
    )
    protocol_overhead = cfg.downlink.protocol_overhead
    discard_thresh = cfg.downlink.cloud_discard_threshold
    usable_gt_thresh = cfg.downlink.usable_ground_truth_threshold

    start_utc = datetime(2026, 7, 1, 0, 0, 0, tzinfo=UTC)

    # 1. Vietnam Sentinel-2 L1C seasonal STAC cloud statistics
    stac_path = Path("reports/vietnam_stac_l1c_stats.json")
    if args.skip_stac and stac_path.exists():
        stac_stats = json.loads(stac_path.read_text(encoding="utf-8"))
    else:
        stac_stats = fetch_vietnam_stac_l1c_stats(out_json=stac_path)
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
        downlink_rate_mbps=downlink_mbps,
        protocol_overhead=protocol_overhead,
    )

    # 3. Load precomputed scene predictions OR run Heuristic + ONNX models on held-out Vietnam L1C
    scenes_csv = Path("reports/vietnam_scene_predictions.csv")
    if args.from_predictions_csv is not None:
        scenes_df = pd.read_csv(args.from_predictions_csv)
        timestamps = _assign_capture_timestamps(
            len(scenes_df),
            start_utc=start_utc,
            duration_days=cfg.orbit.duration_days,
            schedule=args.capture_schedule,
        )
        scenes_df["captured_at_utc"] = [t.isoformat() for t in timestamps]
        scenes_df["scene_size_mb"] = scene_size_mb
        scenes_df.to_csv(scenes_csv, index=False)
        n_vn = len(scenes_df)
    else:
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
        int8_pred = OnnxCloudPredictor(
            onnx_dir / "mobilenetv2_lite_unet_static_int8.onnx", num_threads=1
        )

        n_vn = len(vn_ds)
        timestamps = _assign_capture_timestamps(
            n_vn,
            start_utc=start_utc,
            duration_days=cfg.orbit.duration_days,
            schedule=args.capture_schedule,
        )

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
            bbox = _parse_wkt_point_to_bbox(str(meta.get("centroid_wkt", "")))

            scene_rows.append(
                {
                    "scene_id": str(meta["sample_id"]),
                    "s2_id": str(meta.get("s2_id", "")),
                    "captured_at_utc": timestamps[idx].isoformat(),
                    "min_lon": bbox[0],
                    "min_lat": bbox[1],
                    "max_lon": bbox[2],
                    "max_lat": bbox[3],
                    "scene_size_mb": scene_size_mb,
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

    # 4. Run 14-day mission replay with full 2x2 Detector x Queue Ablation at t=0.60
    runs = [
        ("No Filter\n(FIFO)", "no_filter", "none", "pred_no_filter"),
        ("Heuristic\n(FIFO)", "heuristic", "rgb_nir_heuristic", "pred_heuristic"),
        ("Heuristic\n+ PQ", "heuristic_priority", "rgb_nir_heuristic", "pred_heuristic"),
        ("Edge FP16\n(FIFO)", "edge_ai_fifo", "mobilenetv2_lite_unet_fp16", "pred_edge_fp16"),
        ("Edge FP16\n+ PQ", "edge_ai_priority", "mobilenetv2_lite_unet_fp16", "pred_edge_fp16"),
        (
            "Edge INT8\n(FIFO)",
            "edge_ai_fifo",
            "mobilenetv2_lite_unet_static_int8",
            "pred_edge_static_int8",
        ),
        (
            "Edge INT8\n+ PQ",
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
            downlink_rate_mbps=downlink_mbps,
            protocol_overhead=protocol_overhead,
            onboard_buffer_mb=buffer_mb,
            cloud_discard_threshold=discard_thresh,
            usable_gt_threshold=usable_gt_thresh,
        )
        row = {"label": label, **res.summary}
        nominal_summaries.append(row)
        if pol == "edge_ai_priority" and variant == "mobilenetv2_lite_unet_static_int8":
            handoff_to_save = res.handoff_batch

    # 5. Pareto sweeps across thresholds (including 2x2 ablation baselines)
    pareto = {
        "heuristic": sweep_mission_pareto(
            _to_captures("pred_heuristic"),
            orbit_res.passes,
            policy="heuristic",
            model_variant="rgb_nir_heuristic",
            downlink_rate_mbps=downlink_mbps,
            protocol_overhead=protocol_overhead,
            onboard_buffer_mb=buffer_mb,
            usable_gt_threshold=usable_gt_thresh,
        ),
        "heuristic_priority": sweep_mission_pareto(
            _to_captures("pred_heuristic"),
            orbit_res.passes,
            policy="heuristic_priority",
            model_variant="rgb_nir_heuristic",
            downlink_rate_mbps=downlink_mbps,
            protocol_overhead=protocol_overhead,
            onboard_buffer_mb=buffer_mb,
            usable_gt_threshold=usable_gt_thresh,
        ),
        "edge_ai_fp16_fifo": sweep_mission_pareto(
            _to_captures("pred_edge_fp16"),
            orbit_res.passes,
            policy="edge_ai_fifo",
            model_variant="mobilenetv2_lite_unet_fp16",
            downlink_rate_mbps=downlink_mbps,
            protocol_overhead=protocol_overhead,
            onboard_buffer_mb=buffer_mb,
            usable_gt_threshold=usable_gt_thresh,
        ),
        "edge_ai_fp16_priority": sweep_mission_pareto(
            _to_captures("pred_edge_fp16"),
            orbit_res.passes,
            policy="edge_ai_priority",
            model_variant="mobilenetv2_lite_unet_fp16",
            downlink_rate_mbps=downlink_mbps,
            protocol_overhead=protocol_overhead,
            onboard_buffer_mb=buffer_mb,
            usable_gt_threshold=usable_gt_thresh,
        ),
        "edge_ai_static_int8_priority": sweep_mission_pareto(
            _to_captures("pred_edge_static_int8"),
            orbit_res.passes,
            policy="edge_ai_priority",
            model_variant="mobilenetv2_lite_unet_static_int8",
            downlink_rate_mbps=downlink_mbps,
            protocol_overhead=protocol_overhead,
            onboard_buffer_mb=buffer_mb,
            usable_gt_threshold=usable_gt_thresh,
        ),
    }

    # Constrained vs unconstrained downlink regimes (1.0 / 2.0 / 4.0 / 10.0 Mbps)
    rate_sensitivity: dict[str, Any] = {}
    for rate in (1.0, 2.0, 4.0, 10.0):
        rate_sensitivity[f"{rate}_mbps"] = {
            "no_filter": simulate_downlink_mission(
                _to_captures("pred_no_filter"),
                orbit_res.passes,
                policy="no_filter",
                model_variant="none",
                downlink_rate_mbps=rate,
                protocol_overhead=protocol_overhead,
                onboard_buffer_mb=buffer_mb,
                cloud_discard_threshold=discard_thresh,
                usable_gt_threshold=usable_gt_thresh,
            ).summary,
            "heuristic": simulate_downlink_mission(
                _to_captures("pred_heuristic"),
                orbit_res.passes,
                policy="heuristic",
                model_variant="rgb_nir_heuristic",
                downlink_rate_mbps=rate,
                protocol_overhead=protocol_overhead,
                onboard_buffer_mb=buffer_mb,
                cloud_discard_threshold=discard_thresh,
                usable_gt_threshold=usable_gt_thresh,
            ).summary,
            "heuristic_priority": simulate_downlink_mission(
                _to_captures("pred_heuristic"),
                orbit_res.passes,
                policy="heuristic_priority",
                model_variant="rgb_nir_heuristic",
                downlink_rate_mbps=rate,
                protocol_overhead=protocol_overhead,
                onboard_buffer_mb=buffer_mb,
                cloud_discard_threshold=discard_thresh,
                usable_gt_threshold=usable_gt_thresh,
            ).summary,
            "edge_ai_fp16_fifo": simulate_downlink_mission(
                _to_captures("pred_edge_fp16"),
                orbit_res.passes,
                policy="edge_ai_fifo",
                model_variant="mobilenetv2_lite_unet_fp16",
                downlink_rate_mbps=rate,
                protocol_overhead=protocol_overhead,
                onboard_buffer_mb=buffer_mb,
                cloud_discard_threshold=discard_thresh,
                usable_gt_threshold=usable_gt_thresh,
            ).summary,
            "edge_ai_static_int8_priority": simulate_downlink_mission(
                _to_captures("pred_edge_static_int8"),
                orbit_res.passes,
                policy="edge_ai_priority",
                model_variant="mobilenetv2_lite_unet_static_int8",
                downlink_rate_mbps=rate,
                protocol_overhead=protocol_overhead,
                onboard_buffer_mb=buffer_mb,
                cloud_discard_threshold=discard_thresh,
                usable_gt_threshold=usable_gt_thresh,
            ).summary,
            "edge_ai_fp16_priority": simulate_downlink_mission(
                _to_captures("pred_edge_fp16"),
                orbit_res.passes,
                policy="edge_ai_priority",
                model_variant="mobilenetv2_lite_unet_fp16",
                downlink_rate_mbps=rate,
                protocol_overhead=protocol_overhead,
                onboard_buffer_mb=buffer_mb,
                cloud_discard_threshold=discard_thresh,
                usable_gt_threshold=usable_gt_thresh,
            ).summary,
        }

    scene_audit = _compute_vietnam_scene_screening_audit(
        scenes_df,
        discard_threshold=discard_thresh,
        usable_gt_threshold=usable_gt_thresh,
    )

    replay_report = {
        "mission_config": {
            "vietnam_holdout_scenes": n_vn,
            "capture_schedule": args.capture_schedule,
            "downlink_rate_mbps": downlink_mbps,
            "protocol_overhead": protocol_overhead,
            "onboard_buffer_mb": buffer_mb,
            "scene_size_mb": scene_size_mb,
            "cloud_discard_threshold": discard_thresh,
            "usable_gt_threshold": usable_gt_thresh,
        },
        "vietnam_scene_screening_audit_70": scene_audit,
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
        pareto,
        nominal_summaries,
        Path("reports/figures/vietnam_pareto_tradeoff.png"),
        downlink_rate_mbps=downlink_mbps,
        buffer_mb=buffer_mb,
    )

    print(
        f"\n=== 14-DAY VIETNAM MISSION REPLAY "
        f"({downlink_mbps:g} Mbps, {buffer_mb:.0f} MB buffer, t={discard_thresh:.2f}, {args.capture_schedule}) ==="
    )
    for row in nominal_summaries:
        clean_lbl = row["label"].replace("\n", " ")
        print(
            f"  {clean_lbl:20s} | downlinked={row['n_downlinked']:2d}/{row['n_captured']} "
            f"| usable_deliv={row['usable_downlinked']:2d}/{row['n_usable_gt']} "
            f"({row['end_to_end_usable_yield']*100:5.1f}%) | FDR={row['filter_false_discard_rate']*100:5.1f}% "
            f"| overflow={row['buffer_overflow_rate_pct']:4.1f}% "
            f"| pending={row['n_remaining_in_buffer']:2d} "
            f"| goodput={row['useful_goodput_per_100mb']:.2f}/100MB "
            f"| SAR_fallback={row['sar_fallback_triggers']}"
        )


if __name__ == "__main__":
    main()
