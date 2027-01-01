"""Interactive Streamlit What-If Trade-off Dashboard for cubesat-onboard-edge-ai.

Runs completely standalone using checked-in verified reports under `reports/`.
Launch with:
    streamlit run app/dashboard.py
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from cubesat_edge.sim.downlink_queue import (
    CapturedScene,
    simulate_downlink_mission,
    sweep_mission_pareto,
)
from cubesat_edge.sim.orbit import GroundPass

REPO_ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = REPO_ROOT / "reports"
SCHEMAS_DIR = REPO_ROOT / "schemas"


@st.cache_data
def load_json(path: str) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


@st.cache_data
def load_passes(csv_path: str) -> list[GroundPass]:
    df = pd.read_csv(csv_path)
    return [
        GroundPass(
            pass_id=str(r["pass_id"]),
            ground_station=str(r["ground_station"]),
            aos_utc=datetime.fromisoformat(str(r["aos_utc"])),
            max_elev_utc=datetime.fromisoformat(str(r["max_elev_utc"])),
            los_utc=datetime.fromisoformat(str(r["los_utc"])),
            duration_sec=float(r["duration_sec"]),
            max_elevation_deg=float(r["max_elevation_deg"]),
            sunlit_at_culmination=bool(r["sunlit_at_culmination"]),
            downlink_capacity_mb=float(r["downlink_capacity_mb"]),
        )
        for _, r in df.iterrows()
    ]


@st.cache_data
def load_vietnam_scenes(csv_path: str) -> pd.DataFrame:
    return pd.read_csv(csv_path)


def build_captures(
    df: pd.DataFrame,
    pred_col: str,
    scene_size_mb: float,
) -> list[CapturedScene]:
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
            scene_size_mb=scene_size_mb,
            gt_thin_cloud_frac=float(r["gt_thin_cloud_frac"]),
            mean_rgb_reflectance=float(r["mean_rgb_reflectance"]),
        )
        for _, r in df.iterrows()
    ]


def main() -> None:
    st.set_page_config(
        page_title="CubeSat On-board Edge AI Simulator",
        layout="wide",
    )

    st.title("CubeSat On-board Edge AI Simulator (Pre-flight, Digital Twin-ready)")
    st.caption(
        "4-band L1C (RGB+NIR) cloud screening, ONNX INT8/FP16 optimization, and 14-day Hanoi "
        "ground-station downlink trade-off analysis over Vietnam."
    )

    passes = load_passes(str(REPORTS_DIR / "hanoi_passes_14d.csv"))
    scenes_df = load_vietnam_scenes(str(REPORTS_DIR / "vietnam_scene_predictions.csv"))
    baseline_eval = load_json(str(REPORTS_DIR / "baseline_eval.json"))
    model_eval = load_json(str(REPORTS_DIR / "model_eval.json"))
    quant_eval = load_json(str(REPORTS_DIR / "quantization_eval.json"))
    docker_bench = load_json(str(REPORTS_DIR / "docker_cpu_benchmark.json"))
    stac_stats = load_json(str(REPORTS_DIR / "vietnam_stac_l1c_stats.json"))
    orbit_summary = load_json(str(REPORTS_DIR / "orbit_summary_14d.json"))

    # Sidebar What-If controls
    st.sidebar.header("What-If Mission Controls")
    model_choice = st.sidebar.selectbox(
        "Edge AI ONNX Variant",
        options=[
            "FP16 ONNX (1.11 MB, lossless)",
            "Static INT8 QDQ ONNX (0.78 MB, 1.12x faster, 110 MB RSS)",
        ],
        index=0,
    )
    edge_col = "pred_edge_fp16" if "FP16" in model_choice else "pred_edge_static_int8"
    edge_variant_id = (
        "mobilenetv2_lite_unet_fp16" if "FP16" in model_choice else "mobilenetv2_lite_unet_static_int8"
    )

    cloud_thresh = st.sidebar.slider("Cloud Discard Threshold", 0.20, 0.90, 0.60, 0.05)
    downlink_mbps = st.sidebar.slider("Downlink Rate (Mbps)", 1.0, 20.0, 2.0, 0.5)
    buffer_mb = st.sidebar.slider("Onboard Flash Buffer (MB)", 64, 1024, 256, 32)
    scene_size_mb = st.sidebar.slider("Raw Scene Strip Size (MB)", 12, 64, 48, 4)

    st.sidebar.divider()
    st.sidebar.info(
        "**Honest Scope Note:** This is a pre-flight simulator — not a live operational Digital "
        "Twin. See Tab 4 for the Telemetry Calibration Schema required for live spacecraft sync."
    )

    # Live re-simulation across full 2x2 detector x scheduling ablation
    res_nf = simulate_downlink_mission(
        build_captures(scenes_df, "pred_no_filter", float(scene_size_mb)),
        passes,
        policy="no_filter",
        model_variant="none",
        downlink_rate_mbps=downlink_mbps,
        onboard_buffer_mb=float(buffer_mb),
        cloud_discard_threshold=cloud_thresh,
    )
    res_heur = simulate_downlink_mission(
        build_captures(scenes_df, "pred_heuristic", float(scene_size_mb)),
        passes,
        policy="heuristic",
        model_variant="rgb_nir_heuristic",
        downlink_rate_mbps=downlink_mbps,
        onboard_buffer_mb=float(buffer_mb),
        cloud_discard_threshold=cloud_thresh,
    )
    res_heur_pq = simulate_downlink_mission(
        build_captures(scenes_df, "pred_heuristic", float(scene_size_mb)),
        passes,
        policy="heuristic_priority",
        model_variant="rgb_nir_heuristic",
        downlink_rate_mbps=downlink_mbps,
        onboard_buffer_mb=float(buffer_mb),
        cloud_discard_threshold=cloud_thresh,
    )
    res_ai_fifo = simulate_downlink_mission(
        build_captures(scenes_df, edge_col, float(scene_size_mb)),
        passes,
        policy="edge_ai_fifo",
        model_variant=edge_variant_id,
        downlink_rate_mbps=downlink_mbps,
        onboard_buffer_mb=float(buffer_mb),
        cloud_discard_threshold=cloud_thresh,
    )
    res_ai = simulate_downlink_mission(
        build_captures(scenes_df, edge_col, float(scene_size_mb)),
        passes,
        policy="edge_ai_priority",
        model_variant=edge_variant_id,
        downlink_rate_mbps=downlink_mbps,
        onboard_buffer_mb=float(buffer_mb),
        cloud_discard_threshold=cloud_thresh,
    )

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "1. Live What-If Mission Replay",
            "2. Model & CubeSat Degradation",
            "3. ONNX & Docker CPU Benchmark",
            "4. Hanoi Orbit, STAC & Twin Schema",
        ]
    )

    # --- TAB 1 ---
    with tab1:
        st.subheader(
            f"14-Day Vietnam Mission Replay — 2x2 Ablation ({len(scenes_df)} Held-Out L1C Scenes | "
            f"{downlink_mbps:.1f} Mbps | {buffer_mb} MB Buffer | Threshold {cloud_thresh:.2f})"
        )
        c1, c2, c3, c4, c5 = st.columns(5)
        yield_ai = res_ai.summary["end_to_end_usable_yield"] * 100.0
        yield_heur_pq = res_heur_pq.summary["end_to_end_usable_yield"] * 100.0
        c1.metric(
            "Usable Yield (Edge AI + PQ)",
            f"{yield_ai:.1f}%",
            f"{yield_ai - yield_heur_pq:+.1f} pp vs Heuristic + PQ",
        )
        c2.metric(
            "Filter False Discard Rate",
            f"{res_ai.summary['filter_false_discard_rate'] * 100.0:.1f}%",
            f"{(res_ai.summary['filter_false_discard_rate'] - res_heur_pq.summary['filter_false_discard_rate']) * 100.0:+.1f} pp vs Heuristic + PQ",
            delta_color="inverse",
        )
        c3.metric(
            "Buffer Overflow Drops",
            f"{res_ai.summary['buffer_overflow_rate_pct']:.1f}%",
            f"{res_ai.summary['buffer_overflow_rate_pct'] - res_heur_pq.summary['buffer_overflow_rate_pct']:+.1f} pp vs Heuristic + PQ",
            delta_color="inverse",
        )
        c4.metric(
            "Useful Goodput (/100 MB)",
            f"{res_ai.summary['useful_goodput_per_100mb']:.2f}",
            f"{res_ai.summary['useful_goodput_per_100mb'] - res_nf.summary['useful_goodput_per_100mb']:+.2f} vs No Filter",
        )
        c5.metric(
            "SAR Fallback Triggers",
            f"{res_ai.summary['sar_fallback_triggers']}",
            "Handoff to vietflood-sar-optical",
        )

        edge_short = model_choice.split(" ")[0]
        comp_df = pd.DataFrame(
            [
                {"Policy": "No Filter (FIFO)", **res_nf.summary},
                {"Policy": "RGB-NIR Heuristic (FIFO)", **res_heur.summary},
                {"Policy": "RGB-NIR Heuristic + Priority Queue", **res_heur_pq.summary},
                {"Policy": f"Edge AI ({edge_short}) + FIFO", **res_ai_fifo.summary},
                {"Policy": f"Edge AI ({edge_short}) + Priority Queue", **res_ai.summary},
            ]
        )[
            [
                "Policy",
                "n_downlinked",
                "usable_downlinked",
                "end_to_end_usable_yield",
                "filter_false_discard_rate",
                "buffer_overflow_rate_pct",
                "n_remaining_in_buffer",
                "useful_goodput_per_100mb",
                "sar_fallback_triggers",
            ]
        ]
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

        col_left, col_right = st.columns(2)
        with col_left:
            # Dynamic Pareto Curve (2x2 Ablation)
            p_heur = sweep_mission_pareto(
                build_captures(scenes_df, "pred_heuristic", float(scene_size_mb)),
                passes,
                policy="heuristic",
                model_variant="rgb_nir_heuristic",
                downlink_rate_mbps=downlink_mbps,
                onboard_buffer_mb=float(buffer_mb),
            )
            p_heur_pq = sweep_mission_pareto(
                build_captures(scenes_df, "pred_heuristic", float(scene_size_mb)),
                passes,
                policy="heuristic_priority",
                model_variant="rgb_nir_heuristic",
                downlink_rate_mbps=downlink_mbps,
                onboard_buffer_mb=float(buffer_mb),
            )
            p_ai_fifo = sweep_mission_pareto(
                build_captures(scenes_df, edge_col, float(scene_size_mb)),
                passes,
                policy="edge_ai_fifo",
                model_variant=edge_variant_id,
                downlink_rate_mbps=downlink_mbps,
                onboard_buffer_mb=float(buffer_mb),
            )
            p_ai = sweep_mission_pareto(
                build_captures(scenes_df, edge_col, float(scene_size_mb)),
                passes,
                policy="edge_ai_priority",
                model_variant=edge_variant_id,
                downlink_rate_mbps=downlink_mbps,
                onboard_buffer_mb=float(buffer_mb),
            )
            fig_pareto = go.Figure()
            for name, pts, dash in [
                ("RGB-NIR Heuristic (FIFO)", p_heur, "dash"),
                ("RGB-NIR Heuristic + PQ", p_heur_pq, "solid"),
                (f"Edge AI ({edge_short}) FIFO", p_ai_fifo, "dash"),
                (f"Edge AI ({edge_short}) + PQ", p_ai, "solid"),
            ]:
                fig_pareto.add_trace(
                    go.Scatter(
                        x=[p["filter_false_discard_rate"] * 100.0 for p in pts],
                        y=[p["useful_goodput_per_100mb"] for p in pts],
                        mode="lines+markers",
                        line={"dash": dash},
                        name=name,
                        text=[f"t={p['cloud_discard_threshold']}" for p in pts],
                    )
                )
            fig_pareto.add_hline(
                y=res_nf.summary["useful_goodput_per_100mb"],
                line_dash="dot",
                annotation_text="No Filter Baseline",
            )
            fig_pareto.update_layout(
                title="Live 2x2 Ablation Pareto: Filter FDR (%) vs Useful Goodput",
                xaxis_title="Filter False Discard Rate (%) [Lower is Safer]",
                yaxis_title="Useful Goodput (Usable Scenes / 100 MB) [Higher is Better]",
                height=380,
            )
            st.plotly_chart(fig_pareto, use_container_width=True)

        with col_right:
            fig_buf = go.Figure()
            for name, res_obj in [
                ("No Filter (FIFO)", res_nf),
                ("RGB-NIR Heuristic + PQ", res_heur_pq),
                ("Edge AI + Priority Queue", res_ai),
            ]:
                tl = pd.DataFrame(res_obj.buffer_timeline)
                if not tl.empty:
                    fig_buf.add_trace(
                        go.Scatter(
                            x=tl["timestamp_utc"],
                            y=tl["buffer_used_mb"],
                            mode="lines",
                            name=name,
                        )
                    )
            fig_buf.add_hline(
                y=float(buffer_mb),
                line_dash="dot",
                line_color="red",
                annotation_text=f"Buffer Cap ({buffer_mb} MB)",
            )
            fig_buf.update_layout(
                title="Onboard Flash Buffer Occupancy over 14 Days (Daytime Strip Bursts)",
                xaxis_title="UTC Timestamp",
                yaxis_title="Buffer Used (MB)",
                height=380,
            )
            st.plotly_chart(fig_buf, use_container_width=True)

    # --- TAB 2 ---
    with tab2:
        st.subheader("Global Held-Out CloudSEN12+ L1C (80 Scenes) & Hard-Case Breakdown")
        heur_sum = baseline_eval["test_clean"]["rgb_nir_heuristic"]["summary"]
        ai_sum = model_eval["test_clean"]["summary"]
        comp_m = pd.DataFrame(
            [
                {
                    "Detector": "No Filter",
                    "Cloud IoU": 0.0,
                    "Cloud F1": 0.0,
                    "Cloud % MAE": baseline_eval["test_clean"]["no_filter"]["summary"]["cloud_cover_mae"],
                    "FDR (t=0.60)": 0.0,
                    "Useful Goodput /100MB": baseline_eval["test_clean"]["no_filter"]["summary"]["useful_goodput_per_100mb"],
                },
                {
                    "Detector": "RGB-NIR Heuristic (val-tuned)",
                    "Cloud IoU": heur_sum["cloud_iou"],
                    "Cloud F1": heur_sum["cloud_f1"],
                    "Cloud % MAE": heur_sum["cloud_cover_mae"],
                    "FDR (t=0.60)": heur_sum["false_discard_rate"],
                    "Useful Goodput /100MB": heur_sum["useful_goodput_per_100mb"],
                },
                {
                    "Detector": "MobileNetV2-LiteUNet (0.56M / 2.15 MB)",
                    "Cloud IoU": ai_sum["cloud_iou"],
                    "Cloud F1": ai_sum["cloud_f1"],
                    "Cloud % MAE": ai_sum["cloud_cover_mae"],
                    "FDR (t=0.60)": ai_sum["false_discard_rate"],
                    "Useful Goodput /100MB": ai_sum["useful_goodput_per_100mb"],
                },
            ]
        )
        st.dataframe(comp_m, use_container_width=True, hide_index=True)

        # Degradation sweep chart
        presets = ["clean", "mild", "moderate", "severe"]
        fig_deg = go.Figure()
        fig_deg.add_trace(
            go.Scatter(
                x=presets,
                y=[model_eval["test_degradation_sweep"][p]["cloud_iou"] for p in presets],
                mode="lines+markers",
                name="MobileNetV2-LiteUNet (Cloud IoU)",
            )
        )
        fig_deg.add_trace(
            go.Scatter(
                x=presets,
                y=[baseline_eval["test_degradation_sweep"][p]["cloud_iou"] for p in presets],
                mode="lines+markers",
                name="RGB-NIR Heuristic (Cloud IoU)",
            )
        )
        fig_deg.update_layout(
            title="CubeSat Sensor Degradation Robustness (PSF Blur, GSD Downgrade, Shot/Readout Noise, Gain Drift)",
            xaxis_title="Degradation Severity",
            yaxis_title="Binary Cloud IoU",
            height=360,
        )
        st.plotly_chart(fig_deg, use_container_width=True)

        hard_img = REPORTS_DIR / "figures" / "model_vs_heuristic_hardcases.png"
        if hard_img.exists():
            st.image(
                str(hard_img),
                caption="Visual Hard-Case Audit: Bright Clear Surfaces & Thin Semi-Transparent Clouds",
                use_container_width=True,
            )

    # --- TAB 3 ---
    with tab3:
        st.subheader("ONNX Quantization & Resource-Capped Docker Benchmark (`--cpus=1.0 --memory=512m`)")
        st.warning(docker_bench["environment"]["caveat"])

        vn_pix_n = quant_eval["variants_vietnam_holdout"].get("fp32", {}).get("n_scenes", 24)
        vn_iou_col = f"VN Pixel Subset IoU (n={vn_pix_n})"

        rows = []
        for variant, bench in docker_bench["benchmarks"].items():
            q_test = quant_eval["variants_test_clean"].get(variant, {})
            q_vn = quant_eval["variants_vietnam_holdout"].get(variant, {})
            rows.append(
                {
                    "Variant": variant,
                    "Size (MB)": q_test.get("model_size_mb", bench["size_mb"]),
                    "Test Cloud IoU (n=80)": q_test.get("cloud_iou"),
                    "IoU Delta vs FP32": q_test.get("cloud_iou_delta_vs_fp32"),
                    vn_iou_col: q_vn.get("cloud_iou"),
                    "Docker p50 (ms)": bench["p50_ms"],
                    "Docker p95 (ms)": bench["p95_ms"],
                    "Speedup vs FP32": f"{bench['speedup_vs_fp32']:.2f}x",
                    "RSS Before (MB)": bench.get("rss_before_mb"),
                    "Peak RSS (MB)": bench["peak_rss_mb"],
                }
            )
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        st.caption(
            f"Note: Each ONNX variant is benchmarked in a fresh isolated subprocess "
            f"(baseline RSS ~52.8 MB) to eliminate allocator carryover. Pixel-level VN IoU above "
            f"reflects the n={vn_pix_n} pixel-audited subset in `quantization_eval.json`; "
            f"Tab 1 replays all n={len(scenes_df)} held-out Vietnam L1C scenes."
        )

        fig_q = go.Figure()
        for r in rows:
            fig_q.add_trace(
                go.Scatter(
                    x=[r["Docker p50 (ms)"]],
                    y=[r["Test Cloud IoU (n=80)"]],
                    mode="markers+text",
                    text=[f"{r['Variant']} ({r['Size (MB)']} MB)"],
                    textposition="top center",
                    marker={"size": max(12, r["Size (MB)"] * 12)},
                    name=str(r["Variant"]),
                )
            )
        fig_q.update_layout(
            title="Accuracy vs 1-CPU Docker Latency (Bubble Size = Model MB)",
            xaxis_title="Docker 1-CPU p50 Latency (ms / 256x256 tile) [Lower is Faster]",
            yaxis_title="Test Cloud IoU [Higher is Better]",
            height=380,
        )
        st.plotly_chart(fig_q, use_container_width=True)

    # --- TAB 4 ---
    with tab4:
        st.subheader("14-Day Hanoi Ground-Station Pass Schedule & Vietnam Seasonal STAC Audit")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Hanoi Passes (14d)", orbit_summary["total_hanoi_passes"], f"{orbit_summary['passes_per_day']}/day")
        c2.metric("Mean Pass Duration", f"{orbit_summary['mean_pass_duration_sec']} s", f"Max {orbit_summary['max_pass_duration_sec']} s")
        c3.metric("VN STAC Mean Cloud (2026)", f"{stac_stats['overall_mean_cloud_cover_pct']}%", f"{stac_stats['total_scenes_queried']} L1C scenes")
        c4.metric("Monsoon vs Dry Cloud", f"{stac_stats['monsoon_may_oct_mean_cloud_pct']}%", f"Dry: {stac_stats['dry_nov_apr_mean_cloud_pct']}%")

        passes_fig = REPORTS_DIR / "figures" / "hanoi_14d_passes.png"
        if passes_fig.exists():
            st.image(str(passes_fig), use_container_width=True)

        st.markdown("### Telemetry Calibration Path (Simulator -> Operational Digital Twin)")
        with st.expander("View Telemetry Calibration JSON Schema (`schemas/telemetry_calibration.schema.json`)"):
            st.json(load_json(str(SCHEMAS_DIR / "telemetry_calibration.schema.json")))

        with st.expander("Preview Space-to-Ground Handoff JSON for `vietflood-sar-optical` (first 5 scenes)"):
            handoff_preview = res_ai.handoff_batch.model_dump(mode="json")
            handoff_preview["records"] = handoff_preview["records"][:5]
            st.json(handoff_preview)


if __name__ == "__main__":
    main()
