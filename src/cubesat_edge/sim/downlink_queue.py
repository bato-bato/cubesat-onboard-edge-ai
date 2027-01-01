"""Discrete-event onboard buffer & priority downlink queue simulator for CubeSat missions."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal

import numpy as np

from cubesat_edge.schemas.telemetry import (
    SpaceToGroundHandoffBatch,
    SpaceToGroundHandoffRecord,
)
from cubesat_edge.sim.orbit import GroundPass, compute_pass_budget_mb

PolicyType = Literal[
    "no_filter",
    "heuristic",
    "heuristic_priority",
    "edge_ai_fifo",
    "edge_ai_priority",
]
DecisionType = Literal["downlink", "discard", "dropped_buffer_overflow", "buffered_pending"]
GroundActionType = Literal["optical_ready", "sar_fallback", "retry_capture", "pending_downlink"]


@dataclass(frozen=True)
class CapturedScene:
    """Single EO scene captured onboard during a 14-day mission replay."""

    scene_id: str
    captured_at_utc: datetime
    bbox_wgs84: tuple[float, float, float, float]
    gt_cloud_frac: float
    pred_cloud_frac: float
    scene_size_mb: float = 48.0
    gt_thin_cloud_frac: float = 0.0
    mean_rgb_reflectance: float = 0.2


@dataclass
class MissionReplayResult:
    """Quantitative metrics and Space-to-Ground handoff records from a 14-day mission replay."""

    policy: PolicyType
    model_variant: str
    summary: dict[str, Any]
    handoff_batch: SpaceToGroundHandoffBatch
    buffer_timeline: list[dict[str, Any]]


def simulate_downlink_mission(
    captures: list[CapturedScene],
    passes: list[GroundPass],
    policy: PolicyType,
    model_variant: str,
    downlink_rate_mbps: float = 2.0,
    protocol_overhead: float = 0.15,
    onboard_buffer_mb: float = 256.0,
    cloud_discard_threshold: float = 0.60,
    usable_gt_threshold: float = 0.35,
    mission_id: str = "VN-14D-REPLAY",
) -> MissionReplayResult:
    """Simulate onboard cloud screening, finite flash buffer, and Hanoi pass downlinks.

    Policies (supporting full 2x2 detector x scheduling ablation):
      - `no_filter`: Enqueue every scene FIFO; drop incoming scene if buffer is full.
      - `heuristic` / `edge_ai_fifo`: Filter scenes with `pred_cloud_frac >= threshold`;
        enqueue remaining scenes FIFO and drop incoming scenes if buffer is full.
      - `heuristic_priority` / `edge_ai_priority`: Filter scenes with
        `pred_cloud_frac >= threshold`; maintain a Clear-Scene Priority Queue (lowest
        `pred_cloud_frac` transmitted first; on buffer full, evict the cloudiest buffered
        scene rather than dropping a cleaner capture).
    """
    use_filter = policy != "no_filter"
    use_priority_queue = policy in ("heuristic_priority", "edge_ai_priority")

    ordered_captures = sorted(captures, key=lambda c: c.captured_at_utc)
    ordered_passes = sorted(passes, key=lambda p: p.aos_utc)

    # Merge capture and pass events chronologically
    events: list[tuple[datetime, int, Any]] = []
    for cap in ordered_captures:
        events.append((cap.captured_at_utc, 0, cap))
    for gp in ordered_passes:
        events.append((gp.aos_utc, 1, gp))
    events.sort(key=lambda e: (e[0], e[1]))

    buffer: list[CapturedScene] = []
    buffer_used_mb = 0.0
    peak_buffer_mb = 0.0

    # Track per-scene outcomes
    decisions: dict[str, tuple[DecisionType, str | None]] = {}
    downlinked_scenes: list[CapturedScene] = []
    discarded_scenes: list[CapturedScene] = []
    overflow_scenes: list[CapturedScene] = []
    timeline: list[dict[str, Any]] = []

    for ev_time, ev_kind, payload in events:
        if ev_kind == 0:
            cap: CapturedScene = payload
            # Step 1: Onboard screening decision
            if use_filter and cap.pred_cloud_frac >= cloud_discard_threshold:
                discarded_scenes.append(cap)
                decisions[cap.scene_id] = ("discard", None)
                continue

            # Step 2: Finite onboard buffer admission
            if buffer_used_mb + cap.scene_size_mb <= onboard_buffer_mb + 1e-9:
                buffer.append(cap)
                buffer_used_mb += cap.scene_size_mb
            else:
                if use_priority_queue and buffer:
                    # Evict the cloudiest buffered scene if the incoming scene is cleaner
                    worst_idx = int(np.argmax([s.pred_cloud_frac for s in buffer]))
                    if cap.pred_cloud_frac < buffer[worst_idx].pred_cloud_frac:
                        evicted = buffer.pop(worst_idx)
                        buffer_used_mb -= evicted.scene_size_mb
                        overflow_scenes.append(evicted)
                        decisions[evicted.scene_id] = ("dropped_buffer_overflow", None)
                        buffer.append(cap)
                        buffer_used_mb += cap.scene_size_mb
                    else:
                        overflow_scenes.append(cap)
                        decisions[cap.scene_id] = ("dropped_buffer_overflow", None)
                else:
                    overflow_scenes.append(cap)
                    decisions[cap.scene_id] = ("dropped_buffer_overflow", None)

            peak_buffer_mb = max(peak_buffer_mb, buffer_used_mb)
            timeline.append(
                {
                    "timestamp_utc": ev_time.isoformat(),
                    "event": "capture",
                    "buffer_used_mb": round(buffer_used_mb, 2),
                    "buffered_scenes": len(buffer),
                }
            )
        else:
            gp: GroundPass = payload
            pass_budget_mb = compute_pass_budget_mb(
                gp.duration_sec, downlink_rate_mbps, protocol_overhead
            )
            remaining_mb = pass_budget_mb

            if use_priority_queue:
                # Transmit cleanest scenes first during scarce ground-station contact
                buffer.sort(key=lambda s: (s.pred_cloud_frac, s.captured_at_utc))

            still_buffered: list[CapturedScene] = []
            for scene in buffer:
                if scene.scene_size_mb <= remaining_mb + 1e-9:
                    remaining_mb -= scene.scene_size_mb
                    buffer_used_mb -= scene.scene_size_mb
                    downlinked_scenes.append(scene)
                    decisions[scene.scene_id] = ("downlink", gp.pass_id)
                else:
                    still_buffered.append(scene)
            buffer = still_buffered
            buffer_used_mb = max(0.0, buffer_used_mb)
            timeline.append(
                {
                    "timestamp_utc": ev_time.isoformat(),
                    "event": f"pass:{gp.pass_id}",
                    "buffer_used_mb": round(buffer_used_mb, 2),
                    "buffered_scenes": len(buffer),
                }
            )

    # Scenes still retained in flash buffer at the end of the 14-day window await future passes
    pending_scenes = list(buffer)
    for sc in pending_scenes:
        decisions[sc.scene_id] = ("buffered_pending", None)

    # Compute mission-level metrics
    n_captured = len(ordered_captures)
    n_usable_total = sum(1 for c in ordered_captures if c.gt_cloud_frac <= usable_gt_threshold)
    n_unusable_total = n_captured - n_usable_total

    usable_downlinked = sum(1 for c in downlinked_scenes if c.gt_cloud_frac <= usable_gt_threshold)
    unusable_downlinked = len(downlinked_scenes) - usable_downlinked
    usable_false_discarded = sum(1 for c in discarded_scenes if c.gt_cloud_frac <= usable_gt_threshold)
    usable_overflow_lost = sum(1 for c in overflow_scenes if c.gt_cloud_frac <= usable_gt_threshold)
    usable_pending_in_buffer = sum(
        1 for c in pending_scenes if c.gt_cloud_frac <= usable_gt_threshold
    )

    downlinked_mb = sum(c.scene_size_mb for c in downlinked_scenes)
    total_captured_mb = sum(c.scene_size_mb for c in ordered_captures)

    filter_fdr = (usable_false_discarded / n_usable_total) if n_usable_total > 0 else 0.0
    end_to_end_usable_yield = (usable_downlinked / n_usable_total) if n_usable_total > 0 else 0.0
    false_retain_delivered = (unusable_downlinked / n_unusable_total) if n_unusable_total > 0 else 0.0
    overflow_rate = (len(overflow_scenes) / n_captured) if n_captured > 0 else 0.0
    useful_goodput_100mb = (usable_downlinked / downlinked_mb) * 100.0 if downlinked_mb > 0 else 0.0
    mean_clear_delivered = (
        float(np.mean([1.0 - c.gt_cloud_frac for c in downlinked_scenes]))
        if downlinked_scenes
        else 0.0
    )

    # Build schema-validated Space-to-Ground Handoff records for `vietflood-sar-optical`
    handoff_records: list[SpaceToGroundHandoffRecord] = []
    for cap in ordered_captures:
        dec, pass_id = decisions[cap.scene_id]
        if dec == "downlink":
            action: GroundActionType = (
                "optical_ready" if cap.pred_cloud_frac < cloud_discard_threshold else "sar_fallback"
            )
        elif dec == "discard":
            action = "sar_fallback"
        elif dec == "buffered_pending":
            action = "pending_downlink"
        else:
            action = "retry_capture"

        handoff_records.append(
            SpaceToGroundHandoffRecord(
                scene_id=cap.scene_id,
                captured_at_utc=cap.captured_at_utc,
                bbox_wgs84=cap.bbox_wgs84,
                predicted_cloud_fraction=round(float(np.clip(cap.pred_cloud_frac, 0.0, 1.0)), 4),
                onboard_decision=dec,
                recommended_ground_action=action,
                model_variant=model_variant,
                policy=policy,
                pass_id=pass_id,
            )
        )

    handoff_batch = SpaceToGroundHandoffBatch(
        mission_id=mission_id,
        generated_at_utc=datetime.now(tz=UTC),
        ground_station=ordered_passes[0].ground_station if ordered_passes else "Hanoi-GS",
        records=handoff_records,
    )

    summary: dict[str, Any] = {
        "policy": policy,
        "model_variant": model_variant,
        "downlink_rate_mbps": downlink_rate_mbps,
        "onboard_buffer_mb": onboard_buffer_mb,
        "cloud_discard_threshold": round(cloud_discard_threshold, 3),
        "n_captured": n_captured,
        "n_usable_gt": n_usable_total,
        "n_downlinked": len(downlinked_scenes),
        "n_onboard_discarded": len(discarded_scenes),
        "n_buffer_overflow_dropped": len(overflow_scenes),
        "n_remaining_in_buffer": len(pending_scenes),
        "usable_downlinked": usable_downlinked,
        "usable_false_discarded": usable_false_discarded,
        "usable_overflow_lost": usable_overflow_lost,
        "usable_pending_in_buffer": usable_pending_in_buffer,
        "total_captured_mb": round(total_captured_mb, 2),
        "downlinked_mb": round(downlinked_mb, 2),
        "bandwidth_saved_pct": round(
            100.0 * (1.0 - downlinked_mb / total_captured_mb) if total_captured_mb > 0 else 0.0, 2
        ),
        "peak_buffer_mb": round(peak_buffer_mb, 2),
        "buffer_overflow_rate_pct": round(overflow_rate * 100.0, 2),
        "filter_false_discard_rate": round(filter_fdr, 4),
        "false_retain_delivered_rate": round(false_retain_delivered, 4),
        "end_to_end_usable_yield": round(end_to_end_usable_yield, 4),
        "useful_goodput_per_100mb": round(useful_goodput_100mb, 4),
        "mean_clear_fraction_delivered": round(mean_clear_delivered, 4),
        "sar_fallback_triggers": sum(
            1 for r in handoff_records if r.recommended_ground_action == "sar_fallback"
        ),
    }

    return MissionReplayResult(
        policy=policy,
        model_variant=model_variant,
        summary=summary,
        handoff_batch=handoff_batch,
        buffer_timeline=timeline,
    )


def sweep_mission_pareto(
    captures: list[CapturedScene],
    passes: list[GroundPass],
    policy: PolicyType,
    model_variant: str,
    thresholds: list[float] | None = None,
    downlink_rate_mbps: float = 2.0,
    protocol_overhead: float = 0.15,
    onboard_buffer_mb: float = 256.0,
    usable_gt_threshold: float = 0.35,
) -> list[dict[str, Any]]:
    """Sweep cloud discard threshold to produce Pareto trade-off curves (FDR vs Useful Goodput)."""
    if thresholds is None:
        thresholds = [0.25, 0.35, 0.45, 0.55, 0.60, 0.70, 0.80, 0.90]
    return [
        simulate_downlink_mission(
            captures=captures,
            passes=passes,
            policy=policy,
            model_variant=model_variant,
            downlink_rate_mbps=downlink_rate_mbps,
            protocol_overhead=protocol_overhead,
            onboard_buffer_mb=onboard_buffer_mb,
            cloud_discard_threshold=t,
            usable_gt_threshold=usable_gt_threshold,
        ).summary
        for t in thresholds
    ]
