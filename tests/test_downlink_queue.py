"""Unit tests for onboard buffer, clear-scene priority queue, and Space-to-Ground handoff."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from cubesat_edge.sim.downlink_queue import (
    CapturedScene,
    simulate_downlink_mission,
    sweep_mission_pareto,
)
from cubesat_edge.sim.orbit import GroundPass


def _make_pass(idx: int, start: datetime, cap_mb: float = 50.0) -> GroundPass:
    # duration chosen so compute_pass_budget_mb(dur, 2.0, 0.15) ~= cap_mb
    dur = (cap_mb * 8.0) / (2.0 * 0.85)
    return GroundPass(
        pass_id=f"HN-PASS-{idx:03d}",
        ground_station="Hanoi-GS",
        aos_utc=start,
        max_elev_utc=start + timedelta(seconds=dur / 2),
        los_utc=start + timedelta(seconds=dur),
        duration_sec=dur,
        max_elevation_deg=35.0,
        sunlit_at_culmination=True,
        downlink_capacity_mb=cap_mb,
    )


def test_priority_queue_transmits_clearest_and_evicts_cloudiest_on_overflow() -> None:
    t0 = datetime(2026, 7, 1, 0, 0, 0, tzinfo=UTC)
    # Buffer fits only 2 scenes (100 MB), 4 scenes captured before a single 50 MB pass!
    captures = [
        CapturedScene("c_cloudy_1", t0 + timedelta(hours=1), (105.0, 20.0, 106.0, 21.0), 0.55, 0.55, 50.0),
        CapturedScene("c_cloudy_2", t0 + timedelta(hours=2), (105.0, 20.0, 106.0, 21.0), 0.50, 0.50, 50.0),
        CapturedScene("c_clear_best", t0 + timedelta(hours=3), (105.0, 20.0, 106.0, 21.0), 0.05, 0.05, 50.0),
        CapturedScene("c_overcast", t0 + timedelta(hours=4), (105.0, 20.0, 106.0, 21.0), 0.90, 0.90, 50.0),
    ]
    passes = [_make_pass(1, t0 + timedelta(hours=5), cap_mb=55.0)]

    nf = simulate_downlink_mission(
        captures, passes, policy="no_filter", model_variant="none",
        downlink_rate_mbps=2.0, onboard_buffer_mb=100.0,
    )
    pq = simulate_downlink_mission(
        captures, passes, policy="edge_ai_priority", model_variant="test_int8",
        downlink_rate_mbps=2.0, onboard_buffer_mb=100.0, cloud_discard_threshold=0.60,
    )

    # Under No Filter FIFO, the 2 cloudy scenes fill the 100 MB buffer, dropping c_clear_best!
    assert nf.summary["usable_downlinked"] == 0
    assert nf.summary["n_buffer_overflow_dropped"] == 2

    # Under Edge AI Priority Queue, c_overcast is filtered out (sar_fallback),
    # c_clear_best evicts c_cloudy_1, and c_clear_best is downlinked FIRST!
    assert pq.summary["usable_downlinked"] == 1
    assert pq.summary["sar_fallback_triggers"] == 1
    rec_map = {r.scene_id: r for r in pq.handoff_batch.records}
    assert rec_map["c_clear_best"].onboard_decision == "downlink"
    assert rec_map["c_clear_best"].recommended_ground_action == "optical_ready"
    assert rec_map["c_overcast"].onboard_decision == "discard"
    assert rec_map["c_overcast"].recommended_ground_action == "sar_fallback"


def test_pareto_sweep_returns_all_thresholds() -> None:
    t0 = datetime(2026, 7, 1, 0, 0, 0, tzinfo=UTC)
    captures = [
        CapturedScene(f"scene_{i}", t0 + timedelta(hours=i + 1), (105.0, 20.0, 106.0, 21.0), i * 0.2, i * 0.2, 20.0)
        for i in range(5)
    ]
    passes = [_make_pass(1, t0 + timedelta(hours=10), cap_mb=200.0)]
    pts = sweep_mission_pareto(
        captures, passes, policy="edge_ai_priority", model_variant="m", thresholds=[0.30, 0.60, 0.85]
    )
    assert len(pts) == 3
    assert pts[0]["filter_false_discard_rate"] >= pts[2]["filter_false_discard_rate"]
    assert pts[0]["n_onboard_discarded"] >= pts[2]["n_onboard_discarded"]
    assert pts[2]["end_to_end_usable_yield"] == pytest.approx(1.0)


def test_2x2_ablation_policies_and_buffered_pending_handoff_parity() -> None:
    t0 = datetime(2026, 7, 1, 0, 0, 0, tzinfo=UTC)
    # 3 captures fit inside 150 MB buffer, but pass only holds 1 scene (50 MB) -> 2 remain pending!
    captures = [
        CapturedScene("s_cloudy", t0 + timedelta(hours=1), (105.0, 20.0, 106.0, 21.0), 0.55, 0.55, 50.0),
        CapturedScene("s_clear", t0 + timedelta(hours=2), (105.0, 20.0, 106.0, 21.0), 0.05, 0.05, 50.0),
        CapturedScene("s_mid", t0 + timedelta(hours=3), (105.0, 20.0, 106.0, 21.0), 0.30, 0.30, 50.0),
    ]
    passes = [_make_pass(1, t0 + timedelta(hours=4), cap_mb=55.0)]

    heur_fifo = simulate_downlink_mission(
        captures, passes, policy="heuristic", model_variant="heur",
        downlink_rate_mbps=2.0, onboard_buffer_mb=150.0,
    )
    heur_pq = simulate_downlink_mission(
        captures, passes, policy="heuristic_priority", model_variant="heur",
        downlink_rate_mbps=2.0, onboard_buffer_mb=150.0,
    )
    ai_fifo = simulate_downlink_mission(
        captures, passes, policy="edge_ai_fifo", model_variant="ai",
        downlink_rate_mbps=2.0, onboard_buffer_mb=150.0,
    )

    # FIFO transmits s_cloudy first; Priority Queue transmits s_clear first
    assert heur_fifo.summary["usable_downlinked"] == 0
    assert ai_fifo.summary["usable_downlinked"] == 0
    assert heur_pq.summary["usable_downlinked"] == 1

    # End-of-window buffered scenes must be labeled buffered_pending, NOT dropped_buffer_overflow
    assert heur_pq.summary["n_buffer_overflow_dropped"] == 0
    assert heur_pq.summary["n_remaining_in_buffer"] == 2
    assert heur_pq.summary["usable_overflow_lost"] == 0
    assert heur_pq.summary["usable_pending_in_buffer"] == 1

    decisions = [r.onboard_decision for r in heur_pq.handoff_batch.records]
    actions = [r.recommended_ground_action for r in heur_pq.handoff_batch.records]
    assert decisions.count("dropped_buffer_overflow") == heur_pq.summary["n_buffer_overflow_dropped"]
    assert decisions.count("buffered_pending") == heur_pq.summary["n_remaining_in_buffer"]
    assert actions.count("pending_downlink") == 2

    # Verify protocol_overhead is forwarded through sweep_mission_pareto
    low_oh = sweep_mission_pareto(
        captures, passes, policy="heuristic_priority", model_variant="heur",
        thresholds=[0.60], protocol_overhead=0.0, onboard_buffer_mb=150.0,
    )[0]
    high_oh = sweep_mission_pareto(
        captures, passes, policy="heuristic_priority", model_variant="heur",
        thresholds=[0.60], protocol_overhead=0.75, onboard_buffer_mb=150.0,
    )[0]
    assert low_oh["n_downlinked"] >= high_oh["n_downlinked"]
    assert high_oh["n_downlinked"] == 0
