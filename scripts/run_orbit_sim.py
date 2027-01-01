"""Generate 14-day LEO CubeSat orbit & Hanoi ground-station pass schedule and plots."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import matplotlib
import pandas as pd

from cubesat_edge.config import load_config
from cubesat_edge.sim.orbit import simulate_hanoi_passes

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def plot_hanoi_passes(
    df: pd.DataFrame,
    out_path: Path,
    downlink_rate_mbps: float = 2.0,
    protocol_overhead: float = 0.15,
) -> None:
    if df.empty:
        return
    work = df.copy()
    work["aos_dt"] = pd.to_datetime(work["aos_utc"])
    work["day"] = work["aos_dt"].dt.strftime("%m-%d")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.2))

    # Left: Daily downlink capacity & pass count
    daily = work.groupby("day", sort=True).agg(
        capacity_mb=("downlink_capacity_mb", "sum"),
        passes=("pass_id", "count"),
    )
    ax1.bar(daily.index, daily["capacity_mb"], color="#1f77b4", alpha=0.85)
    ax1.set_title(
        f"Daily Downlink Budget over Hanoi-GS "
        f"({downlink_rate_mbps:g} Mbps, {protocol_overhead * 100:.0f}% overhead)",
        fontsize=10,
    )
    ax1.set_ylabel("Usable Downlink Capacity (MB / day)")
    ax1.set_xlabel("UTC Date")
    ax1.tick_params(axis="x", rotation=45)
    ax1.grid(axis="y", alpha=0.3)

    # Right: Pass duration vs max elevation
    colors = ["#f59e0b" if s else "#334155" for s in work["sunlit_at_culmination"]]
    ax2.scatter(work["max_elevation_deg"], work["duration_sec"] / 60.0, c=colors, s=48, alpha=0.85)
    ax2.set_title("Hanoi Pass Duration vs Max Elevation (Gold=Sunlit, Dark=Eclipse)", fontsize=10)
    ax2.set_xlabel("Max Elevation Angle (deg)")
    ax2.set_ylabel("Contact Duration (min)")
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulate 14-day LEO CubeSat passes over Hanoi.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--csv-out", type=str, default="reports/hanoi_passes_14d.csv")
    parser.add_argument("--summary-out", type=str, default="reports/orbit_summary_14d.json")
    parser.add_argument("--fig-out", type=str, default="reports/figures/hanoi_14d_passes.png")
    args = parser.parse_args()

    cfg = load_config(args.config)
    res = simulate_hanoi_passes(
        config=cfg.orbit,
        start_utc=datetime(2026, 7, 1, 0, 0, 0, tzinfo=UTC),
        downlink_rate_mbps=cfg.downlink.downlink_rate_mbps,
        protocol_overhead=cfg.downlink.protocol_overhead,
    )

    df = res.passes_dataframe()
    csv_path = Path(args.csv_out)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)

    summary = res.summary_dict()
    sum_path = Path(args.summary_out)
    sum_path.parent.mkdir(parents=True, exist_ok=True)
    sum_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    plot_hanoi_passes(
        df,
        Path(args.fig_out),
        downlink_rate_mbps=cfg.downlink.downlink_rate_mbps,
        protocol_overhead=cfg.downlink.protocol_overhead,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
