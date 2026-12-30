"""Vietnam seasonal Sentinel-2 L1C STAC metadata fetcher (free, no-auth AWS Earth Search)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from pystac_client import Client

EARTH_SEARCH_STAC_URL = "https://earth-search.aws.element84.com/v1"

VIETNAM_REGIONS: dict[str, tuple[float, float, float, float]] = {
    "north_red_river_hanoi": (105.3, 20.5, 106.5, 21.5),
    "central_hue_danang": (107.2, 15.8, 108.5, 16.8),
    "south_mekong_delta": (105.2, 9.5, 106.4, 10.6),
}


def fetch_vietnam_stac_l1c_stats(
    datetime_range: str = "2026-01-01/2026-12-15",
    max_items_per_region: int = 80,
    out_json: str | Path | None = None,
) -> dict[str, Any]:
    """Query public Sentinel-2 L1C STAC metadata across 3 Vietnam regions to audit real cloud cover."""
    catalog = Client.open(EARTH_SEARCH_STAC_URL)
    all_records: list[dict[str, Any]] = []
    region_summaries: dict[str, Any] = {}

    for region_name, bbox in VIETNAM_REGIONS.items():
        search = catalog.search(
            collections=["sentinel-2-l1c"],
            bbox=list(bbox),
            datetime=datetime_range,
            max_items=max_items_per_region,
        )
        items = list(search.items())
        ccs: list[float] = []
        for it in items:
            cc = it.properties.get("eo:cloud_cover")
            if cc is None or it.datetime is None:
                continue
            cc_f = float(cc)
            ccs.append(cc_f)
            all_records.append(
                {
                    "id": it.id,
                    "region": region_name,
                    "datetime": it.datetime.isoformat(),
                    "month": it.datetime.month,
                    "season": "monsoon_may_oct" if 5 <= it.datetime.month <= 10 else "dry_nov_apr",
                    "cloud_cover_pct": round(cc_f, 2),
                }
            )
        if ccs:
            arr = np.array(ccs, dtype=np.float64)
            region_summaries[region_name] = {
                "bbox_wgs84": list(bbox),
                "n_scenes": len(ccs),
                "mean_cloud_cover_pct": round(float(np.mean(arr)), 2),
                "median_cloud_cover_pct": round(float(np.median(arr)), 2),
                "pct_scenes_over_60_cloud": round(float(np.mean(arr >= 60.0) * 100.0), 1),
                "pct_scenes_under_35_cloud": round(float(np.mean(arr <= 35.0) * 100.0), 1),
            }

    all_cc = np.array([r["cloud_cover_pct"] for r in all_records], dtype=np.float64)
    monsoon_cc = np.array(
        [r["cloud_cover_pct"] for r in all_records if r["season"] == "monsoon_may_oct"],
        dtype=np.float64,
    )
    dry_cc = np.array(
        [r["cloud_cover_pct"] for r in all_records if r["season"] == "dry_nov_apr"],
        dtype=np.float64,
    )

    stats: dict[str, Any] = {
        "stac_endpoint": EARTH_SEARCH_STAC_URL,
        "collection": "sentinel-2-l1c",
        "datetime_range": datetime_range,
        "total_scenes_queried": len(all_records),
        "overall_mean_cloud_cover_pct": round(float(np.mean(all_cc)), 2) if len(all_cc) else 0.0,
        "overall_median_cloud_cover_pct": round(float(np.median(all_cc)), 2) if len(all_cc) else 0.0,
        "monsoon_may_oct_mean_cloud_pct": (
            round(float(np.mean(monsoon_cc)), 2) if len(monsoon_cc) else 0.0
        ),
        "dry_nov_apr_mean_cloud_pct": round(float(np.mean(dry_cc)), 2) if len(dry_cc) else 0.0,
        "by_region": region_summaries,
    }

    if out_json is not None:
        out_p = Path(out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")

    return stats
