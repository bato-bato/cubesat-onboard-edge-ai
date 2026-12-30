"""CLI script to download and audit the 4-band CloudSEN12+ L1C dataset subset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from cubesat_edge.config import load_config
from cubesat_edge.data.cloudsen12 import prepare_cloudsen12_subset


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare CloudSEN12+ L1C 4-band subset.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--out-dir", type=str, default="data/cloudsen12_l1c_4band")
    parser.add_argument("--audit-out", type=str, default="reports/dataset_audit.json")
    parser.add_argument("--train-count", type=int, default=320)
    parser.add_argument("--val-count", type=int, default=80)
    parser.add_argument("--test-count", type=int, default=100)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    cfg = load_config(args.config)
    manifest, audit = prepare_cloudsen12_subset(
        config=cfg.data,
        output_dir=Path(args.out_dir),
        audit_report_path=Path(args.audit_out),
        train_count=args.train_count,
        val_count=args.val_count,
        test_count=args.test_count,
        include_vietnam_holdout=True,
        max_workers=args.workers,
    )
    print(f"Prepared {len(manifest)} 4-band L1C patches.")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
