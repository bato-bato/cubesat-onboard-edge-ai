"""Standalone resource-capped CPU-only ONNX Runtime benchmark.

Designed to run inside `Dockerfile.bench` under `--cpus=1.0 --memory=512m` (x86_64 Linux)
to measure relative FP32 vs INT8 latency speedup and peak RSS memory footprint.

Caveat: This is a resource-capped host CPU benchmark — NOT a flight OBC hardware
equivalent, and intentionally does NOT fabricate spacecraft mWh energy numbers.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import psutil


def benchmark_model(
    onnx_path: Path,
    warmup: int = 10,
    runs: int = 50,
    num_threads: int = 1,
) -> dict[str, Any]:
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = num_threads
    sess_opts.inter_op_num_threads = 1
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    proc = psutil.Process(os.getpid())
    rss_before = proc.memory_info().rss / (1024.0 * 1024.0)

    sess = ort.InferenceSession(
        str(onnx_path),
        sess_options=sess_opts,
        providers=["CPUExecutionProvider"],
    )
    inp = sess.get_inputs()[0]
    dtype = np.float16 if "float16" in inp.type else np.float32
    rng = np.random.default_rng(42)
    x = rng.uniform(0.05, 0.85, size=(1, 4, 256, 256)).astype(dtype)

    peak_rss = proc.memory_info().rss / (1024.0 * 1024.0)
    for _ in range(warmup):
        _ = sess.run(None, {inp.name: x})
        peak_rss = max(peak_rss, proc.memory_info().rss / (1024.0 * 1024.0))

    latencies_ms: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        _ = sess.run(None, {inp.name: x})
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        peak_rss = max(peak_rss, proc.memory_info().rss / (1024.0 * 1024.0))

    mean_ms = float(np.mean(latencies_ms))
    p50_ms = float(np.percentile(latencies_ms, 50))
    p95_ms = float(np.percentile(latencies_ms, 95))

    return {
        "file": onnx_path.name,
        "size_mb": round(onnx_path.stat().st_size / (1024.0 * 1024.0), 3),
        "p50_ms": round(p50_ms, 2),
        "p95_ms": round(p95_ms, 2),
        "mean_ms": round(mean_ms, 2),
        "throughput_tiles_per_sec": round(1000.0 / mean_ms, 2),
        "rss_before_mb": round(rss_before, 2),
        "peak_rss_mb": round(peak_rss, 2),
    }


def _benchmark_in_isolated_subprocess(
    onnx_path: Path,
    warmup: int,
    runs: int,
    threads: int,
) -> dict[str, Any]:
    """Run `benchmark_model` inside a fresh Python process to avoid allocator RSS bleed."""
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--single-model",
        str(onnx_path),
        "--warmup",
        str(warmup),
        "--runs",
        str(runs),
        "--threads",
        str(threads),
    ]
    proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
    # Parse the last non-empty JSON line emitted by the worker subprocess
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    return dict(json.loads(lines[-1]))


def main() -> None:
    parser = argparse.ArgumentParser(description="CPU-only resource-capped ONNX benchmark.")
    parser.add_argument("--onnx-dir", type=str, default="/models")
    parser.add_argument("--out-json", type=str, default="/reports/docker_cpu_benchmark.json")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--runs", type=int, default=50)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--env-label", type=str, default="docker_1cpu_512mb_x86_64")
    parser.add_argument(
        "--single-model",
        type=str,
        default=None,
        help="Internal worker mode: benchmark a single ONNX file in this process and emit JSON.",
    )
    args = parser.parse_args()

    if args.single_model is not None:
        res = benchmark_model(
            Path(args.single_model),
            warmup=args.warmup,
            runs=args.runs,
            num_threads=args.threads,
        )
        print(json.dumps(res))
        return

    onnx_dir = Path(args.onnx_dir)
    variant_order = [
        ("fp32", "mobilenetv2_lite_unet_fp32.onnx"),
        ("fp16", "mobilenetv2_lite_unet_fp16.onnx"),
        ("dynamic_int8", "mobilenetv2_lite_unet_dynamic_int8.onnx"),
        ("static_int8", "mobilenetv2_lite_unet_static_int8.onnx"),
    ]

    results: dict[str, Any] = {
        "environment": {
            "label": args.env_label,
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "onnxruntime": ort.__version__,
            "intra_op_threads": args.threads,
            "process_isolation": "fresh_subprocess_per_variant",
            "caveat": (
                "Resource-capped CPU-only host benchmark measuring relative ONNX/INT8 speedup "
                "and isolated per-process peak RSS memory footprint. Not hardware-equivalent to "
                "flight CubeSat OBC; spacecraft mWh energy is intentionally not fabricated from "
                "x86 CPU measurements."
            ),
        },
        "benchmarks": {},
    }

    fp32_p50: float | None = None
    for name, fname in variant_order:
        p = onnx_dir / fname
        if not p.exists():
            continue
        res = _benchmark_in_isolated_subprocess(
            p, warmup=args.warmup, runs=args.runs, threads=args.threads
        )
        if name == "fp32":
            fp32_p50 = float(res["p50_ms"])
        res["speedup_vs_fp32"] = round((fp32_p50 / float(res["p50_ms"])) if fp32_p50 else 1.0, 2)
        results["benchmarks"][name] = res
        print(
            f"[{name:12s}] size={res['size_mb']:.3f} MB | p50={res['p50_ms']:.2f} ms | "
            f"p95={res['p95_ms']:.2f} ms | speedup={res['speedup_vs_fp32']:.2f}x | "
            f"rss_before={res['rss_before_mb']:.1f} MB | peak_rss={res['peak_rss_mb']:.1f} MB"
        )

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Saved benchmark report to {out_p}")


if __name__ == "__main__":
    main()
