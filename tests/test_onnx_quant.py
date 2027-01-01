"""Unit tests for ONNX FP32 export parity and Dynamic/Static INT8 quantization."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from cubesat_edge.edge.onnx_quant import (
    OnnxCloudPredictor,
    export_pytorch_to_onnx,
    quantize_onnx_variants,
)
from cubesat_edge.models.tiny_unet import build_model


def test_onnx_export_parity_and_int8_quantization(tmp_path: Path) -> None:
    model = build_model("tiny_depthwise_unet", in_channels=4, num_classes=4, pretrained=False)
    fp32_path = tmp_path / "tiny_fp32.onnx"

    parity = export_pytorch_to_onnx(model, fp32_path, input_shape=(1, 4, 64, 64))
    assert parity["max_abs_diff"] < 1e-3
    assert parity["argmax_agreement"] > 0.999

    rng = np.random.default_rng(7)
    calib = [rng.uniform(0.05, 0.85, size=(4, 64, 64)).astype(np.float32) for _ in range(4)]
    variants = quantize_onnx_variants(fp32_path, calib, tmp_path, stem="tiny")

    assert "dynamic_int8" in variants and variants["dynamic_int8"].exists()
    assert "static_int8" in variants and variants["static_int8"].exists()
    # INT8 weights must be significantly smaller than FP32
    assert variants["static_int8"].stat().st_size < fp32_path.stat().st_size * 0.65

    pred = OnnxCloudPredictor(variants["static_int8"], num_threads=1)
    mask = pred.predict_mask(calib[0])
    assert mask.shape == (64, 64)
    assert set(np.unique(mask).tolist()).issubset({0, 1})
    cf = pred.predict_cloud_fraction(calib[0])
    assert 0.0 <= cf <= 1.0


def test_benchmark_onnx_cpu_isolated_subprocess_runner(tmp_path: Path) -> None:
    import json
    import subprocess
    import sys

    repo_root = Path(__file__).resolve().parents[1]
    model = build_model("tiny_depthwise_unet", in_channels=4, num_classes=4, pretrained=False)
    fp32_path = tmp_path / "mobilenetv2_lite_unet_fp32.onnx"
    export_pytorch_to_onnx(model, fp32_path, input_shape=(1, 4, 256, 256))

    out_json = tmp_path / "bench.json"
    subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts" / "benchmark_onnx_cpu.py"),
            "--onnx-dir",
            str(tmp_path),
            "--out-json",
            str(out_json),
            "--warmup",
            "1",
            "--runs",
            "2",
            "--threads",
            "1",
        ],
        check=True,
    )
    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["environment"]["process_isolation"] == "fresh_subprocess_per_variant"
    fp32_bench = report["benchmarks"]["fp32"]
    assert fp32_bench["p50_ms"] > 0.0
    assert fp32_bench["peak_rss_mb"] >= fp32_bench["rss_before_mb"] > 0.0
