"""ONNX export, FP16/INT8 quantization, parity verification, and CPU inference wrapper."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quant_pre_process,
    quantize_dynamic,
    quantize_static,
)


class L1CCalibrationReader(CalibrationDataReader):
    """Calibration data reader feeding real 4-band L1C patches for Static INT8 PTQ."""

    def __init__(self, patches: list[np.ndarray], input_name: str = "input") -> None:
        self._input_name = input_name
        self._data = [
            p[np.newaxis, ...].astype(np.float32) if p.ndim == 3 else p.astype(np.float32)
            for p in patches
        ]
        self._iter = iter(self._data)

    def get_next(self) -> dict[str, np.ndarray] | None:
        arr = next(self._iter, None)
        if arr is None:
            return None
        return {self._input_name: arr}

    def rewind(self) -> None:
        self._iter = iter(self._data)


class OnnxCloudPredictor:
    """Lightweight ONNX Runtime CPU predictor for 4-band L1C cloud screening."""

    def __init__(
        self,
        onnx_path: str | Path,
        num_threads: int = 1,
    ) -> None:
        self.onnx_path = Path(onnx_path)
        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = num_threads
        sess_opts.inter_op_num_threads = 1
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(self.onnx_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name
        self.input_dtype = self.session.get_inputs()[0].type

    def predict_logits(self, image_4band: np.ndarray) -> np.ndarray:
        """Run forward pass on a (4, H, W) or (1, 4, H, W) reflectance array."""
        x = image_4band[np.newaxis, ...] if image_4band.ndim == 3 else image_4band
        if "float16" in self.input_dtype:
            x_in = x.astype(np.float16)
        else:
            x_in = x.astype(np.float32)
        logits = self.session.run(None, {self.input_name: x_in})[0]
        return logits.astype(np.float32)

    def predict_4class_mask(self, image_4band: np.ndarray) -> np.ndarray:
        logits = self.predict_logits(image_4band)
        return np.argmax(logits, axis=1)[0].astype(np.uint8)

    def predict_mask(self, image_4band: np.ndarray) -> np.ndarray:
        """Return binary cloud mask (thick=1 | thin=2)."""
        m4 = self.predict_4class_mask(image_4band)
        return ((m4 == 1) | (m4 == 2)).astype(np.uint8)

    def predict_cloud_fraction(self, image_4band: np.ndarray) -> float:
        return float(np.mean(self.predict_mask(image_4band)))


def export_pytorch_to_onnx(
    model: nn.Module,
    onnx_path: str | Path,
    input_shape: tuple[int, int, int, int] = (1, 4, 256, 256),
    opset_version: int = 17,
) -> dict[str, Any]:
    """Export an eval-mode PyTorch model to ONNX FP32 and verify numerical parity."""
    out_path = Path(onnx_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    model_cpu = model.to("cpu").eval()
    rng = np.random.default_rng(42)
    sample_np = rng.uniform(0.02, 0.9, size=input_shape).astype(np.float32)
    sample_t = torch.from_numpy(sample_np)

    with torch.no_grad():
        pt_out = model_cpu(sample_t).numpy()

    torch.onnx.export(
        model_cpu,
        (sample_t,),
        str(out_path),
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
        dynamo=False,
    )
    onnx_model = onnx.load(str(out_path))
    onnx.checker.check_model(onnx_model)

    predictor = OnnxCloudPredictor(out_path, num_threads=1)
    ort_out = predictor.predict_logits(sample_np)
    max_abs_diff = float(np.max(np.abs(pt_out - ort_out)))
    mean_abs_diff = float(np.mean(np.abs(pt_out - ort_out)))
    argmax_match = float(np.mean(np.argmax(pt_out, axis=1) == np.argmax(ort_out, axis=1)))

    return {
        "onnx_path": str(out_path),
        "opset_version": opset_version,
        "size_mb": round(out_path.stat().st_size / (1024.0 * 1024.0), 3),
        "max_abs_diff": round(max_abs_diff, 6),
        "mean_abs_diff": round(mean_abs_diff, 6),
        "argmax_agreement": round(argmax_match, 6),
    }


def _convert_onnx_fp16(src_path: Path, dst_path: Path) -> bool:
    """Convert FP32 ONNX model to FP16 keeping I/O float32 for drop-in inference compatibility."""
    try:
        from onnxruntime.transformers import float16 as ort_fp16

        model = onnx.load(str(src_path))
        model_fp16 = ort_fp16.convert_float_to_float16(model, keep_io_types=True)
        onnx.save(model_fp16, str(dst_path))
        return True
    except Exception:  # noqa: BLE001
        return False


def quantize_onnx_variants(
    fp32_onnx_path: str | Path,
    calib_patches: list[np.ndarray],
    out_dir: str | Path,
    stem: str = "mobilenetv2_lite_unet",
) -> dict[str, Path]:
    """Generate FP16 (if supported), Dynamic INT8, and Static INT8 (QDQ) ONNX variants."""
    src = Path(fp32_onnx_path)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    prepped = out / f"{stem}_prepped.onnx"
    quant_pre_process(
        input_model_path=str(src),
        output_model_path=str(prepped),
        skip_symbolic_shape=False,
    )

    variants: dict[str, Path] = {"fp32": src}

    # Optional FP16 conversion (keep FP32 I/O)
    fp16_path = out / f"{stem}_fp16.onnx"
    if _convert_onnx_fp16(src, fp16_path):
        # Verify ORT CPU can run it cleanly
        try:
            pred_fp16 = OnnxCloudPredictor(fp16_path, num_threads=1)
            _ = pred_fp16.predict_logits(calib_patches[0])
            variants["fp16"] = fp16_path
        except Exception:  # noqa: BLE001
            fp16_path.unlink(missing_ok=True)

    # Dynamic INT8 (weight quantization — zero calibration needed)
    dyn_path = out / f"{stem}_dynamic_int8.onnx"
    quantize_dynamic(
        model_input=str(prepped),
        model_output=str(dyn_path),
        weight_type=QuantType.QUInt8,
    )
    variants["dynamic_int8"] = dyn_path

    # Static INT8 QDQ (activation + weight quantization calibrated on real L1C val patches)
    static_path = out / f"{stem}_static_int8.onnx"
    reader = L1CCalibrationReader(calib_patches, input_name="input")
    quantize_static(
        model_input=str(prepped),
        model_output=str(static_path),
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        calibrate_method=CalibrationMethod.MinMax,
        per_channel=True,
    )
    variants["static_int8"] = static_path

    # Clean up intermediate preprocessed file
    prepped.unlink(missing_ok=True)
    return variants
