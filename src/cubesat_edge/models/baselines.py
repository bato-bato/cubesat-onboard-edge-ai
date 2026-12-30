"""Low-compute baselines (No Filter & RGB-NIR Heuristic) for fair Edge AI benchmarking."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class HeuristicParams:
    """Tunable parameters for the fast RGB+NIR cloud screening heuristic."""

    brightness_thresh: float = 0.26
    blue_min_thresh: float = 0.22
    whiteness_max: float = 0.35
    ndvi_max: float = 0.28


class NoFilterBaseline:
    """Baseline 1: Transmit every captured scene without onboard screening (FIFO)."""

    name: str = "no_filter"

    def predict_mask(self, image_4band: np.ndarray) -> np.ndarray:
        """Predict all-clear (0) binary cloud mask of shape (H, W)."""
        _, h, w = image_4band.shape
        return np.zeros((h, w), dtype=np.uint8)

    def predict_cloud_fraction(self, image_4band: np.ndarray) -> float:
        return 0.0


class RGBNIRHeuristicDetector:
    """Baseline 2: Near-zero-compute physical brightness/whiteness/NDVI heuristic on RGB+NIR.

    Expects (4, H, W) float32 TOA reflectance ordered as (B02=Blue, B03=Green, B04=Red, B08=NIR).
    A pixel is flagged as cloud when:
      1. Visible brightness `mean(B02, B03, B04) >= brightness_thresh`, AND
      2. Blue reflectance `B02 >= blue_min_thresh` (suppresses reddish bare soil/sand), AND
      3. Spectral whiteness `max(|RGB - mean_rgb|) / (mean_rgb + eps) <= whiteness_max`, AND
      4. `NDVI = (NIR - Red) / (NIR + Red + eps) <= ndvi_max` (suppresses bright vegetation).
    """

    name: str = "rgb_nir_heuristic"

    def __init__(self, params: HeuristicParams | None = None) -> None:
        self.params = params or HeuristicParams()

    def predict_mask(self, image_4band: np.ndarray) -> np.ndarray:
        """Return binary cloud mask (0=clear, 1=cloud) of shape (H, W)."""
        if image_4band.ndim != 3 or image_4band.shape[0] != 4:
            raise ValueError(f"Expected (4, H, W) RGB+NIR patch, got {image_4band.shape}")

        blue = image_4band[0]
        green = image_4band[1]
        red = image_4band[2]
        nir = image_4band[3]

        eps = 1e-6
        mean_rgb = (blue + green + red) / 3.0
        max_dev = np.maximum(
            np.maximum(np.abs(blue - mean_rgb), np.abs(green - mean_rgb)),
            np.abs(red - mean_rgb),
        )
        whiteness = max_dev / (mean_rgb + eps)
        ndvi = (nir - red) / (nir + red + eps)

        is_cloud = (
            (mean_rgb >= self.params.brightness_thresh)
            & (blue >= self.params.blue_min_thresh)
            & (whiteness <= self.params.whiteness_max)
            & (ndvi <= self.params.ndvi_max)
        )
        return is_cloud.astype(np.uint8)

    def predict_cloud_fraction(self, image_4band: np.ndarray) -> float:
        return float(np.mean(self.predict_mask(image_4band)))

    @classmethod
    def calibrate(
        cls,
        images: list[np.ndarray],
        gt_binary_masks: list[np.ndarray],
    ) -> tuple[RGBNIRHeuristicDetector, dict[str, float]]:
        """Grid-search thresholds on the validation split to maximize binary Cloud IoU.

        Ensures the heuristic baseline is genuinely strong rather than a strawman.
        """
        best_iou = -1.0
        best_params = HeuristicParams()

        for bright in (0.20, 0.24, 0.28, 0.32, 0.36):
            for blue_min in (0.16, 0.20, 0.24, 0.28):
                if blue_min > bright + 0.02:
                    continue
                for white_max in (0.25, 0.35, 0.45):
                    for ndvi_max in (0.20, 0.30):
                        cand = HeuristicParams(
                            brightness_thresh=bright,
                            blue_min_thresh=blue_min,
                            whiteness_max=white_max,
                            ndvi_max=ndvi_max,
                        )
                        det = cls(cand)
                        tp = fp = fn = 0
                        for img, gt in zip(images, gt_binary_masks, strict=True):
                            pred = det.predict_mask(img)
                            tp += int(np.sum((pred == 1) & (gt == 1)))
                            fp += int(np.sum((pred == 1) & (gt == 0)))
                            fn += int(np.sum((pred == 0) & (gt == 1)))
                        iou = tp / (tp + fp + fn + 1e-9)
                        if iou > best_iou:
                            best_iou = iou
                            best_params = cand

        return cls(best_params), {
            **asdict(best_params),
            "val_cloud_iou": round(float(best_iou), 4),
        }
