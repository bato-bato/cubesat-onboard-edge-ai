"""CloudSEN12+ Level-1C 4-band (RGB+NIR) dataset preparation and PyTorch Dataset."""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import rasterio
import torch
from rasterio.enums import Resampling
from torch.utils.data import Dataset, get_worker_info

from cubesat_edge.config import ALLOWED_CUBESAT_BANDS, DataConfig
from cubesat_edge.data.degradation import CubeSatDegradation

# Exact 1-indexed Sentinel-2 L1C band indices inside CloudSEN12+ rasters:
# ('B01','B02','B03','B04','B05','B06','B07','B08','B8A','B09','B10','B11','B12')
BAND_TO_RASTERIO_INDEX: dict[str, int] = {
    "B02": 2,  # Blue (10m)
    "B03": 3,  # Green (10m)
    "B04": 4,  # Red (10m)
    "B08": 8,  # NIR (10m)
}

CLASS_NAMES: dict[int, str] = {
    0: "clear",
    1: "thick_cloud",
    2: "thin_cloud",
    3: "cloud_shadow",
}


def validate_cubesat_bands(bands: tuple[str, ...]) -> list[int]:
    """Return 1-indexed rasterio band indices while strictly forbidding SWIR/Cirrus bands."""
    forbidden = {"B09", "B10", "B11", "B12"}
    leaked = forbidden.intersection(bands)
    if leaked:
        raise ValueError(f"SWIR/Cirrus band leakage detected: {sorted(leaked)}")
    if not set(bands).issubset(set(ALLOWED_CUBESAT_BANDS)):
        raise ValueError(f"Unsupported bands: {bands}; allowed: {ALLOWED_CUBESAT_BANDS}")
    return [BAND_TO_RASTERIO_INDEX[b] for b in bands]


def cloud_fraction_from_mask(mask: np.ndarray, include_shadow: bool = False) -> float:
    """Compute cloud coverage fraction in [0, 1] from a CloudSEN12 4-class mask."""
    if include_shadow:
        cloudy = (mask == 1) | (mask == 2) | (mask == 3)
    else:
        cloudy = (mask == 1) | (mask == 2)
    return float(np.mean(cloudy))


def _stratified_select(
    df: pd.DataFrame,
    n_samples: int,
    seed: int,
) -> pd.DataFrame:
    """Stratified selection across 4 cloud-cover strata to keep clear/cloudy balance."""
    if len(df) <= n_samples:
        return df.copy()

    work = df.copy()
    cloud_pct = work["thick_percentage"].fillna(0) + work["thin_percentage"].fillna(0)
    work["_stratum"] = pd.cut(
        cloud_pct.clip(0, 100),
        bins=[-1, 15, 45, 75, 101],
        labels=["clear", "partly", "mostly", "overcast"],
    )

    rng = np.random.default_rng(seed)
    per_bin = max(1, n_samples // 4)
    chosen_indices: list[Any] = []
    for stratum in ["clear", "partly", "mostly", "overcast"]:
        bucket = work[work["_stratum"] == stratum]
        take = min(len(bucket), per_bin)
        if take > 0:
            picked = rng.choice(bucket.index.to_numpy(), size=take, replace=False)
            chosen_indices.extend(picked.tolist())

    remaining = n_samples - len(chosen_indices)
    if remaining > 0:
        pool = work.drop(index=chosen_indices)
        take = min(len(pool), remaining)
        if take > 0:
            picked = rng.choice(pool.index.to_numpy(), size=take, replace=False)
            chosen_indices.extend(picked.tolist())

    return df.loc[chosen_indices].copy()


def _download_single_patch(
    ds: Any,
    row_idx: int,
    sample_id: str,
    split_name: str,
    band_indices: list[int],
    expected_bands: tuple[str, ...],
    patch_size: int,
    out_dir: Path,
    meta: dict[str, Any],
    retries: int = 3,
) -> dict[str, Any] | None:
    """Resolve subfile VSI path and fetch only the 4 requested L1C bands + mask."""
    out_path = out_dir / split_name / f"{sample_id}.npz"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if out_path.exists():
        loaded = np.load(out_path)
        mask = loaded["mask"]
        return _build_manifest_row(sample_id, split_name, out_path, mask, meta)

    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            sub = ds.read(row_idx)
            img_vsi_path = str(sub.read(0))
            mask_vsi_path = str(sub.read(1))

            with rasterio.open(img_vsi_path) as src:
                if src.descriptions and all(src.descriptions):
                    actual = tuple(src.descriptions[idx - 1] for idx in band_indices)
                    if actual != expected_bands:
                        raise ValueError(
                            f"Band mismatch for {sample_id}: expected {expected_bands}, got {actual}"
                        )
                img = src.read(
                    band_indices,
                    out_shape=(len(band_indices), patch_size, patch_size),
                    resampling=Resampling.bilinear,
                ).astype(np.uint16)

            with rasterio.open(mask_vsi_path) as msrc:
                mask = msrc.read(
                    1,
                    out_shape=(patch_size, patch_size),
                    resampling=Resampling.nearest,
                ).astype(np.uint8)

            unique_vals = set(np.unique(mask).tolist())
            if not unique_vals.issubset({0, 1, 2, 3}):
                raise ValueError(
                    f"Unexpected mask values {sorted(unique_vals)} for {sample_id}; expected subset of {{0,1,2,3}}"
                )

            expected_cloud = (
                float(meta.get("thick_percentage", 0)) + float(meta.get("thin_percentage", 0))
            ) / 100.0
            actual_cloud = cloud_fraction_from_mask(mask, include_shadow=False)
            if abs(actual_cloud - expected_cloud) > 0.06:
                raise ValueError(
                    f"Row/mask mismatch for {sample_id}: expected cloud_frac={expected_cloud:.3f}, "
                    f"got {actual_cloud:.3f}"
                )

            np.savez_compressed(out_path, image=img, mask=mask)
            return _build_manifest_row(sample_id, split_name, out_path, mask, meta)
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            time.sleep(0.75 * (attempt + 1))

    print(f"[WARN] Failed downloading {sample_id} after {retries} retries: {last_err}", flush=True)
    return None


def _build_manifest_row(
    sample_id: str,
    split_name: str,
    rel_path: Path,
    mask: np.ndarray,
    meta: dict[str, Any],
) -> dict[str, Any]:
    total = float(mask.size)
    return {
        "sample_id": sample_id,
        "split": split_name,
        "file_path": str(rel_path),
        "country": str(meta.get("rai:admin0", "Unknown")),
        "roi_id": str(meta.get("roi_id", "")),
        "s2_id": str(meta.get("s2_id", "")),
        "centroid_wkt": str(meta.get("stac:centroid", "")),
        "time_start": float(meta.get("stac:time_start", 0.0)),
        "clear_frac": float(np.sum(mask == 0) / total),
        "thick_cloud_frac": float(np.sum(mask == 1) / total),
        "thin_cloud_frac": float(np.sum(mask == 2) / total),
        "cloud_shadow_frac": float(np.sum(mask == 3) / total),
        "cloud_frac": cloud_fraction_from_mask(mask, include_shadow=False),
    }


def prepare_cloudsen12_subset(
    config: DataConfig,
    output_dir: str | Path,
    audit_report_path: str | Path | None = None,
    train_count: int = 320,
    val_count: int = 80,
    test_count: int = 100,
    include_vietnam_holdout: bool = True,
    max_workers: int = 8,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Download a stratified, leakage-free CloudSEN12+ L1C 4-band subset.

    All `Vietnam` ROIs are strictly excluded from train/val/test so the 70 expert-labeled
    Vietnam L1C scenes serve as an unbiased out-of-country mission replay benchmark.
    """
    import tacoreader.v1 as tacoreader

    band_indices = validate_cubesat_bands(config.bands)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ds = tacoreader.load(config.dataset_id).reset_index(drop=True)
    # Strictly keep dense 512x512 expert human-annotated scenes (real_proj_shape == 509)
    hi = ds[(ds["label_type"] == "high") & (ds["real_proj_shape"] == 509)].copy()

    # Keep Vietnam completely held-out from model training/selection
    vn_df = hi[hi["rai:admin0"] == "Vietnam"].copy()
    non_vn = hi[hi["rai:admin0"] != "Vietnam"].copy()

    selected_splits: dict[str, pd.DataFrame] = {
        "train": _stratified_select(
            non_vn[non_vn["tortilla:data_split"] == "train"], train_count, config.seed
        ),
        "val": _stratified_select(
            non_vn[non_vn["tortilla:data_split"] == "validation"], val_count, config.seed + 1
        ),
        "test": _stratified_select(
            non_vn[non_vn["tortilla:data_split"] == "test"], test_count, config.seed + 2
        ),
    }
    if include_vietnam_holdout:
        selected_splits["vietnam_replay"] = vn_df

    # Schedule parallel subfile resolution + 4-band raster downloads
    tasks: list[tuple[int, str, str, dict[str, Any]]] = []
    for split_name, split_df in selected_splits.items():
        for idx in split_df.index:
            row_dict = split_df.loc[idx].to_dict()
            sample_id = str(row_dict["tortilla:id"])
            tasks.append((int(idx), sample_id, split_name, row_dict))

    total_tasks = len(tasks)
    print(f"Downloading {total_tasks} CloudSEN12+ L1C 4-band patches using {max_workers} workers...", flush=True)

    rows: list[dict[str, Any]] = []
    completed = 0
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [
            pool.submit(
                _download_single_patch,
                ds,
                row_idx,
                sample_id,
                split_name,
                band_indices,
                config.bands,
                config.patch_size,
                out_dir,
                meta,
            )
            for row_idx, sample_id, split_name, meta in tasks
        ]
        for fut in as_completed(futures):
            completed += 1
            res = fut.result()
            if res is not None:
                rows.append(res)
            if completed % 50 == 0 or completed == total_tasks:
                print(f"  Progress: {completed}/{total_tasks} ({len(rows)} ok)", flush=True)

    manifest = pd.DataFrame(rows).sort_values(["split", "sample_id"]).reset_index(drop=True)
    # Store paths relative to out_dir for portability
    manifest["file_path"] = manifest["file_path"].apply(
        lambda p: str(Path(p).relative_to(out_dir)).replace("\\", "/")
    )
    manifest.to_csv(out_dir / "manifest.csv", index=False)

    # Audit value ranges on a deterministic sample of downloaded patches
    sample_vals = []
    for rel in manifest["file_path"].iloc[: min(50, len(manifest))]:
        arr = np.load(out_dir / rel)["image"].astype(np.float32) / config.reflectance_scale
        sample_vals.append(arr)
    stacked = np.stack(sample_vals, axis=0) if sample_vals else np.zeros((1, len(config.bands), 1, 1))

    audit: dict[str, Any] = {
        "dataset_id": config.dataset_id,
        "level": "Level-1C (Top-of-Atmosphere)",
        "bands": list(config.bands),
        "swir_cirrus_excluded": True,
        "patch_size": config.patch_size,
        "vietnam_excluded_from_train_val_test": True,
        "total_samples": int(len(manifest)),
        "split_counts": {k: int(v) for k, v in manifest["split"].value_counts().to_dict().items()},
        "per_split_class_ratios": {},
        "reflectance_summary_50_sample_audit": {
            band: {
                "p05": round(float(np.percentile(stacked[:, i], 5)), 4),
                "median": round(float(np.percentile(stacked[:, i], 50)), 4),
                "p95": round(float(np.percentile(stacked[:, i], 95)), 4),
            }
            for i, band in enumerate(config.bands)
        },
    }
    for split_name, grp in manifest.groupby("split"):
        audit["per_split_class_ratios"][str(split_name)] = {
            "count": int(len(grp)),
            "clear_mean": round(float(grp["clear_frac"].mean()), 4),
            "thick_cloud_mean": round(float(grp["thick_cloud_frac"].mean()), 4),
            "thin_cloud_mean": round(float(grp["thin_cloud_frac"].mean()), 4),
            "cloud_shadow_mean": round(float(grp["cloud_shadow_frac"].mean()), 4),
            "total_cloud_mean": round(float(grp["cloud_frac"].mean()), 4),
        }

    (out_dir / "dataset_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    if audit_report_path is not None:
        report_p = Path(audit_report_path)
        report_p.parent.mkdir(parents=True, exist_ok=True)
        report_p.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")

    return manifest, audit


class CloudSEN12L1CDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Memory-friendly lazy-loading PyTorch Dataset for 4-band CloudSEN12+ L1C patches."""

    def __init__(
        self,
        data_dir: str | Path,
        split: str,
        reflectance_scale: float = 10000.0,
        clip_max: float = 1.5,
        augment: bool = False,
        degradation: CubeSatDegradation | None = None,
        seed: int = 42,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.manifest = pd.read_csv(self.data_dir / "manifest.csv")
        self.manifest = (
            self.manifest[self.manifest["split"] == split].reset_index(drop=True)
        )
        if len(self.manifest) == 0:
            raise ValueError(f"No samples found for split='{split}' in {self.data_dir / 'manifest.csv'}")
        self.reflectance_scale = reflectance_scale
        self.clip_max = clip_max
        self.augment = augment
        self.degradation = degradation
        self._seed = seed
        self._rng: np.random.Generator | None = None
        self._rng_key: tuple[int, int] | None = None

    def _get_rng(self) -> np.random.Generator:
        worker = get_worker_info()
        worker_id = worker.id if worker is not None else -1
        key = (os.getpid(), worker_id)
        if self._rng is None or self._rng_key != key:
            worker_seed = (
                worker.seed if worker is not None else self._seed
            )
            self._rng = np.random.default_rng(worker_seed)
            self._rng_key = key
        return self._rng

    def __len__(self) -> int:
        return len(self.manifest)

    def get_metadata(self, idx: int) -> dict[str, Any]:
        return dict(self.manifest.iloc[idx].to_dict())

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        rel_path = str(self.manifest.iloc[idx]["file_path"])
        npz = np.load(self.data_dir / rel_path)
        img = npz["image"].astype(np.float32) / self.reflectance_scale
        img = np.clip(img, 0.0, self.clip_max)
        mask = npz["mask"].astype(np.int64)

        if self.degradation is not None:
            img = self.degradation(img, index=idx)

        if self.augment:
            rng = self._get_rng()
            if rng.random() < 0.5:
                img = np.flip(img, axis=2).copy()
                mask = np.flip(mask, axis=1).copy()
            if rng.random() < 0.5:
                img = np.flip(img, axis=1).copy()
                mask = np.flip(mask, axis=0).copy()
            k = int(rng.integers(0, 4))
            if k > 0:
                img = np.rot90(img, k=k, axes=(1, 2)).copy()
                mask = np.rot90(mask, k=k, axes=(0, 1)).copy()

        return torch.from_numpy(img), torch.from_numpy(mask)
