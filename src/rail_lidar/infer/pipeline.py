"""Full-resolution raw `.las/.laz/.ply` segmentation back-projection and 3D corridor vectorization."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any, BinaryIO, Sequence

import numpy as np
import torch

from rail_lidar.data import (
    VoxelConfig,
    VoxelGridChunk,
    iter_point_chunks,
    voxelize_points_with_inverse,
)
from rail_lidar.engine import load_checkpoint, predict_chunk_probabilities
from rail_lidar.geometry import (
    Polyline3D,
    VectorizationConfig,
    extract_corridor_polylines,
)


def _auto_detect_rail_and_wire_ids(class_names: Sequence[str]) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Infer rail and overhead-wire class indices from checkpoint `class_names` metadata."""
    rail_ids: list[int] = []
    wire_ids: list[int] = []
    for idx, raw_name in enumerate(class_names):
        low = raw_name.strip().lower()
        if low in ("rail", "rails", "钢轨"):
            rail_ids.append(idx)
        elif low in ("catenary", "contact wire", "contact", "overhead lines", "架空线", "接触线", "承力索"):
            wire_ids.append(idx)
    return tuple(rail_ids), tuple(wire_ids)


@dataclass(frozen=True)
class CorridorInferenceResult:
    """Complete output bundle of raw-cloud semantic segmentation and 3D vectorization."""

    xyz_world: np.ndarray            # (N_raw, 3) float64 world coordinates
    raw_labels: np.ndarray           # (N_raw,) int16 predicted class ID for 100% of raw points
    raw_confidences: np.ndarray      # (N_raw,) float32 max softmax probability per raw point
    voxel_chunk: VoxelGridChunk      # Deduplicated 5 cm voxel grid
    class_names: tuple[str, ...]
    polylines: list[Polyline3D]
    summary: dict[str, Any]


def infer_and_vectorize_corridor(
    point_source: str | Path | BinaryIO,
    checkpoint_path: str | Path,
    *,
    device: str | torch.device = "auto",
    tta_views: int = 1,
    rail_class_ids: Sequence[int] | None = None,
    wire_class_ids: Sequence[int] | None = None,
    vector_cfg: VectorizationConfig | None = None,
    chunk_points: int = 4_000_000,
) -> CorridorInferenceResult:
    """Run 100%-coverage raw point cloud segmentation and 3D rail/wire vectorization."""
    t0 = time.perf_counter()
    resolved_dev = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if str(device) == "auto"
        else torch.device(device)
    )

    model, ckpt = load_checkpoint(checkpoint_path, device=resolved_dev)
    cdict = ckpt["config"]
    class_names = tuple(str(x) for x in ckpt["class_names"])
    num_classes = int(cdict["num_classes"])
    voxel_size_m = float(cdict.get("voxel_size_m", 0.05))
    tile_size_m = float(cdict.get("crop_size_m", 24.0))
    stride_m = float(cdict.get("eval_stride_m", 12.0))
    use_local_z = bool(cdict.get("use_local_z", False))
    use_intensity = bool(cdict.get("use_intensity", True))
    norm_stats = ckpt.get("norm_stats")

    xyz_parts: list[np.ndarray] = []
    int_parts: list[np.ndarray] = []
    for pchunk in iter_point_chunks(point_source, chunk_points=chunk_points):
        xyz_parts.append(pchunk.xyz)
        int_parts.append(pchunk.intensity)

    if not xyz_parts:
        raise ValueError(f"Input point source yielded zero valid points: {point_source!r}")

    xyz_world = np.vstack(xyz_parts)
    intensity = np.concatenate(int_parts)
    t_io = time.perf_counter()

    vcfg = VoxelConfig(voxel_size_m=voxel_size_m)
    voxel_chunk, inverse_map = voxelize_points_with_inverse(xyz_world, intensity, cfg=vcfg)
    t_vox = time.perf_counter()

    voxel_probs = predict_chunk_probabilities(
        model,
        voxel_chunk,
        num_classes=num_classes,
        norm_stats=norm_stats,
        voxel_size_m=voxel_size_m,
        tile_size_m=tile_size_m,
        stride_m=stride_m,
        use_local_z=use_local_z,
        use_intensity=use_intensity,
        tta_views=tta_views,
        device=resolved_dev,
        amp=(resolved_dev.type == "cuda"),
    )
    voxel_pred = voxel_probs.argmax(axis=1).astype(np.int16)
    voxel_conf = voxel_probs.max(axis=1).astype(np.float32)

    raw_labels = voxel_pred[inverse_map]
    raw_conf = voxel_conf[inverse_map]
    t_inf = time.perf_counter()

    auto_rails, auto_wires = _auto_detect_rail_and_wire_ids(class_names)
    r_ids = tuple(rail_class_ids) if rail_class_ids is not None else auto_rails
    w_ids = tuple(wire_class_ids) if wire_class_ids is not None else auto_wires

    polylines = extract_corridor_polylines(
        xyz_world,
        raw_labels,
        rail_class_ids=r_ids,
        wire_class_ids=w_ids,
        class_names=class_names,
        cfg=vector_cfg,
    )
    t_vec = time.perf_counter()

    cls_hist = np.bincount(raw_labels.astype(np.int64), minlength=num_classes)
    summary: dict[str, Any] = {
        "device": str(resolved_dev),
        "raw_points": int(len(xyz_world)),
        "voxels_5cm": int(len(voxel_chunk.points)),
        "compression_ratio": round(float(len(xyz_world)) / max(len(voxel_chunk.points), 1), 2),
        "corridor_length_m": round(float(voxel_chunk.length_m), 2),
        "timing_sec": {
            "io": round(t_io - t0, 3),
            "voxelize": round(t_vox - t_io, 3),
            "inference": round(t_inf - t_vox, 3),
            "vectorize": round(t_vec - t_inf, 3),
            "total": round(t_vec - t0, 3),
        },
        "class_point_counts": {
            class_names[i]: int(cls_hist[i]) for i in range(num_classes) if cls_hist[i] > 0
        },
        "extracted_strands": [
            {
                "strand_id": p.strand_id,
                "class_name": p.class_name,
                "length_m": p.length_m,
                "point_support": p.point_support,
                "rms_residual_mm": p.rms_residual_mm,
                "mean_height_above_rail_m": p.mean_height_above_rail_m,
            }
            for p in polylines
        ],
    }

    return CorridorInferenceResult(
        xyz_world=xyz_world,
        raw_labels=raw_labels,
        raw_confidences=raw_conf,
        voxel_chunk=voxel_chunk,
        class_names=class_names,
        polylines=polylines,
        summary=summary,
    )
