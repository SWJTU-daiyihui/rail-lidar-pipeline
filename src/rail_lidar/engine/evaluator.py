"""100%-coverage overlapping sliding-window sparse 3D evaluation with optional 4-view TTA."""

from __future__ import annotations

from contextlib import nullcontext
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn

from rail_lidar.data import (
    VoxelGridChunk,
    WHU_CLASS_NAMES_EN,
    collate_sparse_batch,
    generate_sliding_tiles,
    prepare_sparse_sample,
    summarize_confusion_matrix,
    update_confusion_matrix,
)


def _apply_orthogonal_view(points: np.ndarray, view_id: int) -> np.ndarray:
    """Apply collision-free lattice-preserving orthogonal XY symmetry view `0..3`."""
    if view_id == 0:
        return points
    pts = points.copy()
    if view_id == 1:
        pts[:, 0] = -pts[:, 0]
    elif view_id == 2:
        pts[:, 1] = -pts[:, 1]
    elif view_id == 3:
        x_old = pts[:, 0].copy()
        pts[:, 0] = -pts[:, 1]
        pts[:, 1] = x_old
    else:
        raise ValueError(f"Unsupported view_id: {view_id}")
    return pts


def resolve_eval_autocast(device: torch.device, amp: bool):
    if not amp or device.type != "cuda":
        return nullcontext()
    major, _ = torch.cuda.get_device_capability(device)
    dtype = torch.bfloat16 if major >= 8 else torch.float16
    return torch.amp.autocast("cuda", dtype=dtype)


@torch.no_grad()
def predict_chunk_probabilities(
    model: nn.Module,
    chunk: VoxelGridChunk,
    *,
    num_classes: int,
    norm_stats: dict[str, float] | None = None,
    voxel_size_m: float = 0.05,
    tile_size_m: float = 24.0,
    stride_m: float = 12.0,
    use_local_z: bool = False,
    use_intensity: bool = True,
    tta_views: int = 1,
    device: str | torch.device = "cpu",
    amp: bool = True,
) -> np.ndarray:
    """Predict `(N, num_classes)` probabilities covering 100% of voxels in `chunk`."""
    if tta_views not in (1, 2, 4):
        raise ValueError(f"tta_views must be 1, 2, or 4, got {tta_views}")

    dev = torch.device(device)
    was_training = model.training
    model.eval()

    n_pts = len(chunk.points)
    if n_pts == 0:
        if was_training:
            model.train()
        return np.zeros((0, num_classes), dtype=np.float32)

    tiles = generate_sliding_tiles(chunk.points, tile_size_m=tile_size_m, stride_m=stride_m)
    prob_acc = np.zeros((n_pts, num_classes), dtype=np.float32)
    hit_count = np.zeros((n_pts, 1), dtype=np.float32)

    for tile_idx in tiles:
        pts_tile = chunk.points[tile_idx]
        lz_tile = chunk.local_z[tile_idx]
        int_tile = chunk.intensity[tile_idx]

        tile_prob = np.zeros((len(tile_idx), num_classes), dtype=np.float32)
        for v_id in range(tta_views):
            pts_v = _apply_orthogonal_view(pts_tile, v_id)
            sample = prepare_sparse_sample(
                pts_v,
                lz_tile,
                int_tile,
                None,
                voxel_size_m=voxel_size_m,
                norm_stats=norm_stats,
                augment=False,
                use_local_z=use_local_z,
                use_intensity=use_intensity,
            )
            inv = sample[3]
            b_coords, b_feats, _ = collate_sparse_batch([sample])
            b_coords = b_coords.to(dev, non_blocking=True)
            b_feats = b_feats.to(dev, non_blocking=True)

            with resolve_eval_autocast(dev, amp):
                logits = model(b_feats, b_coords)
            probs_vox = torch.softmax(logits.float(), dim=1).cpu().numpy()
            tile_prob += probs_vox[inv]

        tile_prob /= float(tta_views)
        prob_acc[tile_idx] += tile_prob
        hit_count[tile_idx] += 1.0

    prob_acc /= np.maximum(hit_count, 1.0)
    if was_training:
        model.train()
    return prob_acc


@torch.no_grad()
def evaluate_chunks_sliding_window(
    model: nn.Module,
    chunks: Sequence[VoxelGridChunk],
    *,
    num_classes: int = 11,
    class_names: Sequence[str] = WHU_CLASS_NAMES_EN,
    norm_stats: dict[str, float] | None = None,
    voxel_size_m: float = 0.05,
    tile_size_m: float = 24.0,
    stride_m: float = 12.0,
    use_local_z: bool = False,
    use_intensity: bool = True,
    tta_views: int = 1,
    device: str | torch.device = "cpu",
    amp: bool = True,
) -> dict[str, object]:
    """Evaluate `model` across all validation/test `chunks` with 100% voxel coverage."""
    confusion = np.zeros((num_classes, num_classes), dtype=np.int64)
    for chunk in chunks:
        probs = predict_chunk_probabilities(
            model,
            chunk,
            num_classes=num_classes,
            norm_stats=norm_stats,
            voxel_size_m=voxel_size_m,
            tile_size_m=tile_size_m,
            stride_m=stride_m,
            use_local_z=use_local_z,
            use_intensity=use_intensity,
            tta_views=tta_views,
            device=device,
            amp=amp,
        )
        preds = probs.argmax(axis=1)
        update_confusion_matrix(confusion, chunk.labels, preds)

    return summarize_confusion_matrix(confusion, class_names)
