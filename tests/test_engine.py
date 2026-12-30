"""Unit tests for compact_v1 shard quantization, training loop, and 4-view TTA evaluation."""

from __future__ import annotations

import io
import unittest

import numpy as np
import torch

from rail_lidar.data import (
    VoxelGridChunk,
    WHU_CLASS_NAMES_EN,
    WHU_NUM_CLASSES,
    load_voxel_cache,
    save_compact_voxel_cache,
)
from rail_lidar.engine import (
    CHECKPOINT_SCHEMA,
    TrainConfig,
    evaluate_chunks_sliding_window,
    fit_segmentation_model,
)


def _make_synthetic_corridor(seed: int, name: str) -> VoxelGridChunk:
    rng = np.random.default_rng(seed)
    n = 900
    pts = np.column_stack([
        rng.uniform(0.0, 28.0, size=n),
        rng.uniform(-6.0, 6.0, size=n),
        rng.uniform(0.0, 7.0, size=n),
    ]).astype(np.float32)
    lz = pts[:, 2]
    inten = rng.uniform(50.0, 1200.0, size=n).astype(np.float32)
    labels = np.where(pts[:, 2] > 4.5, 4, np.where(np.abs(pts[:, 1]) < 0.8, 0, 9)).astype(np.int16)
    return VoxelGridChunk(
        name=name,
        points=pts,
        local_z=lz,
        intensity=inten,
        labels=labels,
        raw_count=np.ones(n, dtype=np.uint32),
        origin=np.array([500.0, -100.0, 10.0], dtype=np.float64),
        voxel_size_m=0.05,
        total_points=n,
        length_m=30.0,
    )


class EngineAndCompactShardTests(unittest.TestCase):
    def test_compact_v1_quantization_precision_under_0_25mm(self) -> None:
        """Verify 4.2x-compact shard round-trip preserves XYZ within < 0.25 mm at 5 cm voxels."""
        orig = _make_synthetic_corridor(10, "compact_test")
        buf = io.BytesIO()
        save_compact_voxel_cache(buf, orig, store_local_z=False)
        decoded = load_voxel_cache(buf, name="compact_test", compute_local_z_if_missing=False)

        max_err_m = float(np.max(np.abs(decoded.points - orig.points)))
        self.assertLess(max_err_m, 0.00025)  # < 0.25 mm
        np.testing.assert_array_equal(decoded.labels, orig.labels)

    def test_fit_segmentation_model_and_4view_tta_eval(self) -> None:
        """Run a 2-epoch CPU training + 4-view TTA sliding-window evaluation cycle."""
        tr_chunks = [_make_synthetic_corridor(1, "tr0"), _make_synthetic_corridor(2, "tr1")]
        va_chunks = [_make_synthetic_corridor(3, "va0")]

        cfg = TrainConfig(
            num_classes=WHU_NUM_CLASSES,
            base_channels=8,
            use_local_z=False,
            crop_size_m=14.0,
            eval_stride_m=10.0,
            epochs=2,
            steps_per_epoch=3,
            batch_size=2,
            grad_accum=1,
            eval_every=2,
            amp=False,
        )
        res = fit_segmentation_model(
            tr_chunks,
            va_chunks,
            cfg,
            out_dir=None,
            class_names=WHU_CLASS_NAMES_EN,
            device="cpu",
        )
        self.assertEqual(len(res["history"]), 2)
        self.assertGreaterEqual(float(res["best_val_miou"]), 0.0)

        tta_metrics = evaluate_chunks_sliding_window(
            res["model"],
            va_chunks,
            num_classes=WHU_NUM_CLASSES,
            class_names=WHU_CLASS_NAMES_EN,
            norm_stats=res["norm_stats"],
            tile_size_m=14.0,
            stride_m=10.0,
            tta_views=4,
            device="cpu",
            amp=False,
        )
        self.assertEqual(int(tta_metrics["evaluated_points"]), len(va_chunks[0].points))
        self.assertTrue(0.0 <= float(tta_metrics["overall_accuracy"]) <= 1.0)
        self.assertEqual(CHECKPOINT_SCHEMA, "rail_lidar.sparse_resunet.v1")


if __name__ == "__main__":
    unittest.main()
