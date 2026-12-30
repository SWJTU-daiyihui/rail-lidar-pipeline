"""Unit tests for SparseResUNet3D, hybrid losses, streaming PLY/voxelizer, and WHU-Railway3D."""

from __future__ import annotations

import io
from pathlib import Path
import unittest

import numpy as np
import torch

from rail_lidar.data import (
    VoxelConfig,
    WHU_CLASS_NAMES_EN,
    WHU_NUM_CLASSES,
    collate_sparse_batch,
    discover_whu_files,
    fit_intensity_stats,
    generate_sliding_tiles,
    get_whu_split_manifest,
    iter_point_chunks,
    load_voxel_cache,
    prepare_sparse_sample,
    save_voxel_cache,
    stream_voxelize_file,
    summarize_confusion_matrix,
    update_confusion_matrix,
    voxelize_points_with_inverse,
)
from rail_lidar.models import (
    HybridSegmentationLoss,
    ModelEMA,
    SparseResUNet3D,
    compute_tempered_class_weights,
)


class ModelsAndDataTests(unittest.TestCase):
    def test_sparse_resunet3d_loss_and_ema(self) -> None:
        """Verify end-to-end SparseResUNet3D forward, CE+Lovasz backward, and EMA update."""
        rng = np.random.default_rng(123)
        samples = []
        for _ in range(2):
            pts = rng.uniform(0.0, 4.0, size=(300, 3)).astype(np.float32)
            lz = pts[:, 2] - 0.5
            inten = rng.uniform(10.0, 200.0, size=(300,)).astype(np.float32)
            lbl = rng.integers(0, WHU_NUM_CLASSES, size=(300,), dtype=np.int64)
            samples.append(
                prepare_sparse_sample(pts, lz, inten, lbl, voxel_size_m=0.10, augment=True, rng=rng)
            )

        b_coords, b_feats, b_lbl = collate_sparse_batch(samples)
        assert b_lbl is not None

        model = SparseResUNet3D(in_channels=6, num_classes=WHU_NUM_CLASSES, base_channels=16)
        ema = ModelEMA(model, decay=0.99)
        counts = np.bincount(b_lbl.numpy(), minlength=WHU_NUM_CLASSES)
        weights = compute_tempered_class_weights(counts)
        criterion = HybridSegmentationLoss(weights, mode="ce_lovasz", aux_weight=0.7)

        logits = model(b_feats, b_coords)
        self.assertEqual(logits.shape, (b_feats.shape[0], WHU_NUM_CLASSES))

        loss = criterion(logits, b_lbl)
        self.assertTrue(bool(torch.isfinite(loss)))
        loss.backward()

        grad_norms = [p.grad.norm().item() for p in model.parameters() if p.grad is not None]
        self.assertGreater(len(grad_norms), 10)
        self.assertTrue(all(np.isfinite(g) for g in grad_norms))

        ema.update(model)
        with torch.no_grad():
            ema_logits = ema.ema(b_feats, b_coords)
        self.assertEqual(ema_logits.shape, logits.shape)

    def test_streaming_binary_ply_voxel_cache_and_tiling(self) -> None:
        """Verify binary PLY streaming, 5 cm voxel cache round-trip, 100% inverse map, and tiling."""
        rng = np.random.default_rng(2026)
        n_raw = 5000
        # Mimic rural/urban WHU PLY column order: x, y, z, uint8 class, int16 intensity, int8 extra
        dt = np.dtype([
            ("x", "<f8"),
            ("y", "<f8"),
            ("z", "<f8"),
            ("class", "<u1"),
            ("intensity", "<i2"),
            ("scan_angle_rank", "<i1"),
        ])
        arr = np.empty(n_raw, dtype=dt)
        arr["x"] = rng.uniform(1000.0, 1045.0, size=n_raw)
        arr["y"] = rng.uniform(-200.0, -165.0, size=n_raw)
        arr["z"] = rng.uniform(10.0, 18.0, size=n_raw)
        arr["class"] = rng.integers(0, WHU_NUM_CLASSES, size=n_raw, dtype=np.uint8)
        arr["intensity"] = rng.integers(50, 2000, size=n_raw, dtype=np.int16)
        arr["scan_angle_rank"] = 3

        header = (
            "ply\n"
            "format binary_little_endian 1.0\n"
            f"element vertex {n_raw}\n"
            "property float64 x\n"
            "property float64 y\n"
            "property float64 z\n"
            "property uint8 class\n"
            "property int16 intensity\n"
            "property int8 scan_angle_rank\n"
            "end_header\n"
        ).encode("ascii")

        ply_stream = io.BytesIO(header + arr.tobytes())
        cfg = VoxelConfig(voxel_size_m=0.05, chunk_points=1200)
        chunk = stream_voxelize_file(
            ply_stream,
            num_classes=WHU_NUM_CLASSES,
            cfg=cfg,
            name="synthetic_section",
        )
        self.assertEqual(chunk.total_points, n_raw)
        self.assertEqual(int(chunk.raw_count.sum()), n_raw)

        npz_stream = io.BytesIO()
        save_voxel_cache(npz_stream, chunk)
        loaded = load_voxel_cache(npz_stream, name="synthetic_section")
        np.testing.assert_allclose(loaded.points, chunk.points, rtol=1e-6, atol=1e-6)
        np.testing.assert_array_equal(loaded.labels, chunk.labels)

        stats = fit_intensity_stats([loaded])
        self.assertGreater(stats["std"], 0.0)

        tiles = generate_sliding_tiles(loaded.points, tile_size_m=16.0, stride_m=8.0)
        covered = np.unique(np.concatenate(tiles))
        self.assertEqual(len(covered), len(loaded.points))

        raw_xyz = np.column_stack([arr["x"], arr["y"], arr["z"]])
        mem_chunk, inv = voxelize_points_with_inverse(raw_xyz, arr["intensity"], cfg=cfg)
        self.assertEqual(len(inv), n_raw)
        self.assertEqual(int(inv.max()), len(mem_chunk.points) - 1)

        cm = np.zeros((WHU_NUM_CLASSES, WHU_NUM_CLASSES), dtype=np.int64)
        update_confusion_matrix(cm, loaded.labels, loaded.labels)
        metrics = summarize_confusion_matrix(cm, WHU_CLASS_NAMES_EN)
        self.assertAlmostEqual(float(metrics["miou_gt_present"]), 1.0, places=6)

    def test_whu_manifest_zero_leakage_and_local_real_ply_headers(self) -> None:
        """Verify 71/24/24 leak-free WHU splits and stream 50k points from local WHU scenes if present."""
        tr = get_whu_split_manifest("train")
        va = get_whu_split_manifest("val")
        te = get_whu_split_manifest("test")
        self.assertEqual((len(tr), len(va), len(te)), (71, 24, 24))

        tr_names = {x.official_name for x in tr}
        te_names = {x.official_name for x in te}
        self.assertNotIn("section004.ply", tr_names)
        self.assertIn("section004.ply", te_names)

        local_whu = Path(r"D:\SRTP\WHU-Railway3D")
        if not local_whu.is_dir():
            return

        found_train = discover_whu_files(local_whu, "train", strict=False)
        self.assertGreater(len(found_train), 0)

        # Sample one real file per scene type (plateau / rural / urban) — first 50k points only (<50 ms)
        seen_scenes: set[str] = set()
        for item in found_train:
            if item.scene in seen_scenes or item.path is None:
                continue
            first_chunk = next(iter_point_chunks(item.path, chunk_points=50_000))
            self.assertEqual(first_chunk.xyz.shape[1], 3)
            self.assertGreater(len(first_chunk.xyz), 1000)
            self.assertIsNotNone(first_chunk.labels)
            assert first_chunk.labels is not None
            self.assertTrue(((first_chunk.labels >= 0) & (first_chunk.labels < WHU_NUM_CLASSES)).any())
            seen_scenes.add(item.scene)


if __name__ == "__main__":
    unittest.main()
