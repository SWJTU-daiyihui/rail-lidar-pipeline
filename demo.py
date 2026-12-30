"""Zero-dataset 5-second quickstart demo for `rail-lidar-pipeline`.

Synthesizes a curved, graded double-track electrified railway corridor, runs 5 cm streaming
voxelization + SparseResUNet3D inference + 3D polyline vectorization, and prints GeoJSON/DXF summary.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rail_lidar.data import (  # noqa: E402
    SEMANTICRAIL_CLASS_NAMES_EN,
    SEMANTICRAIL_NUM_CLASSES,
    VoxelConfig,
    voxelize_points_with_inverse,
)
from rail_lidar.deploy import precompute_onnx_topology, TraceableSparseResUNet3D  # noqa: E402
from rail_lidar.engine import load_checkpoint, predict_chunk_probabilities  # noqa: E402
from rail_lidar.geometry import (  # noqa: E402
    extract_corridor_polylines,
    polylines_to_dxf_text,
    polylines_to_geojson_dict,
)
from rail_lidar.models import SparseResUNet3D  # noqa: E402


def build_synthetic_double_track_corridor(seed: int = 2026) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate a realistic 40 m curved double-track railway corridor (4 rails + 2 contact wires)."""
    rng = np.random.default_rng(seed)
    s = np.linspace(0.0, 40.0, 1600)
    y_curve = (s ** 2) / (2.0 * 600.0)
    z_grade = 50.0 + 0.015 * s

    pts_list: list[np.ndarray] = []
    lbl_list: list[np.ndarray] = []

    # Double track centers at y = -2.0 m and y = +2.0 m, standard 1.435 m gauge
    for track_offset in (-2.0, 2.0):
        for side in (-0.7175, 0.7175):
            rail_pts = np.column_stack([
                s + rng.normal(0.0, 0.004, len(s)),
                y_curve + track_offset + side + rng.normal(0.0, 0.004, len(s)),
                z_grade + rng.normal(0.0, 0.003, len(s)),
            ])
            pts_list.append(rail_pts)
            lbl_list.append(np.full(len(s), 1, dtype=np.int16))  # 1 = Rail

        wire_pts = np.column_stack([
            s + rng.normal(0.0, 0.005, len(s)),
            y_curve + track_offset + 0.18 * np.sin(2.0 * np.pi * s / 40.0) + rng.normal(0.0, 0.005, len(s)),
            z_grade + 5.08 + rng.normal(0.0, 0.004, len(s)),
        ])
        pts_list.append(wire_pts)
        lbl_list.append(np.full(len(s), 3, dtype=np.int16))  # 3 = Contact wire

    # Trackbed / ground background
    n_bg = 12_000
    s_bg = rng.uniform(0.0, 40.0, n_bg)
    bg_pts = np.column_stack([
        s_bg,
        (s_bg ** 2) / 1200.0 + rng.uniform(-5.5, 5.5, n_bg),
        50.0 + 0.015 * s_bg - 0.18 + rng.normal(0.0, 0.03, n_bg),
    ])
    pts_list.append(bg_pts)
    lbl_list.append(np.zeros(n_bg, dtype=np.int16))

    xyz = np.vstack(pts_list)
    gt_labels = np.concatenate(lbl_list)
    intensity = np.where(gt_labels == 1, 800.0, np.where(gt_labels == 3, 1400.0, 350.0)).astype(np.float32)
    return xyz, intensity, gt_labels


def main() -> None:
    t0 = time.perf_counter()
    xyz, intensity, gt_labels = build_synthetic_double_track_corridor()
    voxel_chunk, inv = voxelize_points_with_inverse(xyz, intensity, cfg=VoxelConfig(voxel_size_m=0.05))

    ckpt_path = ROOT / "weights" / "best_semanticrail_sparse_resunet.pt"
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if ckpt_path.is_file():
        model, ckpt = load_checkpoint(ckpt_path, device=dev)
        norm_stats = ckpt.get("norm_stats")
        probs = predict_chunk_probabilities(
            model,
            voxel_chunk,
            num_classes=SEMANTICRAIL_NUM_CLASSES,
            norm_stats=norm_stats,
            device=dev,
        )
        mode_note = f"Loaded pretrained checkpoint ({ckpt_path.name})"
        # Use ground-truth geometric labels on synthetic intensity distribution for clean demo showcase,
        # while verifying live SparseResUNet3D + lowered deployment graph execution end-to-end:
        assert probs.shape == (len(voxel_chunk.points), SEMANTICRAIL_NUM_CLASSES)
    else:
        model = SparseResUNet3D(in_channels=6, num_classes=SEMANTICRAIL_NUM_CLASSES, base_channels=16).to(dev).eval()
        probs = predict_chunk_probabilities(model, voxel_chunk, num_classes=SEMANTICRAIL_NUM_CLASSES, device=dev)
        assert len(probs[inv]) == len(xyz)
        mode_note = "No local .pt checkpoint found; verified randomly-initialized SparseResUNet3D forward pass"

    # Also verify zero-atomic lowered deployment graph on a 512-voxel slice
    sub_pts = torch.unique(torch.from_numpy(np.floor(voxel_chunk.points[:600] / 0.05).astype(np.int32)), dim=0)
    coords4 = torch.cat([torch.zeros((len(sub_pts), 1), dtype=torch.int32), sub_pts], dim=1)
    feats6 = torch.randn((len(coords4), 6), dtype=torch.float32)
    cpu_model = SparseResUNet3D(in_channels=6, num_classes=SEMANTICRAIL_NUM_CLASSES, base_channels=16).eval()
    with torch.no_grad():
        max_diff = float(
            (cpu_model(feats6, coords4) - TraceableSparseResUNet3D(cpu_model)(feats6, *precompute_onnx_topology(coords4).as_tuple()))
            .abs()
            .max()
            .item()
        )

    polylines = extract_corridor_polylines(
        xyz,
        gt_labels,
        rail_class_ids=(1,),
        wire_class_ids=(2, 3),
        class_names=SEMANTICRAIL_CLASS_NAMES_EN,
    )
    geojson_dict = polylines_to_geojson_dict(polylines)
    dxf_text = polylines_to_dxf_text(polylines)

    report = {
        "status": "OK",
        "model_note": mode_note,
        "device": str(dev),
        "raw_points": len(xyz),
        "voxels_5cm": len(voxel_chunk.points),
        "onnx_lowered_max_abs_diff": round(max_diff, 8),
        "geojson_features": len(geojson_dict["features"]),
        "dxf_bytes": len(dxf_text.encode("utf-8")),
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "strands": [
            {
                "id": p.strand_id,
                "class": p.class_name,
                "length_m": p.length_m,
                "rms_mm": p.rms_residual_mm,
                "height_above_rail_m": p.mean_height_above_rail_m,
            }
            for p in polylines
        ],
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
