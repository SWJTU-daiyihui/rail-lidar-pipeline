"""Zero-setup Cloud GPU training on SemanticRail3D-V2 via Zenodo HTTP Range streaming."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import torch

from rail_lidar.data import (
    SEMANTICRAIL_CLASS_NAMES_EN,
    SEMANTICRAIL_NUM_CLASSES,
    prepare_semanticrail_cloud_shards,
)
from rail_lidar.engine import TrainConfig, evaluate_chunks_sliding_window, fit_segmentation_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Train SparseResUNet3D on SemanticRail3D-V2 (Zenodo Open Access).")
    parser.add_argument("--work-dir", type=Path, default=Path("/content/semanticrail_work"))
    parser.add_argument("--out-dir", type=Path, default=Path("/content/runs/semanticrail_t4"))
    parser.add_argument("--max-train", type=int, default=48, help="Train segments from Train_Part_1.zip (0=all).")
    parser.add_argument("--max-val", type=int, default=16, help="Val segments from Validation.zip (0=all).")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--steps-per-epoch", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--tta-views", type=int, default=4)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        print(f"[GPU] {gpu_name} ({vram_gb:.2f} GB VRAM)", flush=True)

    t0 = time.perf_counter()
    print("[Data] Streaming official SemanticRail3D-V2 corridors from Zenodo via HTTP Range...", flush=True)
    train_chunks, val_chunks = prepare_semanticrail_cloud_shards(
        args.work_dir,
        max_train=args.max_train,
        max_val=args.max_val,
        voxel_size_m=0.05,
        store_local_z=False,
    )
    tr_vox = sum(len(c.points) for c in train_chunks)
    va_vox = sum(len(c.points) for c in val_chunks)
    print(
        f"[Data] Ready in {time.perf_counter() - t0:.1f}s: "
        f"train={len(train_chunks)} corridors ({tr_vox:,} voxels) | "
        f"val={len(val_chunks)} corridors ({va_vox:,} voxels)",
        flush=True,
    )

    cfg = TrainConfig(
        num_classes=SEMANTICRAIL_NUM_CLASSES,
        base_channels=args.base_channels,
        use_local_z=False,
        epochs=args.epochs,
        steps_per_epoch=args.steps_per_epoch,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        lr=args.lr,
        eval_every=args.eval_every,
        seed=args.seed,
    )

    resume_ckpt = args.out_dir / "last.pt"
    result = fit_segmentation_model(
        train_chunks,
        val_chunks,
        cfg,
        out_dir=args.out_dir,
        best_ckpt_name="best_semanticrail_sparse_resunet.pt",
        class_names=SEMANTICRAIL_CLASS_NAMES_EN,
        resume_from=resume_ckpt if resume_ckpt.is_file() else None,
    )

    if args.tta_views > 1 and val_chunks:
        t_eval = time.perf_counter()
        tta_metrics = evaluate_chunks_sliding_window(
            result["model"],
            val_chunks,
            num_classes=SEMANTICRAIL_NUM_CLASSES,
            class_names=SEMANTICRAIL_CLASS_NAMES_EN,
            norm_stats=result["norm_stats"],
            voxel_size_m=cfg.voxel_size_m,
            tile_size_m=cfg.crop_size_m,
            stride_m=cfg.eval_stride_m,
            use_local_z=cfg.use_local_z,
            tta_views=args.tta_views,
            device="cuda" if torch.cuda.is_available() else "cpu",
        )
        print(
            f"[TTA-{args.tta_views}x] val_mIoU={100.0 * float(tta_metrics['miou_gt_present']):.2f}% | "
            f"val_OA={100.0 * float(tta_metrics['overall_accuracy']):.2f}% | "
            f"{time.perf_counter() - t_eval:.1f}s",
            flush=True,
        )
        (args.out_dir / "val_tta_metrics.json").write_text(
            json.dumps(tta_metrics, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
