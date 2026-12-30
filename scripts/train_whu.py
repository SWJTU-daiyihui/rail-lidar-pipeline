"""Train and evaluate SparseResUNet3D on open WHU-Railway3D 5 cm voxel shards (Cloud GPU ready)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import torch

from rail_lidar.data import (
    WHU_CLASS_NAMES_EN,
    WHU_NUM_CLASSES,
    VoxelGridChunk,
    get_whu_split_manifest,
    load_voxel_cache,
)
from rail_lidar.engine import TrainConfig, evaluate_chunks_sliding_window, fit_segmentation_model


def _load_whu_shards(
    cache_dir: Path,
    part: str,
    *,
    compute_local_z: bool,
    max_chunks: int | None = None,
    allow_partial: bool = False,
) -> list[VoxelGridChunk]:
    manifest = get_whu_split_manifest(part)
    if max_chunks is not None and max_chunks > 0:
        manifest = manifest[:max_chunks]

    loaded: list[VoxelGridChunk] = []
    for item in manifest:
        shard_path = cache_dir / f"{item.cache_stem}.npz"
        if not shard_path.is_file():
            if allow_partial:
                continue
            raise FileNotFoundError(f"Missing WHU {part} shard: {shard_path}")
        loaded.append(
            load_voxel_cache(
                shard_path,
                name=item.cache_stem,
                compute_local_z_if_missing=compute_local_z,
            )
        )
    if not loaded:
        raise FileNotFoundError(f"No WHU {part} shards found in {cache_dir}")
    return loaded


def main() -> None:
    parser = argparse.ArgumentParser(description="Train SparseResUNet3D on WHU-Railway3D 5 cm shards.")
    parser.add_argument("--cache-dir", type=Path, required=True, help="Directory of WHU .npz voxel shards.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for checkpoints & logs.")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--steps-per-epoch", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--use-local-z", action="store_true", help="Include dual-scale local ground height.")
    parser.add_argument("--tta-views", type=int, default=4, help="Final best-checkpoint TTA views (1 or 4).")
    parser.add_argument("--max-train-chunks", type=int, default=0, help="Optional subset cap for smoke tests.")
    parser.add_argument("--max-val-chunks", type=int, default=0, help="Optional subset cap for smoke tests.")
    parser.add_argument("--allow-partial", action="store_true", help="Train on available manifest-whitelisted shards.")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        print(f"[GPU] {gpu_name} ({vram_gb:.2f} GB VRAM)", flush=True)
    else:
        print("[WARN] CUDA not available; running on CPU.", flush=True)

    t0 = time.perf_counter()
    train_chunks = _load_whu_shards(
        args.cache_dir,
        "train",
        compute_local_z=args.use_local_z,
        max_chunks=args.max_train_chunks or None,
        allow_partial=args.allow_partial,
    )
    val_chunks = _load_whu_shards(
        args.cache_dir,
        "val",
        compute_local_z=args.use_local_z,
        max_chunks=args.max_val_chunks or None,
        allow_partial=args.allow_partial,
    )
    print(
        f"[Data] Loaded {len(train_chunks)} train & {len(val_chunks)} val WHU shards in "
        f"{time.perf_counter() - t0:.1f}s",
        flush=True,
    )

    cfg = TrainConfig(
        num_classes=WHU_NUM_CLASSES,
        base_channels=args.base_channels,
        use_local_z=bool(args.use_local_z),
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
        best_ckpt_name="best_whu_sparse_resunet.pt",
        class_names=WHU_CLASS_NAMES_EN,
        resume_from=resume_ckpt if resume_ckpt.is_file() else None,
    )

    if args.tta_views > 1 and val_chunks:
        print(f"[Eval] Running {args.tta_views}-view TTA evaluation on validation split...", flush=True)
        tta_metrics = evaluate_chunks_sliding_window(
            result["model"],
            val_chunks,
            num_classes=WHU_NUM_CLASSES,
            class_names=WHU_CLASS_NAMES_EN,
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
            f"val_OA={100.0 * float(tta_metrics['overall_accuracy']):.2f}%",
            flush=True,
        )
        (args.out_dir / "val_tta_metrics.json").write_text(
            json.dumps(tta_metrics, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
