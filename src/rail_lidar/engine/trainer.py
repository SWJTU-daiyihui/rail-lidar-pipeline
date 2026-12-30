"""End-to-end training loop with rare-class corridor sampling, AMP, EMA, and resume support."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import random
import time
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn

from rail_lidar.data import (
    VoxelGridChunk,
    WHU_CLASS_NAMES_EN,
    collate_sparse_batch,
    fit_intensity_stats,
    prepare_sparse_sample,
)
from rail_lidar.models import (
    HybridSegmentationLoss,
    ModelEMA,
    SparseResUNet3D,
    compute_tempered_class_weights,
)
from .evaluator import evaluate_chunks_sliding_window

CHECKPOINT_SCHEMA = "rail_lidar.sparse_resunet.v1"


@dataclass
class TrainConfig:
    """Serializable configuration for SparseResUNet3D training and evaluation."""

    num_classes: int = 11
    in_channels: int = 6
    base_channels: int = 32
    voxel_size_m: float = 0.05
    use_local_z: bool = False
    use_intensity: bool = True
    crop_size_m: float = 24.0
    eval_stride_m: float = 12.0
    max_crop_voxels: int = 100_000
    min_crop_voxels: int = 128
    rare_crop_prob: float = 0.70
    rare_crop_alpha: float = 0.70
    crop_jitter_m: float = 3.0
    max_voxel_dropout: float = 0.20
    epochs: int = 40
    steps_per_epoch: int = 120
    batch_size: int = 4
    grad_accum: int = 2
    lr: float = 2e-3
    min_lr: float = 2e-5
    warmup_epochs: int = 3
    weight_decay: float = 1e-2
    grad_clip_norm: float = 2.0
    loss_mode: str = "ce_lovasz"
    aux_loss_weight: float = 0.70
    label_smoothing: float = 0.02
    ema_decay: float = 0.99
    eval_every: int = 2
    seed: int = 2026
    amp: bool = True


def set_reproducible_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_amp_dtype(device: torch.device, amp: bool) -> tuple[torch.dtype | None, bool]:
    """Select optimal mixed-precision dtype (`bfloat16` on Ampere+ L4/A100, `float16`+scaler on Turing T4)."""
    if not amp or device.type != "cuda":
        return None, False
    major, _ = torch.cuda.get_device_capability(device)
    if major >= 8:
        return torch.bfloat16, False
    return torch.float16, True


class ClassBalancedCropSampler:
    """Samples 3D vertical corridor crops centered on inverse-frequency rare classes or uniform voxels."""

    def __init__(
        self,
        chunks: Sequence[VoxelGridChunk],
        *,
        num_classes: int,
        rare_crop_alpha: float = 0.70,
    ) -> None:
        if not chunks:
            raise ValueError("Cannot initialize ClassBalancedCropSampler with empty chunk list.")
        self.chunks = chunks
        self.num_classes = int(num_classes)
        self.class_counts = np.zeros(self.num_classes, dtype=np.int64)
        self.per_class_buckets: list[list[tuple[int, np.ndarray]]] = [[] for _ in range(self.num_classes)]

        for ci, chunk in enumerate(chunks):
            lbl = np.asarray(chunk.labels, dtype=np.int64)
            for cls in range(self.num_classes):
                idx = np.flatnonzero(lbl == cls)
                if len(idx) > 0:
                    self.class_counts[cls] += len(idx)
                    self.per_class_buckets[cls].append((ci, idx.astype(np.int32)))

        present = self.class_counts > 0
        probs = np.zeros(self.num_classes, dtype=np.float64)
        if present.any():
            inv = np.power(self.class_counts[present].astype(np.float64), -float(rare_crop_alpha))
            probs[present] = inv / inv.sum()
        self.class_probs = probs

    def sample_crop_indices(
        self,
        cfg: TrainConfig,
        rng: np.random.Generator,
    ) -> tuple[VoxelGridChunk, np.ndarray]:
        half = 0.5 * float(cfg.crop_size_m)
        for _ in range(16):
            if rng.random() < cfg.rare_crop_prob and self.class_probs.sum() > 0:
                cls = int(rng.choice(self.num_classes, p=self.class_probs))
                buckets = self.per_class_buckets[cls]
                ci, members = buckets[int(rng.integers(0, len(buckets)))]
                pt_idx = int(members[int(rng.integers(0, len(members)))])
                jitter = rng.uniform(-cfg.crop_jitter_m, cfg.crop_jitter_m, size=2).astype(np.float32)
            else:
                ci = int(rng.integers(0, len(self.chunks)))
                pt_idx = int(rng.integers(0, len(self.chunks[ci].points)))
                jitter = np.zeros(2, dtype=np.float32)

            chunk = self.chunks[ci]
            pts = chunk.points
            center_xy = pts[pt_idx, :2] + jitter
            mask = (
                (pts[:, 0] >= center_xy[0] - half)
                & (pts[:, 0] <= center_xy[0] + half)
                & (pts[:, 1] >= center_xy[1] - half)
                & (pts[:, 1] <= center_xy[1] + half)
            )
            idx = np.flatnonzero(mask)
            if len(idx) > cfg.max_crop_voxels:
                idx = rng.choice(idx, size=cfg.max_crop_voxels, replace=False)
            if len(idx) >= cfg.min_crop_voxels:
                return chunk, idx

        chunk = self.chunks[0]
        idx = np.arange(min(len(chunk.points), cfg.max_crop_voxels), dtype=np.int64)
        return chunk, idx


def save_checkpoint(
    path: str | Path,
    *,
    model: SparseResUNet3D,
    cfg: TrainConfig,
    norm_stats: dict[str, float],
    class_names: Sequence[str],
    epoch: int,
    val_metrics: dict[str, Any] | None = None,
    optimizer_state: dict[str, Any] | None = None,
    ema_state: dict[str, Any] | None = None,
) -> Path:
    """Save self-describing checkpoint bundle (`rail_lidar.sparse_resunet.v1`)."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "schema": CHECKPOINT_SCHEMA,
        "epoch": int(epoch),
        "config": asdict(cfg),
        "norm_stats": dict(norm_stats),
        "class_names": list(class_names),
        "model_state": model.state_dict(),
        "val_metrics": val_metrics,
    }
    if optimizer_state is not None:
        payload["optimizer_state"] = optimizer_state
    if ema_state is not None:
        payload["ema_state"] = ema_state
    torch.save(payload, out)
    return out


def load_checkpoint(
    path: str | Path,
    *,
    device: str | torch.device = "cpu",
) -> tuple[SparseResUNet3D, dict[str, Any]]:
    """Instantiate and load a `SparseResUNet3D` from a saved checkpoint."""
    ckpt = torch.load(Path(path), map_location=device, weights_only=False)
    if ckpt.get("schema") != CHECKPOINT_SCHEMA:
        raise ValueError(f"Unsupported checkpoint schema: {ckpt.get('schema')!r}")
    cdict = ckpt["config"]
    model = SparseResUNet3D(
        in_channels=int(cdict["in_channels"]),
        num_classes=int(cdict["num_classes"]),
        base_channels=int(cdict["base_channels"]),
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt


def _cosine_lr(epoch_progress: float, cfg: TrainConfig) -> float:
    if cfg.warmup_epochs > 0 and epoch_progress < cfg.warmup_epochs:
        return cfg.lr * max(epoch_progress / float(cfg.warmup_epochs), 1e-2)
    denom = max(float(cfg.epochs - cfg.warmup_epochs), 1.0)
    t = min(max((epoch_progress - cfg.warmup_epochs) / denom, 0.0), 1.0)
    return cfg.min_lr + 0.5 * (cfg.lr - cfg.min_lr) * (1.0 + math.cos(math.pi * t))


def fit_segmentation_model(
    train_chunks: Sequence[VoxelGridChunk],
    val_chunks: Sequence[VoxelGridChunk],
    cfg: TrainConfig,
    *,
    out_dir: str | Path | None = None,
    best_ckpt_name: str = "best_sparse_resunet.pt",
    class_names: Sequence[str] = WHU_CLASS_NAMES_EN,
    device: str | torch.device | None = None,
    resume_from: str | Path | None = None,
) -> dict[str, Any]:
    """Train `SparseResUNet3D` with train-only normalization, EMA, and sliding-window validation."""
    set_reproducible_seed(cfg.seed)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    norm_stats = fit_intensity_stats(train_chunks)
    sampler = ClassBalancedCropSampler(
        train_chunks,
        num_classes=cfg.num_classes,
        rare_crop_alpha=cfg.rare_crop_alpha,
    )
    class_weights = compute_tempered_class_weights(sampler.class_counts)

    model = SparseResUNet3D(
        in_channels=cfg.in_channels,
        num_classes=cfg.num_classes,
        base_channels=cfg.base_channels,
    ).to(dev)
    ema = ModelEMA(model, decay=cfg.ema_decay)
    criterion = HybridSegmentationLoss(
        class_weights,
        mode=cfg.loss_mode,
        aux_weight=cfg.aux_loss_weight,
        label_smoothing=cfg.label_smoothing,
    ).to(dev)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    start_epoch = 1
    best_miou = -1.0
    history: list[dict[str, Any]] = []

    if resume_from is not None and Path(resume_from).is_file():
        ckpt = torch.load(Path(resume_from), map_location=dev, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        if "ema_state" in ckpt and ckpt["ema_state"] is not None:
            ema.ema.load_state_dict(ckpt["ema_state"])
        if "optimizer_state" in ckpt and ckpt["optimizer_state"] is not None:
            optimizer.load_state_dict(ckpt["optimizer_state"])
        start_epoch = int(ckpt["epoch"]) + 1
        if ckpt.get("val_metrics"):
            best_miou = float(ckpt["val_metrics"].get("miou_gt_present", -1.0))

    amp_dtype, use_scaler = resolve_amp_dtype(dev, cfg.amp)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler) if dev.type == "cuda" else None
    out_root = Path(out_dir) if out_dir is not None else None
    if out_root is not None:
        out_root.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(cfg.seed + start_epoch)

    for epoch in range(start_epoch, cfg.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0

        for step in range(1, cfg.steps_per_epoch + 1):
            progress = (epoch - 1) + (step - 1) / max(cfg.steps_per_epoch, 1)
            lr_now = _cosine_lr(progress, cfg)
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now

            batch_samples = []
            for _ in range(cfg.batch_size):
                chunk, idx = sampler.sample_crop_indices(cfg, rng)
                batch_samples.append(
                    prepare_sparse_sample(
                        chunk.points[idx],
                        chunk.local_z[idx],
                        chunk.intensity[idx],
                        chunk.labels[idx],
                        voxel_size_m=cfg.voxel_size_m,
                        norm_stats=norm_stats,
                        augment=True,
                        max_voxel_dropout=cfg.max_voxel_dropout,
                        use_local_z=cfg.use_local_z,
                        use_intensity=cfg.use_intensity,
                        rng=rng,
                    )
                )

            b_coords, b_feats, b_lbl = collate_sparse_batch(batch_samples)
            assert b_lbl is not None
            b_coords = b_coords.to(dev, non_blocking=True)
            b_feats = b_feats.to(dev, non_blocking=True)
            b_lbl = b_lbl.to(dev, non_blocking=True)

            actx = torch.amp.autocast("cuda", dtype=amp_dtype) if amp_dtype is not None else nullcontext()
            with actx:
                logits = model(b_feats, b_coords)
                loss = criterion(logits, b_lbl) / float(cfg.grad_accum)

            if scaler is not None and use_scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            running_loss += float(loss.detach().item()) * float(cfg.grad_accum)

            if step % cfg.grad_accum == 0 or step == cfg.steps_per_epoch:
                if scaler is not None and use_scaler:
                    scaler.unscale_(optimizer)
                    if cfg.grad_clip_norm > 0:
                        nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_norm)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    if cfg.grad_clip_norm > 0:
                        nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_norm)
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                ema.update(model)

        avg_loss = running_loss / max(cfg.steps_per_epoch, 1)
        should_eval = (epoch % cfg.eval_every == 0) or (epoch == cfg.epochs)
        val_metrics: dict[str, Any] | None = None

        if should_eval and val_chunks:
            val_metrics = evaluate_chunks_sliding_window(
                ema.ema,
                val_chunks,
                num_classes=cfg.num_classes,
                class_names=class_names,
                norm_stats=norm_stats,
                voxel_size_m=cfg.voxel_size_m,
                tile_size_m=cfg.crop_size_m,
                stride_m=cfg.eval_stride_m,
                use_local_z=cfg.use_local_z,
                use_intensity=cfg.use_intensity,
                device=dev,
                amp=cfg.amp,
            )

        dt = time.perf_counter() - t0
        rec: dict[str, Any] = {
            "epoch": epoch,
            "train_loss": round(avg_loss, 5),
            "lr": round(optimizer.param_groups[0]["lr"], 7),
            "sec": round(dt, 2),
        }
        if val_metrics is not None:
            miou = float(val_metrics["miou_gt_present"])
            oa = float(val_metrics["overall_accuracy"])
            rec["val_miou"] = round(miou, 5)
            rec["val_oa"] = round(oa, 5)
            print(
                f"[Epoch {epoch:03d}/{cfg.epochs:03d}] loss={avg_loss:.4f} | "
                f"val_mIoU={100.0 * miou:.2f}% | val_OA={100.0 * oa:.2f}% | {dt:.1f}s",
                flush=True,
            )
            if miou > best_miou:
                best_miou = miou
                if out_root is not None:
                    save_checkpoint(
                        out_root / best_ckpt_name,
                        model=ema.ema,
                        cfg=cfg,
                        norm_stats=norm_stats,
                        class_names=class_names,
                        epoch=epoch,
                        val_metrics=val_metrics,
                    )
        else:
            print(f"[Epoch {epoch:03d}/{cfg.epochs:03d}] loss={avg_loss:.4f} | {dt:.1f}s", flush=True)

        history.append(rec)
        if out_root is not None:
            save_checkpoint(
                out_root / "last.pt",
                model=model,
                cfg=cfg,
                norm_stats=norm_stats,
                class_names=class_names,
                epoch=epoch,
                val_metrics=val_metrics,
                optimizer_state=optimizer.state_dict(),
                ema_state=ema.ema.state_dict(),
            )
            (out_root / "train_history.json").write_text(
                json.dumps(
                    {
                        "config": asdict(cfg),
                        "norm_stats": norm_stats,
                        "best_val_miou": best_miou,
                        "history": history,
                    },
                    indent=2,
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

    return {
        "model": ema.ema,
        "norm_stats": norm_stats,
        "best_val_miou": best_miou,
        "history": history,
    }
