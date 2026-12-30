"""Imbalanced 3D point cloud segmentation losses (Weighted CE + Lovasz-Softmax / Dice) and EMA."""

from __future__ import annotations

from copy import deepcopy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_tempered_class_weights(
    counts: np.ndarray,
    *,
    power: float = 0.25,
    w_min: float = 0.3,
    w_max: float = 4.0,
) -> np.ndarray:
    """Compute power-tempered inverse frequency weights over classes present in training data."""
    counts_f = np.asarray(counts, dtype=np.float64)
    present = counts_f > 0
    weights = np.ones(len(counts_f), dtype=np.float64)
    if present.any():
        freq = counts_f[present] / counts_f[present].sum()
        raw = np.power(np.maximum(freq, 1e-12), -float(power))
        raw = raw / raw.mean()
        weights[present] = np.clip(raw, w_min, w_max)
    return weights.astype(np.float32)


def _lovasz_grad(gt_sorted: torch.Tensor) -> torch.Tensor:
    """Compute gradient of the Lovasz extension w.r.t. sorted errors."""
    p = int(gt_sorted.numel())
    gts = gt_sorted.sum()
    intersection = gts - gt_sorted.float().cumsum(0)
    union = gts + (1.0 - gt_sorted.float()).cumsum(0)
    jaccard = 1.0 - intersection / union.clamp(min=1e-6)
    if p > 1:
        jaccard[1:p] = jaccard[1:p] - jaccard[0:-1]
    return jaccard


def lovasz_softmax_loss(
    probs: torch.Tensor,
    labels: torch.Tensor,
    *,
    ignore_index: int = -1,
) -> torch.Tensor:
    """Multi-class Lovasz-Softmax loss (computed in float32 for AMP stability)."""
    valid = labels != ignore_index
    if not valid.any():
        return probs.sum() * 0.0
    probs_v = probs[valid].float()
    labels_v = labels[valid]
    num_classes = probs_v.shape[1]

    class_losses: list[torch.Tensor] = []
    for cls in range(num_classes):
        fg = (labels_v == cls).float()
        if fg.sum() == 0:
            continue
        errors = (fg - probs_v[:, cls]).abs()
        errors_sorted, perm = torch.sort(errors, dim=0, descending=True)
        fg_sorted = fg[perm]
        class_losses.append(torch.dot(errors_sorted, _lovasz_grad(fg_sorted)))

    if not class_losses:
        return probs.sum() * 0.0
    return torch.stack(class_losses).mean()


def multiclass_dice_loss(
    probs: torch.Tensor,
    labels: torch.Tensor,
    *,
    ignore_index: int = -1,
) -> torch.Tensor:
    """Soft multi-class Dice loss averaged over classes present in the current batch."""
    valid = labels != ignore_index
    if not valid.any():
        return probs.sum() * 0.0
    probs_v = probs[valid].float()
    labels_v = labels[valid]
    onehot = F.one_hot(labels_v, num_classes=probs_v.shape[1]).float()
    inter = (probs_v * onehot).sum(dim=0)
    union = probs_v.sum(dim=0) + onehot.sum(dim=0)
    present = onehot.sum(dim=0) > 0
    dice = (2.0 * inter + 1e-6) / (union + 1e-6)
    return 1.0 - dice[present].mean()


class HybridSegmentationLoss(nn.Module):
    """Tempered class-weighted Cross-Entropy combined with Lovasz-Softmax or Dice loss."""

    def __init__(
        self,
        class_weights: torch.Tensor | np.ndarray | None = None,
        *,
        mode: str = "ce_lovasz",
        aux_weight: float = 0.7,
        label_smoothing: float = 0.02,
        ignore_index: int = -1,
    ) -> None:
        super().__init__()
        if mode not in ("ce_lovasz", "ce_dice", "ce_only"):
            raise ValueError(f"Unsupported loss mode: {mode}")
        self.mode = mode
        self.aux_weight = float(aux_weight)
        self.label_smoothing = float(label_smoothing)
        self.ignore_index = int(ignore_index)

        if class_weights is not None:
            w_tensor = torch.as_tensor(class_weights, dtype=torch.float32)
            self.register_buffer("class_weights", w_tensor)
        else:
            self.class_weights = None

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        logits_f = logits.float()
        ce = F.cross_entropy(
            logits_f,
            labels,
            weight=self.class_weights,
            ignore_index=self.ignore_index,
            label_smoothing=self.label_smoothing,
        )
        if self.mode == "ce_only" or self.aux_weight <= 0.0:
            return ce
        probs = torch.softmax(logits_f, dim=1)
        if self.mode == "ce_dice":
            aux = multiclass_dice_loss(probs, labels, ignore_index=self.ignore_index)
        else:
            aux = lovasz_softmax_loss(probs, labels, ignore_index=self.ignore_index)
        return ce + self.aux_weight * aux


class ModelEMA:
    """Exponential moving average shadow copy of model weights and floating-point buffers."""

    def __init__(self, model: nn.Module, decay: float = 0.99) -> None:
        self.ema = deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay = float(decay)
        self.num_updates = 0

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.num_updates += 1
        d = min(self.decay, float(1 + self.num_updates) / float(10 + self.num_updates))
        for ep, p in zip(self.ema.parameters(), model.parameters()):
            ep.data.mul_(d).add_(p.data, alpha=1.0 - d)
        for eb, b in zip(self.ema.buffers(), model.buffers()):
            if eb.dtype.is_floating_point:
                eb.data.mul_(d).add_(b.data, alpha=1.0 - d)
            else:
                eb.data.copy_(b.data)
