"""Training, checkpointing, and overlapping sliding-window evaluation engines."""

from __future__ import annotations

from .evaluator import evaluate_chunks_sliding_window, predict_chunk_probabilities
from .trainer import (
     CHECKPOINT_SCHEMA,
    ClassBalancedCropSampler,
    TrainConfig,
    fit_segmentation_model,
    load_checkpoint,
    resolve_amp_dtype,
    save_checkpoint,
)

__all__ = [
    "CHECKPOINT_SCHEMA",
    "ClassBalancedCropSampler",
    "TrainConfig",
    "evaluate_chunks_sliding_window",
    "fit_segmentation_model",
    "load_checkpoint",
    "predict_chunk_probabilities",
    "resolve_amp_dtype",
    "save_checkpoint",
]
