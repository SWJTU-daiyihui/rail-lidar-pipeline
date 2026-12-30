"""Lower dynamic sparse 3D ResUNet into a pure Gather+MatMul+BN ONNX graph (zero ScatterAdd atomics).

Key deployment formulation:
  1. Host preprocessor builds a dense `(N_l, 27)` neighbor index matrix per spatial level `l=0..4`
     with sentinel value `N_l` pointing to a 1-row zero-padded boundary feature vector.
  2. `SubMConv3d` lowers to 27 unrolled `Gather + MatMul + Add` ops (deterministic, TensorCore GEMM).
  3. `OctantDownConv3d` lowers to an `(M_l, 8)` index matrix + 8 unrolled `Gather + MatMul + Add` ops.
  4. `OctantUpConv3d` lowers to a single `(M_l, C_in) @ (C_in, 8*C_out)` GEMM followed by a single
     1D flat index `Gather` (`parent_coarse_idx * 8 + octant_id`).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from rail_lidar.models import SparseResUNet3D
from rail_lidar.models.resunet import SparseResBlock3d
from rail_lidar.sparse import (
    OctantHierarchyTable,
    SubMNeighborTable,
    build_stride2_octant_table,
    build_subm3x3_table,
)

_OFF_CENTER_SLOTS: tuple[int, ...] = tuple(s for s in range(27) if s != 13)


@dataclass(frozen=True)
class ONNXSparseTopology:
    """Precomputed 5-level dense gather index tensors for one sparse batch/tile."""

    nbr_0: torch.Tensor       # (N0, 27) int64
    nbr_1: torch.Tensor       # (N1, 27) int64
    nbr_2: torch.Tensor       # (N2, 27) int64
    nbr_3: torch.Tensor       # (N3, 27) int64
    nbr_4: torch.Tensor       # (N4, 27) int64
    oct_down_0: torch.Tensor  # (N1, 8)  int64
    oct_down_1: torch.Tensor  # (N2, 8)  int64
    oct_down_2: torch.Tensor  # (N3, 8)  int64
    oct_down_3: torch.Tensor  # (N4, 8)  int64
    oct_up_0: torch.Tensor    # (N0,)    int64
    oct_up_1: torch.Tensor    # (N1,)    int64
    oct_up_2: torch.Tensor    # (N2,)    int64
    oct_up_3: torch.Tensor    # (N3,)    int64

    def as_tuple(self) -> tuple[torch.Tensor, ...]:
        return (
            self.nbr_0, self.nbr_1, self.nbr_2, self.nbr_3, self.nbr_4,
            self.oct_down_0, self.oct_down_1, self.oct_down_2, self.oct_down_3,
            self.oct_up_0, self.oct_up_1, self.oct_up_2, self.oct_up_3,
        )

    def as_ort_feed(self, features: np.ndarray) -> dict[str, np.ndarray]:
        names = (
            "nbr_0", "nbr_1", "nbr_2", "nbr_3", "nbr_4",
            "oct_down_0", "oct_down_1", "oct_down_2", "oct_down_3",
            "oct_up_0", "oct_up_1", "oct_up_2", "oct_up_3",
        )
        feed: dict[str, np.ndarray] = {"features": np.asarray(features, dtype=np.float32)}
        for nm, ten in zip(names, self.as_tuple()):
            feed[nm] = ten.detach().cpu().numpy().astype(np.int64, copy=False)
        return feed


def _subm_table_to_nbr_matrix(table: SubMNeighborTable, device: torch.device) -> torch.Tensor:
    n = table.num_voxels
    nbr = torch.full((n, 27), n, dtype=torch.int64, device=device)
    if n > 0:
        nbr[:, 13] = torch.arange(n, dtype=torch.int64, device=device)
        for slot, src, dst in table.edges:
            nbr[dst, slot] = src
    return nbr


def _octant_table_to_gather_indices(
    hier: OctantHierarchyTable,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    n_fine = hier.num_fine
    n_coarse = hier.num_coarse
    down_mat = torch.full((n_coarse, 8), n_fine, dtype=torch.int64, device=device)
    up_flat = torch.zeros((n_fine,), dtype=torch.int64, device=device)
    for o, f_idx, c_idx in hier.octants:
        down_mat[c_idx, o] = f_idx
        up_flat[f_idx] = c_idx * 8 + int(o)
    return down_mat, up_flat


@torch.no_grad()
def precompute_onnx_topology(coords: torch.Tensor) -> ONNXSparseTopology:
    """Precompute the 13 static-rank topology index tensors for a `(N, 4)` coordinate batch."""
    dev = coords.device
    nbrs: list[torch.Tensor] = []
    downs: list[torch.Tensor] = []
    ups: list[torch.Tensor] = []

    t0 = build_subm3x3_table(coords)
    nbrs.append(_subm_table_to_nbr_matrix(t0, dev))

    cur_coords = coords
    for _ in range(4):
        hier = build_stride2_octant_table(cur_coords)
        d_mat, u_flat = _octant_table_to_gather_indices(hier, dev)
        downs.append(d_mat)
        ups.append(u_flat)
        ti = build_subm3x3_table(hier.coarse_coords)
        nbrs.append(_subm_table_to_nbr_matrix(ti, dev))
        cur_coords = hier.coarse_coords

    return ONNXSparseTopology(
        nbr_0=nbrs[0], nbr_1=nbrs[1], nbr_2=nbrs[2], nbr_3=nbrs[3], nbr_4=nbrs[4],
        oct_down_0=downs[0], oct_down_1=downs[1], oct_down_2=downs[2], oct_down_3=downs[3],
        oct_up_0=ups[0], oct_up_1=ups[1], oct_up_2=ups[2], oct_up_3=ups[3],
    )


def _traceable_subm_conv(x: torch.Tensor, weight: torch.Tensor, nbr: torch.Tensor) -> torch.Tensor:
    w = weight.to(dtype=x.dtype)
    x_pad = F.pad(x, (0, 0, 0, 1))
    out = x @ w[13]
    for s in _OFF_CENTER_SLOTS:
        out = out + x_pad.index_select(0, nbr[:, s]) @ w[s]
    return out


def _traceable_octant_down(x_fine: torch.Tensor, weight: torch.Tensor, oct_down: torch.Tensor) -> torch.Tensor:
    w = weight.to(dtype=x_fine.dtype)
    x_pad = F.pad(x_fine, (0, 0, 0, 1))
    out = x_pad.index_select(0, oct_down[:, 0]) @ w[0]
    for o in range(1, 8):
        out = out + x_pad.index_select(0, oct_down[:, o]) @ w[o]
    return out


def _traceable_octant_up(x_coarse: torch.Tensor, weight: torch.Tensor, oct_up_flat: torch.Tensor) -> torch.Tensor:
    w = weight.to(dtype=x_coarse.dtype)
    c_in = w.shape[1]
    c_out = w.shape[2]
    w_flat = w.permute(1, 0, 2).contiguous().view(c_in, 8 * c_out)
    proj_all = (x_coarse @ w_flat).view(-1, c_out)
    return proj_all.index_select(0, oct_up_flat)


def _traceable_res_block(blk: SparseResBlock3d, x: torch.Tensor, nbr: torch.Tensor) -> torch.Tensor:
    residual = x
    if blk.shortcut is not None and blk.shortcut_bn is not None:
        residual = blk.shortcut_bn(blk.shortcut(x))
    out = F.silu(blk.bn1(_traceable_subm_conv(x, blk.conv1.weight, nbr)))
    out = blk.bn2(_traceable_subm_conv(out, blk.conv2.weight, nbr))
    return F.silu(out + residual)


class TraceableSparseResUNet3D(nn.Module):
    """ONNX-traceable wrapper sharing exact weights with a trained `SparseResUNet3D`."""

    def __init__(self, model: SparseResUNet3D) -> None:
        super().__init__()
        self.model = model.eval()

    def forward(
        self,
        features: torch.Tensor,
        nbr_0: torch.Tensor,
        nbr_1: torch.Tensor,
        nbr_2: torch.Tensor,
        nbr_3: torch.Tensor,
        nbr_4: torch.Tensor,
        oct_down_0: torch.Tensor,
        oct_down_1: torch.Tensor,
        oct_down_2: torch.Tensor,
        oct_down_3: torch.Tensor,
        oct_up_0: torch.Tensor,
        oct_up_1: torch.Tensor,
        oct_up_2: torch.Tensor,
        oct_up_3: torch.Tensor,
    ) -> torch.Tensor:
        bb = self.model.backbone
        nbrs = (nbr_0, nbr_1, nbr_2, nbr_3, nbr_4)
        downs = (oct_down_0, oct_down_1, oct_down_2, oct_down_3)
        ups = (oct_up_0, oct_up_1, oct_up_2, oct_up_3)

        x = F.silu(bb.stem_bn(_traceable_subm_conv(features, bb.stem_conv.weight, nbrs[0])))
        for blk in bb.enc0:
            x = _traceable_res_block(blk, x, nbrs[0])

        skips = [x]
        for i in range(4):
            x = F.silu(bb.down_bns[i](_traceable_octant_down(x, bb.downs[i].weight, downs[i])))
            for blk in bb.encs[i]:
                x = _traceable_res_block(blk, x, nbrs[i + 1])
            if i < 3:
                skips.append(x)

        for j in range(4):
            lvl = 3 - j
            x = F.silu(bb.up_bns[j](_traceable_octant_up(x, bb.ups[j].weight, ups[lvl])))
            x = torch.cat([x, skips[lvl]], dim=1)
            x = _traceable_res_block(bb.decs[j], x, nbrs[lvl])

        # Head index 1 is the Linear layer (index 0 is Dropout/Identity in eval mode)
        linear_head = self.model.head[1]
        return linear_head(x)


def _make_dummy_trace_inputs(model: SparseResUNet3D) -> tuple[torch.Tensor, ONNXSparseTopology]:
    torch.manual_seed(0)
    grid = torch.stack(
        torch.meshgrid(
            torch.arange(0, 18, 2, dtype=torch.int32),
            torch.arange(0, 18, 2, dtype=torch.int32),
            torch.arange(0, 18, 2, dtype=torch.int32),
            indexing="ij",
        ),
        dim=-1,
    ).reshape(-1, 3)
    bcol = torch.zeros((len(grid), 1), dtype=torch.int32)
    dummy_coords = torch.cat([bcol, grid], dim=1)
    dummy_feats = torch.randn((len(dummy_coords), model.in_channels), dtype=torch.float32)
    return dummy_feats, precompute_onnx_topology(dummy_coords)


@torch.no_grad()
def export_sparse_resunet_torchscript(
    model: SparseResUNet3D,
    ts_path: str | Path | None = None,
) -> torch.jit.ScriptModule:
    """Trace `SparseResUNet3D` into a dynamic-voxel-count TorchScript module (`libtorch` C++ ready)."""
    traceable = TraceableSparseResUNet3D(model).cpu().eval()
    dummy_feats, topo = _make_dummy_trace_inputs(model)
    scripted = torch.jit.trace(traceable, (dummy_feats, *topo.as_tuple()), check_trace=True)
    if ts_path is not None:
        out = Path(ts_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        scripted.save(str(out))
    return scripted


def export_sparse_resunet_onnx(
    model: SparseResUNet3D,
    onnx_path: str | Path,
    *,
    opset_version: int = 17,
) -> Path:
    """Export `SparseResUNet3D` to a dynamic-voxel-count `.onnx` graph."""
    out = Path(onnx_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    traceable = TraceableSparseResUNet3D(model).cpu().eval()
    dummy_feats, topo = _make_dummy_trace_inputs(model)

    input_names = [
        "features",
        "nbr_0", "nbr_1", "nbr_2", "nbr_3", "nbr_4",
        "oct_down_0", "oct_down_1", "oct_down_2", "oct_down_3",
        "oct_up_0", "oct_up_1", "oct_up_2", "oct_up_3",
    ]
    dynamic_axes = {
        "features": {0: "N0"},
        "logits": {0: "N0"},
        "nbr_0": {0: "N0"},
        "nbr_1": {0: "N1"},
        "nbr_2": {0: "N2"},
        "nbr_3": {0: "N3"},
        "nbr_4": {0: "N4"},
        "oct_down_0": {0: "N1"},
        "oct_down_1": {0: "N2"},
        "oct_down_2": {0: "N3"},
        "oct_down_3": {0: "N4"},
        "oct_up_0": {0: "N0"},
        "oct_up_1": {0: "N1"},
        "oct_up_2": {0: "N2"},
        "oct_up_3": {0: "N3"},
    }

    torch.onnx.export(
        traceable,
        (dummy_feats, *topo.as_tuple()),
        str(out),
        input_names=input_names,
        output_names=["logits"],
        dynamic_axes=dynamic_axes,
        opset_version=opset_version,
        do_constant_folding=True,
        dynamo=False,
    )
    return out


def run_onnx_tile_inference(
    ort_session: Any,
    features: np.ndarray,
    coords_4d: torch.Tensor,
) -> np.ndarray:
    """Run ONNX Runtime inference on a sparse tile given `(N, C)` features and `(N, 4)` coords."""
    topo = precompute_onnx_topology(coords_4d)
    feed = topo.as_ort_feed(features)
    (logits,) = ort_session.run(["logits"], feed)
    return np.asarray(logits, dtype=np.float32)
