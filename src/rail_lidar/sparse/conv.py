"""Custom autograd sparse 3D convolution, octant pooling, and residual building blocks."""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .tables import OctantHierarchyTable, SubMNeighborTable


class _SubMConv3dFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        table: SubMNeighborTable,
    ) -> torch.Tensor:
        w = weight.to(dtype=x.dtype)
        out = x @ w[13]
        for slot, src, dst in table.edges:
            out.index_add_(0, dst, x.index_select(0, src) @ w[slot])
        ctx.save_for_backward(x, weight)
        ctx.edges = table.edges
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x, weight = ctx.saved_tensors
        go = grad_out.to(dtype=x.dtype)
        w = weight.to(dtype=x.dtype)

        grad_x = go @ w[13].t()
        grad_w = torch.zeros_like(w)
        grad_w[13] = x.t() @ go

        for slot, src, dst in ctx.edges:
            xs = x.index_select(0, src)
            gd = go.index_select(0, dst)
            grad_w[slot] = xs.t() @ gd
            grad_x.index_add_(0, src, gd @ w[slot].t())

        return grad_x, grad_w.to(dtype=weight.dtype), None


class _OctantDownConv3dFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x_fine: torch.Tensor,
        weight: torch.Tensor,
        hierarchy: OctantHierarchyTable,
    ) -> torch.Tensor:
        w = weight.to(dtype=x_fine.dtype)
        out = x_fine.new_zeros((hierarchy.num_coarse, w.shape[2]))
        for o, f_idx, c_idx in hierarchy.octants:
            out.index_add_(0, c_idx, x_fine.index_select(0, f_idx) @ w[o])
        ctx.save_for_backward(x_fine, weight)
        ctx.octants = hierarchy.octants
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_fine, weight = ctx.saved_tensors
        go = grad_out.to(dtype=x_fine.dtype)
        w = weight.to(dtype=x_fine.dtype)

        grad_x = torch.zeros_like(x_fine)
        grad_w = torch.zeros_like(w)
        for o, f_idx, c_idx in ctx.octants:
            xf = x_fine.index_select(0, f_idx)
            gc = go.index_select(0, c_idx)
            grad_w[o] = xf.t() @ gc
            grad_x.index_copy_(0, f_idx, gc @ w[o].t())

        return grad_x, grad_w.to(dtype=weight.dtype), None


class _OctantUpConv3dFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x_coarse: torch.Tensor,
        weight: torch.Tensor,
        hierarchy: OctantHierarchyTable,
    ) -> torch.Tensor:
        w = weight.to(dtype=x_coarse.dtype)
        out = x_coarse.new_zeros((hierarchy.num_fine, w.shape[2]))
        for o, f_idx, c_idx in hierarchy.octants:
            out.index_copy_(0, f_idx, x_coarse.index_select(0, c_idx) @ w[o])
        ctx.save_for_backward(x_coarse, weight)
        ctx.octants = hierarchy.octants
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_coarse, weight = ctx.saved_tensors
        go = grad_out.to(dtype=x_coarse.dtype)
        w = weight.to(dtype=x_coarse.dtype)

        grad_c = torch.zeros_like(x_coarse)
        grad_w = torch.zeros_like(w)
        for o, f_idx, c_idx in ctx.octants:
            xc = x_coarse.index_select(0, c_idx)
            gf = go.index_select(0, f_idx)
            grad_w[o] = xc.t() @ gf
            grad_c.index_add_(0, c_idx, gf @ w[o].t())

        return grad_c, grad_w.to(dtype=weight.dtype), None


class SubMConv3d(nn.Module):
    """3x3x3 Submanifold Sparse Convolution preserving the active voxel support."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.weight = nn.Parameter(torch.empty(27, self.in_channels, self.out_channels))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        bound = 1.0 / math.sqrt(max(9 * self.in_channels, 1))
        nn.init.uniform_(self.weight, -bound, bound)

    def forward(self, x: torch.Tensor, table: SubMNeighborTable) -> torch.Tensor:
        if x.shape[0] != table.num_voxels:
            raise ValueError(
                f"Feature count ({x.shape[0]}) does not match neighbor table ({table.num_voxels})."
            )
        if x.shape[0] == 0:
            return x.new_zeros((0, self.out_channels))
        return _SubMConv3dFn.apply(x, self.weight, table)


class OctantDownConv3d(nn.Module):
    """2x2x2 Stride-2 Sparse Octant Downsampling Convolution."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.weight = nn.Parameter(torch.empty(8, self.in_channels, self.out_channels))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        bound = 1.0 / math.sqrt(max(4 * self.in_channels, 1))
        nn.init.uniform_(self.weight, -bound, bound)

    def forward(self, x_fine: torch.Tensor, hierarchy: OctantHierarchyTable) -> torch.Tensor:
        if x_fine.shape[0] != hierarchy.num_fine:
            raise ValueError(
                f"Fine feature count ({x_fine.shape[0]}) != hierarchy.num_fine ({hierarchy.num_fine})."
            )
        if x_fine.shape[0] == 0:
            return x_fine.new_zeros((0, self.out_channels))
        return _OctantDownConv3dFn.apply(x_fine, self.weight, hierarchy)


class OctantUpConv3d(nn.Module):
    """2x2x2 Stride-2 Sparse Octant Transpose/Upsampling Convolution."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.weight = nn.Parameter(torch.empty(8, self.in_channels, self.out_channels))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        bound = 1.0 / math.sqrt(max(self.in_channels, 1))
        nn.init.uniform_(self.weight, -bound, bound)

    def forward(self, x_coarse: torch.Tensor, hierarchy: OctantHierarchyTable) -> torch.Tensor:
        if x_coarse.shape[0] != hierarchy.num_coarse:
            raise ValueError(
                f"Coarse feature count ({x_coarse.shape[0]}) != hierarchy.num_coarse ({hierarchy.num_coarse})."
            )
        if x_coarse.shape[0] == 0:
            return x_coarse.new_zeros((0, self.out_channels))
        return _OctantUpConv3dFn.apply(x_coarse, self.weight, hierarchy)


def safe_batch_norm1d(bn: nn.BatchNorm1d, x: torch.Tensor) -> torch.Tensor:
    """Apply BatchNorm1d safely even when sparse tail crops contain `<= 1` voxel."""
    if x.shape[0] == 0:
        return x
    if x.shape[0] > 1 or not bn.training:
        return bn(x)
    return F.batch_norm(x, bn.running_mean, bn.running_var, bn.weight, bn.bias, False, 0.0, bn.eps)


def pool_octant_mean(val_fine: torch.Tensor, hierarchy: OctantHierarchyTable) -> torch.Tensor:
    """Average-pool auxiliary per-voxel attributes across 2x2x2 octants."""
    if hierarchy.num_coarse == 0:
        return val_fine.new_zeros((0, val_fine.shape[1]))
    acc = torch.zeros((hierarchy.num_coarse, val_fine.shape[1]), device=val_fine.device, dtype=torch.float32)
    cnt = torch.zeros((hierarchy.num_coarse, 1), device=val_fine.device, dtype=torch.float32)
    vf = val_fine.float()
    ones = torch.ones((vf.shape[0], 1), device=vf.device, dtype=torch.float32)
    for _, f_idx, c_idx in hierarchy.octants:
        acc.index_add_(0, c_idx, vf.index_select(0, f_idx))
        cnt.index_add_(0, c_idx, ones.index_select(0, f_idx))
    return (acc / cnt.clamp_min(1.0)).to(dtype=val_fine.dtype)


class SparseResBlock3d(nn.Module):
    """Standard two-layer 3x3x3 submanifold sparse residual block."""

    def __init__(self, in_channels: int, out_channels: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.conv1 = SubMConv3d(in_channels, out_channels)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.act = nn.SiLU(inplace=True)
        self.conv2 = SubMConv3d(out_channels, out_channels)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        if in_channels != out_channels:
            self.shortcut: nn.Module | None = nn.Linear(in_channels, out_channels, bias=False)
            self.shortcut_bn: nn.BatchNorm1d | None = nn.BatchNorm1d(out_channels)
        else:
            self.shortcut = None
            self.shortcut_bn = None

    def forward(self, x: torch.Tensor, table: SubMNeighborTable) -> torch.Tensor:
        residual = x
        if self.shortcut is not None and self.shortcut_bn is not None:
            residual = safe_batch_norm1d(self.shortcut_bn, self.shortcut(x))

        out = self.act(safe_batch_norm1d(self.bn1, self.conv1(x, table)))
        out = self.drop(out)
        out = safe_batch_norm1d(self.bn2, self.conv2(out, table))
        return self.act(out + residual)
