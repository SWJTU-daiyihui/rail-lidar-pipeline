"""Collision-free 64-bit coordinate hashing and sparse neighbor lookup tables."""

from __future__ import annotations

from dataclasses import dataclass
import torch

# 13 positive half-space offsets in {-1, 0, 1}^3 with their linear kernel slots:
# slot(dx, dy, dz) = (dx + 1) * 9 + (dy + 1) * 3 + (dz + 1), center (0, 0, 0) == 13.
_HALF_SPACE_OFFSETS_3D: tuple[tuple[int, int, int, int, int], ...] = tuple(
    (
        dx,
        dy,
        dz,
        (dx + 1) * 9 + (dy + 1) * 3 + (dz + 1),
        (-dx + 1) * 9 + (-dy + 1) * 3 + (-dz + 1),
    )
    for dx in (-1, 0, 1)
    for dy in (-1, 0, 1)
    for dz in (-1, 0, 1)
    if (dx, dy, dz) > (0, 0, 0)
)


@dataclass(frozen=True)
class SubMNeighborTable:
    """Precomputed 3x3x3 submanifold neighbor edge index pairs for active voxels.

    Attributes:
        num_voxels: Total number of active voxels `N`.
        edges: List of `(kernel_slot, src_indices, dst_indices)` for off-center slots `!= 13`,
            where `coords[src] == coords[dst] + offset(kernel_slot)` within the same batch item.
    """

    num_voxels: int
    edges: list[tuple[int, torch.Tensor, torch.Tensor]]


@dataclass(frozen=True)
class OctantHierarchyTable:
    """Precomputed stride-2 2x2x2 octant downsampling and inverse upsampling index table.

    Attributes:
        coarse_coords: Deduplicated `(M, 4)` int32 coarse `[batch, cx, cy, cz]` coordinates.
        num_fine: Number of fine active voxels `N`.
        num_coarse: Number of coarse active voxels `M`.
        inverse: `(N,)` int64 tensor mapping each fine voxel index to its coarse voxel index.
        octants: List of `(octant_id, fine_indices, coarse_indices)` for occupied octants `0..7`.
    """

    coarse_coords: torch.Tensor
    num_fine: int
    num_coarse: int
    inverse: torch.Tensor
    octants: list[tuple[int, torch.Tensor, torch.Tensor]]


def pack_batch_coords(coords: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int, int]]:
    """Pack `(N, 4)` `[batch, x, y, z]` integer coordinates into collision-free int64 keys.

    Shifts spatial axes by `-min + 1` with `+2` upper padding so negative coordinates
    and `±1` neighbor queries never underflow or wrap across axes or batch items.
    """
    if coords.ndim != 2 or coords.shape[1] != 4:
        raise ValueError(f"Expected coords of shape (N, 4), got {tuple(coords.shape)}")
    if coords.shape[0] == 0:
        empty = torch.empty((0,), dtype=torch.int64, device=coords.device)
        return empty, (2, 2, 2)

    c64 = coords.to(torch.int64)
    b = c64[:, 0]
    if int(b.min().item()) < 0:
        raise ValueError("Batch index coords[:, 0] must be non-negative.")

    xyz = c64[:, 1:]
    xyz_min = xyz.min(dim=0).values
    shifted = xyz - xyz_min + 1  # Strictly >= 1, so shifted + (-1) >= 0

    sx = int(shifted[:, 0].max().item()) + 2
    sy = int(shifted[:, 1].max().item()) + 2
    sz = int(shifted[:, 2].max().item()) + 2
    b_max = int(b.max().item()) + 1

    if (b_max * sx * sy * sz) >= (1 << 62):
        raise OverflowError(
            f"Coordinate bounding box ({b_max}, {sx}, {sy}, {sz}) exceeds int64 packing limit."
        )

    keys = ((b * sx + shifted[:, 0]) * sy + shifted[:, 1]) * sz + shifted[:, 2]
    return keys, (sx, sy, sz)


@torch.no_grad()
def build_subm3x3_table(coords: torch.Tensor) -> SubMNeighborTable:
    """Build 3x3x3 submanifold neighbor edge table via 13 symmetric half-space binary searches."""
    n = int(coords.shape[0])
    if n <= 1:
        return SubMNeighborTable(num_voxels=n, edges=[])

    keys, (_, sy, sz) = pack_batch_coords(coords)
    sorted_keys, order = torch.sort(keys)
    stride_x = sy * sz
    stride_y = sz

    edges: list[tuple[int, torch.Tensor, torch.Tensor]] = []
    for dx, dy, dz, slot_pos, slot_neg in _HALF_SPACE_OFFSETS_3D:
        delta = dx * stride_x + dy * stride_y + dz
        query = keys + delta
        pos = torch.searchsorted(sorted_keys, query).clamp_(max=n - 1)
        hit = sorted_keys[pos] == query
        if not hit.any():
            continue
        idx_i = torch.nonzero(hit, as_tuple=False).squeeze(1)
        idx_j = order[pos[hit]]
        # coord[j] == coord[i] + d:
        #   at output i, neighbor j is at +d (slot_pos);
        #   at output j, neighbor i is at -d (slot_neg).
        edges.append((slot_neg, idx_i, idx_j))
        edges.append((slot_pos, idx_j, idx_i))

    return SubMNeighborTable(num_voxels=n, edges=edges)


@torch.no_grad()
def build_stride2_octant_table(fine_coords: torch.Tensor) -> OctantHierarchyTable:
    """Build exact 2x2x2 stride-2 downsampling and inverse upsampling index table."""
    if fine_coords.ndim != 2 or fine_coords.shape[1] != 4:
        raise ValueError(f"Expected fine_coords of shape (N, 4), got {tuple(fine_coords.shape)}")

    n_fine = int(fine_coords.shape[0])
    if n_fine == 0:
        empty_c = torch.empty((0, 4), dtype=torch.int32, device=fine_coords.device)
        empty_inv = torch.empty((0,), dtype=torch.int64, device=fine_coords.device)
        return OctantHierarchyTable(empty_c, 0, 0, empty_inv, [])

    b = fine_coords[:, 0:1]
    xyz = fine_coords[:, 1:]
    coarse_xyz = torch.div(xyz, 2, rounding_mode="floor")
    coarse_raw = torch.cat([b, coarse_xyz], dim=1)

    ckeys, _ = pack_batch_coords(coarse_raw)
    perm = torch.argsort(ckeys)
    sorted_ckeys = ckeys[perm]

    is_new = torch.ones(n_fine, dtype=torch.bool, device=fine_coords.device)
    if n_fine > 1:
        is_new[1:] = sorted_ckeys[1:] != sorted_ckeys[:-1]

    first_pos = perm[is_new]
    coarse_coords = coarse_raw[first_pos].to(torch.int32)
    n_coarse = int(coarse_coords.shape[0])

    inv_sorted = torch.cumsum(is_new.to(torch.int64), dim=0) - 1
    inverse = torch.empty_like(inv_sorted)
    inverse[perm] = inv_sorted

    octant_id = ((xyz[:, 0] & 1) * 4 + (xyz[:, 1] & 1) * 2 + (xyz[:, 2] & 1)).to(torch.int64)
    octants: list[tuple[int, torch.Tensor, torch.Tensor]] = []
    for o in range(8):
        f_idx = torch.nonzero(octant_id == o, as_tuple=False).squeeze(1)
        if f_idx.numel() > 0:
            octants.append((o, f_idx, inverse[f_idx]))

    return OctantHierarchyTable(
        coarse_coords=coarse_coords,
        num_fine=n_fine,
        num_coarse=n_coarse,
        inverse=inverse,
        octants=octants,
    )
