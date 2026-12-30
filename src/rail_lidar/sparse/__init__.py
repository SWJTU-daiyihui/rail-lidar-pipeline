"""Pure-PyTorch 3D sparse submanifold and octant convolution operators.

Requires zero external C++/CUDA extension compilation (`spconv` / `MinkowskiEngine`),
running natively on Windows, Linux, and cloud GPUs (Colab T4/L4/A100).
"""

from __future__ import annotations

from .conv import (
    OctantDownConv3d,
    OctantUpConv3d,
    SparseResBlock3d,
    SubMConv3d,
    pool_octant_mean,
    safe_batch_norm1d,
)
from .tables import (
    OctantHierarchyTable,
    SubMNeighborTable,
    build_stride2_octant_table,
    build_subm3x3_table,
    pack_batch_coords,
)

__all__ = [
    "OctantDownConv3d",
    "OctantHierarchyTable",
    "OctantUpConv3d",
    "SparseResBlock3d",
    "SubMConv3d",
    "SubMNeighborTable",
    "build_stride2_octant_table",
    "build_subm3x3_table",
    "pack_batch_coords",
    "pool_octant_mean",
    "safe_batch_norm1d",
]
