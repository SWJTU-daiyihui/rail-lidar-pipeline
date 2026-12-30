"""4-stage Sparse 3D Residual U-Net built on zero-compilation-dependency sparse ops."""

from __future__ import annotations

import torch
import torch.nn as nn

from rail_lidar.sparse import (
    OctantDownConv3d,
    OctantHierarchyTable,
    OctantUpConv3d,
    SparseResBlock3d,
    SubMConv3d,
    SubMNeighborTable,
    build_stride2_octant_table,
    build_subm3x3_table,
    safe_batch_norm1d,
)


class SparseResUNetBackbone(nn.Module):
    """Hierarchical 4-stage Sparse 3D ResUNet encoder-decoder backbone.

    Channel progression across spatial strides `(1x, 2x, 4x, 8x, 16x)`:
        `(base, 2*base, 4*base, 8*base, 8*base)`.
    """

    def __init__(
        self,
        in_channels: int = 6,
        base_channels: int = 32,
        block_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.base_channels = int(base_channels)
        cs = (
            self.base_channels,
            self.base_channels * 2,
            self.base_channels * 4,
            self.base_channels * 8,
            self.base_channels * 8,
        )
        self.stage_channels = cs
        self.out_channels = cs[0]

        self.stem_conv = SubMConv3d(self.in_channels, cs[0])
        self.stem_bn = nn.BatchNorm1d(cs[0])
        self.act = nn.SiLU(inplace=True)

        self.enc0 = nn.ModuleList([
            SparseResBlock3d(cs[0], cs[0], dropout=block_dropout),
            SparseResBlock3d(cs[0], cs[0], dropout=block_dropout),
        ])

        self.downs = nn.ModuleList()
        self.down_bns = nn.ModuleList()
        self.encs = nn.ModuleList()
        for i in range(4):
            self.downs.append(OctantDownConv3d(cs[i], cs[i + 1]))
            self.down_bns.append(nn.BatchNorm1d(cs[i + 1]))
            self.encs.append(
                nn.ModuleList([
                    SparseResBlock3d(cs[i + 1], cs[i + 1], dropout=block_dropout),
                    SparseResBlock3d(cs[i + 1], cs[i + 1], dropout=block_dropout),
                ])
            )

        self.ups = nn.ModuleList()
        self.up_bns = nn.ModuleList()
        self.decs = nn.ModuleList()
        for i in range(3, -1, -1):
            self.ups.append(OctantUpConv3d(cs[i + 1], cs[i]))
            self.up_bns.append(nn.BatchNorm1d(cs[i]))
            self.decs.append(SparseResBlock3d(cs[i] * 2, cs[i], dropout=block_dropout))

    def forward(self, features: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
        """Run full encoder-decoder over `(N, C_in)` features and `(N, 4)` `[batch, ix, iy, iz]` coords."""
        if features.shape[0] != coords.shape[0]:
            raise ValueError(
                f"features ({features.shape[0]}) and coords ({coords.shape[0]}) row count mismatch."
            )
        if features.shape[0] == 0:
            return features.new_zeros((0, self.out_channels))

        subm_tables: list[SubMNeighborTable] = []
        hierarchies: list[OctantHierarchyTable] = []
        skips: list[torch.Tensor] = []

        t0 = build_subm3x3_table(coords)
        subm_tables.append(t0)
        x = self.act(safe_batch_norm1d(self.stem_bn, self.stem_conv(features, t0)))
        for blk in self.enc0:
            x = blk(x, t0)
        skips.append(x)

        cur_coords = coords
        for i in range(4):
            hier = build_stride2_octant_table(cur_coords)
            hierarchies.append(hier)
            x = self.act(safe_batch_norm1d(self.down_bns[i], self.downs[i](x, hier)))
            ti = build_subm3x3_table(hier.coarse_coords)
            for blk in self.encs[i]:
                x = blk(x, ti)
            if i < 3:
                subm_tables.append(ti)
                skips.append(x)
            cur_coords = hier.coarse_coords

        for j in range(4):
            lvl = 3 - j
            x = self.act(safe_batch_norm1d(self.up_bns[j], self.ups[j](x, hierarchies[lvl])))
            x = torch.cat([x, skips[lvl]], dim=1)
            x = self.decs[j](x, subm_tables[lvl])

        return x


class SparseResUNet3D(nn.Module):
    """End-to-end Sparse 3D ResUNet voxel semantic segmentation model."""

    def __init__(
        self,
        in_channels: int = 6,
        num_classes: int = 11,
        base_channels: int = 32,
        head_dropout: float = 0.1,
        block_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.num_classes = int(num_classes)
        self.base_channels = int(base_channels)

        self.backbone = SparseResUNetBackbone(
            in_channels=self.in_channels,
            base_channels=self.base_channels,
            block_dropout=block_dropout,
        )
        self.head = nn.Sequential(
            nn.Dropout(p=head_dropout) if head_dropout > 0.0 else nn.Identity(),
            nn.Linear(self.backbone.out_channels, self.num_classes),
        )

    def forward(self, features: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
        voxel_embed = self.backbone(features, coords)
        return self.head(voxel_embed)
