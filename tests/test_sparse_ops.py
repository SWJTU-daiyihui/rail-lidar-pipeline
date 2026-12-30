"""Unit tests verifying sparse 3D convolution math against dense PyTorch Conv3d and gradcheck."""

from __future__ import annotations

import unittest
import torch
import torch.nn.functional as F

from rail_lidar.sparse import (
    OctantDownConv3d,
    OctantUpConv3d,
    SparseResBlock3d,
    SubMConv3d,
    build_stride2_octant_table,
    build_subm3x3_table,
)
from rail_lidar.sparse.conv import _OctantDownConv3dFn, _OctantUpConv3dFn, _SubMConv3dFn


class SparseOpsTests(unittest.TestCase):
    def test_subm_conv3d_matches_dense_conv3d_with_negative_coords(self) -> None:
        """SubMConv3d output on occupied sites must match masked dense F.conv3d bit-for-bit."""
        torch.manual_seed(42)
        in_ch, out_ch = 4, 5
        grid_shape = (2, 6, 7, 5)  # (B, X, Y, Z)

        # Occupy ~35% of sites randomly and shift spatial coords by (-2, -3, -1) to test negative coords
        occ_mask = torch.rand(grid_shape) < 0.35
        occ_mask[0, 0, 0, 0] = True
        occ_mask[1, 5, 6, 4] = True
        raw_idx = torch.nonzero(occ_mask, as_tuple=False).to(torch.int32)  # (N, 4)

        shift = torch.tensor([0, -2, -3, -1], dtype=torch.int32)
        sparse_coords = raw_idx + shift

        n_vox = sparse_coords.shape[0]
        sparse_x = torch.randn((n_vox, in_ch), dtype=torch.float64)

        dense_x = torch.zeros(
            (grid_shape[0], in_ch, grid_shape[1], grid_shape[2], grid_shape[3]),
            dtype=torch.float64,
        )
        for k in range(n_vox):
            b, ix, iy, iz = raw_idx[k].tolist()
            dense_x[b, :, ix, iy, iz] = sparse_x[k]

        conv = SubMConv3d(in_ch, out_ch).double()
        table = build_subm3x3_table(sparse_coords)
        sparse_out = conv(sparse_x, table)

        # Map (27, in_ch, out_ch) -> (out_ch, in_ch, 3, 3, 3) for F.conv3d
        dense_w = conv.weight.permute(2, 1, 0).contiguous().view(out_ch, in_ch, 3, 3, 3)
        dense_out = F.conv3d(dense_x, dense_w, padding=1)

        gathered_dense_out = torch.stack(
            [dense_out[b, :, ix, iy, iz] for b, ix, iy, iz in raw_idx.tolist()],
            dim=0,
        )
        torch.testing.assert_close(sparse_out, gathered_dense_out, rtol=1e-12, atol=1e-12)

    def test_batch_boundary_isolation(self) -> None:
        """Identical or adjacent spatial coordinates in different batches must never exchange features."""
        coords = torch.tensor(
            [
                [0, 10, 10, 10],
                [1, 10, 10, 10],
                [1, 11, 10, 10],
            ],
            dtype=torch.int32,
        )
        table = build_subm3x3_table(coords)
        conv = SubMConv3d(3, 4).double()

        x_a = torch.randn((3, 3), dtype=torch.float64)
        x_b = x_a.clone()
        x_b[1:] += 100.0  # Massively perturb batch 1

        out_a = conv(x_a, table)
        out_b = conv(x_b, table)
        torch.testing.assert_close(out_a[0], out_b[0], rtol=1e-12, atol=1e-12)

    def test_autograd_gradcheck_all_sparse_kernels(self) -> None:
        """Verify exact analytical backward pass of SubM, OctantDown, and OctantUp via float64 gradcheck."""
        torch.manual_seed(7)
        coords = torch.tensor(
            [
                [0, -2, 0, 1],
                [0, -1, 0, 1],
                [0, -1, 1, 1],
                [0, 0, 1, 2],
                [1, -2, 0, 1],
                [1, -2, 1, 2],
            ],
            dtype=torch.int32,
        )
        subm_table = build_subm3x3_table(coords)
        hierarchy = build_stride2_octant_table(coords)

        x_fine = torch.randn((coords.shape[0], 3), dtype=torch.float64, requires_grad=True)
        w_subm = torch.randn((27, 3, 4), dtype=torch.float64, requires_grad=True)
        self.assertTrue(
            torch.autograd.gradcheck(
                lambda x, w: _SubMConv3dFn.apply(x, w, subm_table),
                (x_fine, w_subm),
                eps=1e-6,
                atol=1e-5,
            )
        )

        w_down = torch.randn((8, 3, 4), dtype=torch.float64, requires_grad=True)
        self.assertTrue(
            torch.autograd.gradcheck(
                lambda x, w: _OctantDownConv3dFn.apply(x, w, hierarchy),
                (x_fine, w_down),
                eps=1e-6,
                atol=1e-5,
            )
        )

        x_coarse = torch.randn((hierarchy.num_coarse, 4), dtype=torch.float64, requires_grad=True)
        w_up = torch.randn((8, 4, 3), dtype=torch.float64, requires_grad=True)
        self.assertTrue(
            torch.autograd.gradcheck(
                lambda xc, w: _OctantUpConv3dFn.apply(xc, w, hierarchy),
                (x_coarse, w_up),
                eps=1e-6,
                atol=1e-5,
            )
        )

    def test_sparse_res_block_and_octant_roundtrip(self) -> None:
        """Verify SparseResBlock3d + Down/Up hierarchy shapes and gradient propagation."""
        torch.manual_seed(99)
        coords = torch.randint(-4, 8, (32, 3), dtype=torch.int32)
        b = torch.cat([torch.zeros(16, 1, dtype=torch.int32), torch.ones(16, 1, dtype=torch.int32)], dim=0)
        full_coords = torch.unique(torch.cat([b, coords], dim=1), dim=0)

        table_fine = build_subm3x3_table(full_coords)
        hierarchy = build_stride2_octant_table(full_coords)
        table_coarse = build_subm3x3_table(hierarchy.coarse_coords)

        block_fine = SparseResBlock3d(6, 12)
        down = OctantDownConv3d(12, 16)
        block_coarse = SparseResBlock3d(16, 16)
        up = OctantUpConv3d(16, 12)

        x = torch.randn((full_coords.shape[0], 6), requires_grad=True)
        h_fine = block_fine(x, table_fine)
        h_coarse = block_coarse(down(h_fine, hierarchy), table_coarse)
        h_up = up(h_coarse, hierarchy) + h_fine

        self.assertEqual(h_up.shape, (full_coords.shape[0], 12))
        loss = h_up.pow(2).mean()
        loss.backward()
        self.assertIsNotNone(x.grad)
        assert x.grad is not None
        self.assertTrue(bool(torch.isfinite(x.grad).all()))


if __name__ == "__main__":
    unittest.main()
