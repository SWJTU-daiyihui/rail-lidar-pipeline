"""Unit tests verifying zero-atomic lowered graph parity, dynamic TorchScript, and ONNX export."""

from __future__ import annotations

import io
import unittest

import torch

from rail_lidar.deploy import (
    TraceableSparseResUNet3D,
    export_sparse_resunet_onnx,
    export_sparse_resunet_torchscript,
    precompute_onnx_topology,
)
from rail_lidar.models import SparseResUNet3D


class DeployExportTests(unittest.TestCase):
    def test_zero_atomic_lowered_graph_matches_eager_and_dynamic_torchscript(self) -> None:
        """Lowered Gather+MatMul graph & traced TorchScript must match eager SparseResUNet3D (<1e-5) across dynamic voxel counts."""
        torch.manual_seed(2026)
        model = SparseResUNet3D(in_channels=6, num_classes=12, base_channels=16).eval()
        traceable = TraceableSparseResUNet3D(model).eval()
        scripted = export_sparse_resunet_torchscript(model, ts_path=None)

        # Test on two completely different point cloud topologies & voxel counts (N ~ 380 and N ~ 1150)
        for n_raw, span in ((450, 24), (1400, 40)):
            xyz = torch.unique(torch.randint(-6, span, (n_raw, 3), dtype=torch.int32), dim=0)
            coords = torch.cat([torch.zeros((len(xyz), 1), dtype=torch.int32), xyz], dim=1)
            feats = torch.randn((len(coords), 6), dtype=torch.float32)

            with torch.no_grad():
                eager_out = model(feats, coords)
                topo = precompute_onnx_topology(coords)
                lowered_out = traceable(feats, *topo.as_tuple())
                jit_out = scripted(feats, *topo.as_tuple())

            torch.testing.assert_close(lowered_out, eager_out, rtol=1e-5, atol=1e-5)
            torch.testing.assert_close(jit_out, eager_out, rtol=1e-5, atol=1e-5)

    def test_onnx_export_if_onnx_installed(self) -> None:
        """If `onnx` and `onnxruntime` are installed, verify end-to-end ONNX Runtime numerical parity."""
        try:
            import onnx  # noqa: F401
            import onnxruntime as ort
        except ImportError:
            return

        torch.manual_seed(11)
        model = SparseResUNet3D(in_channels=6, num_classes=11, base_channels=8).eval()
        buf = io.BytesIO()
        traceable = TraceableSparseResUNet3D(model).eval()

        xyz = torch.unique(torch.randint(0, 20, (500, 3), dtype=torch.int32), dim=0)
        coords = torch.cat([torch.zeros((len(xyz), 1), dtype=torch.int32), xyz], dim=1)
        feats = torch.randn((len(coords), 6), dtype=torch.float32)
        topo = precompute_onnx_topology(coords)

        torch.onnx.export(
            traceable,
            (feats, *topo.as_tuple()),
            buf,
            input_names=[
                "features",
                "nbr_0", "nbr_1", "nbr_2", "nbr_3", "nbr_4",
                "oct_down_0", "oct_down_1", "oct_down_2", "oct_down_3",
                "oct_up_0", "oct_up_1", "oct_up_2", "oct_up_3",
            ],
            output_names=["logits"],
            opset_version=17,
            dynamo=False,
        )
        sess = ort.InferenceSession(buf.getvalue(), providers=["CPUExecutionProvider"])
        (ort_out,) = sess.run(["logits"], topo.as_ort_feed(feats.numpy()))
        with torch.no_grad():
            eager_out = model(feats, coords).numpy()
        self.assertLess(float(abs(ort_out - eager_out).max()), 1e-4)


if __name__ == "__main__":
    unittest.main()
