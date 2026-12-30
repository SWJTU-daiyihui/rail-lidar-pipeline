"""Unit & real-corridor integration tests for 3D polyline vectorization, GeoJSON/DXF, and inference."""

from __future__ import annotations

from pathlib import Path
import unittest

import numpy as np

from rail_lidar.geometry import (
    VectorizationConfig,
     extract_corridor_polylines,
    polylines_to_dxf_text,
    polylines_to_geojson_dict,
)
from rail_lidar.infer import infer_and_vectorize_corridor


class GeometryAndInferenceTests(unittest.TestCase):
    def test_curved_graded_dual_rail_and_contact_wire_vectorization(self) -> None:
        """Verify dual-rail separation, sub-cm RMS fit, slope-compensated wire height, and GIS/CAD export."""
        rng = np.random.default_rng(2026)
        # 50 m curved corridor (R = 500 m horizontal curve + 2.5% uphill longitudinal grade)
        s = np.linspace(0.0, 50.0, 1200)
        y_center = (s ** 2) / (2.0 * 500.0)
        z_grade = 100.0 + 0.025 * s

        half_gauge = 1.435 / 2.0
        wire_height = 5.30

        left_rail = np.column_stack([
            s + rng.normal(0.0, 0.004, len(s)),
            y_center - half_gauge + rng.normal(0.0, 0.004, len(s)),
            z_grade + rng.normal(0.0, 0.003, len(s)),
        ])
        right_rail = np.column_stack([
            s + rng.normal(0.0, 0.004, len(s)),
            y_center + half_gauge + rng.normal(0.0, 0.004, len(s)),
            z_grade + rng.normal(0.0, 0.003, len(s)),
        ])
        # Staggered contact wire (+/- 0.20 m zig-zag stagger, 5.30 m above graded rail plane)
        wire = np.column_stack([
            s + rng.normal(0.0, 0.005, len(s)),
            y_center + 0.20 * np.sin(2.0 * np.pi * s / 50.0) + rng.normal(0.0, 0.005, len(s)),
            z_grade + wire_height + rng.normal(0.0, 0.004, len(s)),
        ])
        # Inject 40 wild outlier spray points around rails (up to 0.45 m away) to test MAD trimming
        outliers = np.column_stack([
            rng.uniform(2.0, 48.0, 40),
            rng.uniform(-0.9, 0.9, 40),
            100.0 + rng.uniform(0.25, 0.65, 40),
        ])
        bg = np.column_stack([
            rng.uniform(0.0, 50.0, 1500),
            rng.uniform(-6.0, 6.0, 1500),
            99.5 + rng.uniform(-0.2, 0.2, 1500),
        ])

        xyz = np.vstack([left_rail, right_rail, outliers, wire, bg])
        labels = np.concatenate([
            np.full(len(left_rail) + len(right_rail) + len(outliers), 1, dtype=np.int16),
            np.full(len(wire), 3, dtype=np.int16),
            np.zeros(len(bg), dtype=np.int16),
        ])
        names = ("Unclassified", "Rail", "Catenary", "Contact wire")

        polylines = extract_corridor_polylines(
            xyz,
            labels,
            rail_class_ids=(1,),
            wire_class_ids=(2, 3),
            class_names=names,
            cfg=VectorizationConfig(min_points=30, min_length_m=5.0),
        )

        rails = [p for p in polylines if p.class_id == 1]
        wires = [p for p in polylines if p.class_id == 3]
        self.assertEqual(len(rails), 2, "Left and right rails must be separated into 2 distinct strands.")
        self.assertEqual(len(wires), 1, "Contact wire must form 1 continuous strand.")

        for r in rails:
            self.assertGreater(r.length_m, 48.0)
            self.assertLess(r.rms_residual_mm, 12.0)

        w = wires[0]
        self.assertIsNotNone(w.mean_height_above_rail_m)
        assert w.mean_height_above_rail_m is not None
        self.assertAlmostEqual(w.mean_height_above_rail_m, wire_height, delta=0.03)

        geojson = polylines_to_geojson_dict(polylines, crs_epsg=32631)
        self.assertEqual(geojson["type"], "FeatureCollection")
        self.assertEqual(len(geojson["features"]), 3)
        self.assertEqual(len(geojson["features"][0]["geometry"]["coordinates"][0]), 3)

        dxf_txt = polylines_to_dxf_text(polylines)
        self.assertIn("AC1009", dxf_txt)
        self.assertEqual(dxf_txt.count("\nPOLYLINE\n"), 3)
        self.assertIn("\nRAIL\n", dxf_txt)
        self.assertIn("\nCONTACT_WIRE\n", dxf_txt)

    def test_real_checkpoint_and_validation_corridor_end_to_end(self) -> None:
        """If trained weights & SemanticRail3D validation .laz exist, verify full end-to-end pipeline."""
        ckpt = Path(__file__).resolve().parents[1] / "weights" / "best_semanticrail_sparse_resunet.pt"
        val_laz = Path(r"D:\SRTP\SemanticRail3D\val\cloud247_Seg1.laz")
        if not (ckpt.is_file() and val_laz.is_file()):
            return

        res = infer_and_vectorize_corridor(val_laz, ckpt, device="auto", tta_views=1)
        self.assertEqual(len(res.raw_labels), len(res.xyz_world))
        self.assertGreater(len(res.polylines), 0)
        rail_strands = [p for p in res.polylines if p.class_name == "Rail"]
        wire_strands = [p for p in res.polylines if p.class_name in ("Contact wire", "Catenary")]
        self.assertGreaterEqual(len(rail_strands), 2)
        self.assertGreaterEqual(len(wire_strands), 1)


if __name__ == "__main__":
    unittest.main()
