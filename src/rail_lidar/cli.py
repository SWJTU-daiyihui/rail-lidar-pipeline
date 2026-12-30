"""Command-line interface for `rail-lidar` corridor segmentation and 3D GeoJSON/DXF vectorization."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rail_lidar.geometry import export_dxf, export_geojson
from rail_lidar.infer import infer_and_vectorize_corridor


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rail-lidar",
        description="Sparse 3D railway LiDAR semantic segmentation and GeoJSON/DXF vectorization CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    inf = sub.add_parser("infer", help="Segment raw .las/.laz/.ply cloud and export 3D vectors.")
    inf.add_argument("--input", "-i", type=Path, required=True, help="Input .las, .laz, or .ply file.")
    inf.add_argument("--checkpoint", "-c", type=Path, required=True, help="Trained .pt checkpoint.")
    inf.add_argument("--out-geojson", type=Path, default=None, help="Output 3D LineString GeoJSON path.")
    inf.add_argument("--out-dxf", type=Path, default=None, help="Output AutoCAD 3D Polyline DXF path.")
    inf.add_argument("--out-summary", type=Path, default=None, help="Output JSON metrics & timing report.")
    inf.add_argument("--tta-views", type=int, default=1, choices=(1, 2, 4))
    inf.add_argument("--device", type=str, default="auto", help="'auto', 'cuda', or 'cpu'.")
    inf.add_argument("--epsg", type=int, default=None, help="Optional EPSG CRS code for GeoJSON.")
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "infer":
        res = infer_and_vectorize_corridor(
            args.input,
            args.checkpoint,
            device=args.device,
            tta_views=args.tta_views,
        )
        print(json.dumps(res.summary, indent=2, ensure_ascii=False))
        if args.out_geojson is not None:
            export_geojson(args.out_geojson, res.polylines, crs_epsg=args.epsg)
            print(f"[Saved GeoJSON] {args.out_geojson}")
        if args.out_dxf is not None:
            export_dxf(args.out_dxf, res.polylines)
            print(f"[Saved DXF]     {args.out_dxf}")
        if args.out_summary is not None:
            args.out_summary.parent.mkdir(parents=True, exist_ok=True)
            args.out_summary.write_text(
                json.dumps(res.summary, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            print(f"[Saved Summary] {args.out_summary}")


if __name__ == "__main__":
    main()
