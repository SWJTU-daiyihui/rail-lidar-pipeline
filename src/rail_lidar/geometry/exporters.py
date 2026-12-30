"""Zero-dependency GIS (`GeoJSON` LineStringZ) and CAD (`AutoCAD R12 DXF` 3DPOLYLINE) exporters."""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any, Sequence

from .vectorize import Polyline3D

_CLASS_TO_ACI_COLOR: dict[str, int] = {
    "rail": 1,            # Red
    "rails": 1,           # Red
    "contact_wire": 3,    # Green
    "catenary": 5,        # Blue
    "overhead_lines": 3,  # Green
    "other_wires": 2,     # Yellow
}


def _sanitize_layer_name(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]+", "_", name.strip()).strip("_").upper()
    return cleaned or "DEFAULT"


def polylines_to_geojson_dict(
    polylines: Sequence[Polyline3D],
    *,
    crs_epsg: int | None = None,
) -> dict[str, Any]:
    """Serialize `Polyline3D` strands into a 3D `GeoJSON` FeatureCollection."""
    features: list[dict[str, Any]] = []
    for poly in polylines:
        coords = [
            [round(float(x), 4), round(float(y), 4), round(float(z), 4)]
            for x, y, z in poly.vertices_xyz
        ]
        props: dict[str, Any] = {
            "strand_id": poly.strand_id,
            "class_id": poly.class_id,
            "class_name": poly.class_name,
            "length_m": poly.length_m,
            "point_support": poly.point_support,
            "rms_residual_mm": poly.rms_residual_mm,
            "mean_height_above_rail_m": poly.mean_height_above_rail_m,
        }
        features.append({
            "type": "Feature",
            "properties": props,
            "geometry": {
                "type": "LineString",
                "coordinates": coords,
            },
        })

    fc: dict[str, Any] = {
        "type": "FeatureCollection",
        "features": features,
    }
    if crs_epsg is not None:
        fc["crs"] = {
            "type": "name",
            "properties": {"name": f"urn:ogc:def:crs:EPSG::{int(crs_epsg)}"},
        }
    return fc


def export_geojson(
    path: str | Path,
    polylines: Sequence[Polyline3D],
    *,
    crs_epsg: int | None = None,
) -> Path:
    """Write 3D `GeoJSON` FeatureCollection to `path`."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = polylines_to_geojson_dict(polylines, crs_epsg=crs_epsg)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def polylines_to_dxf_text(polylines: Sequence[Polyline3D]) -> str:
    """Serialize `Polyline3D` strands to universally compatible AutoCAD R12 (`AC1009`) 3D DXF."""
    lines: list[str] = [
        "0", "SECTION",
        "2", "HEADER",
        "9", "$ACADVER",
        "1", "AC1009",
        "0", "ENDSEC",
        "0", "SECTION",
        "2", "TABLES",
        "0", "TABLE",
        "2", "LAYER",
        "70", str(max(len(polylines), 1)),
    ]

    seen_layers: dict[str, int] = {}
    for poly in polylines:
        layer = _sanitize_layer_name(poly.class_name)
        key = poly.class_name.lower().replace(" ", "_")
        aci = _CLASS_TO_ACI_COLOR.get(key, 7)
        if layer not in seen_layers:
            seen_layers[layer] = aci
            lines.extend([
                "0", "LAYER",
                "2", layer,
                "70", "0",
                "62", str(aci),
                "6", "CONTINUOUS",
            ])

    lines.extend([
        "0", "ENDTAB",
        "0", "ENDSEC",
        "0", "SECTION",
        "2", "ENTITIES",
    ])

    for poly in polylines:
        layer = _sanitize_layer_name(poly.class_name)
        aci = seen_layers.get(layer, 7)
        lines.extend([
            "0", "POLYLINE",
            "8", layer,
            "62", str(aci),
            "66", "1",
            "10", "0.0",
            "20", "0.0",
            "30", "0.0",
            "70", "8",
        ])
        for x, y, z in poly.vertices_xyz:
            lines.extend([
                "0", "VERTEX",
                "8", layer,
                "10", f"{float(x):.4f}",
                "20", f"{float(y):.4f}",
                "30", f"{float(z):.4f}",
                "70", "32",
            ])
        lines.extend([
            "0", "SEQEND",
            "8", layer,
        ])

    lines.extend([
        "0", "ENDSEC",
        "0", "EOF",
    ])
    return "\n".join(lines) + "\n"


def export_dxf(path: str | Path, polylines: Sequence[Polyline3D]) -> Path:
    """Write AutoCAD R12 3D Polyline `.dxf` file to `path`."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(polylines_to_dxf_text(polylines), encoding="utf-8")
    return out
