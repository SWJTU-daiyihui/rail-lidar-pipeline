"""Render 300 DPI 3-panel showcase figure and GeoJSON/DXF vectors on real SemanticRail3D validation data."""

from __future__ import annotations

import argparse
import base64
import io
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rail_lidar.geometry import (  # noqa: E402
    export_dxf,
    export_geojson,
    polylines_to_dxf_text,
    polylines_to_geojson_dict,
)
from rail_lidar.infer import infer_and_vectorize_corridor  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stdout-bundle", action="store_true", help="Emit base64 PNG + GeoJSON/DXF JSON to stdout.")
    args = ap.parse_args()

    ckpt = ROOT / "weights" / "best_semanticrail_sparse_resunet.pt"
    val_laz = Path(r"D:\SRTP\SemanticRail3D\val\cloud247_Seg1.laz")
    assert ckpt.is_file(), f"Missing checkpoint: {ckpt}"
    assert val_laz.is_file(), f"Missing validation cloud: {val_laz}"

    res = infer_and_vectorize_corridor(val_laz, ckpt, device="auto", tta_views=1)

    if not args.stdout_bundle:
        export_geojson(ROOT / "benchmarks" / "cloud247_Seg1_vectors.geojson", res.polylines)
        export_dxf(ROOT / "benchmarks" / "cloud247_Seg1_vectors.dxf", res.polylines)

    # Center coordinates for clean local metric axis display
    xyz0 = res.xyz_world.mean(axis=0)
    xyz = res.xyz_world - xyz0
    lbl = res.raw_labels

    # Rotate XY onto principal corridor track axis for crisp plan & elevation views
    rail_pts = xyz[lbl == 1]
    cov = (rail_pts[:, :2].T @ rail_pts[:, :2]) / max(len(rail_pts), 1)
    evals, evecs = np.linalg.eigh(cov)
    u_long = evecs[:, int(np.argmax(evals))]
    if u_long[0] < 0:
        u_long = -u_long
    u_lat = np.array([-u_long[1], u_long[0]])

    s_pts = xyz[:, :2] @ u_long
    y_pts = xyz[:, :2] @ u_lat
    z_pts = xyz[:, 2]

    rng = np.random.default_rng(42)
    bg_idx = np.flatnonzero(lbl == 0)
    fg_idx = np.flatnonzero(lbl != 0)
    bg_sub = rng.choice(bg_idx, size=min(45_000, len(bg_idx)), replace=False)
    fg_sub = rng.choice(fg_idx, size=min(40_000, len(fg_idx)), replace=False)

    palette = {
        0: ("#CBD5E1", "Background / Trackbed", 0.35, 0.4),
        1: ("#DC2626", "Rail (IoU 90.5%)", 0.95, 1.4),
        2: ("#2563EB", "Catenary (IoU 77.4%)", 0.95, 1.4),
        3: ("#16A34A", "Contact wire (IoU 86.4%)", 0.95, 1.5),
        4: ("#D97706", "Droppers (IoU 78.3%)", 0.95, 2.2),
        5: ("#9333EA", "Other wires", 0.85, 1.1),
        6: ("#0891B2", "Masts (IoU 82.0%)", 0.95, 1.4),
        8: ("#E11D48", "Signals / Marks", 0.90, 1.6),
        9: ("#E11D48", "Signals / Marks", 0.90, 1.6),
    }

    plt.rcParams.update({
        "font.sans-serif": ["DejaVu Sans", "Arial"],
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.8,
    })
    fig, axes = plt.subplots(3, 1, figsize=(13.5, 9.2), dpi=300, facecolor="white")

    # Panel (a): Side Elevation Semantic Segmentation (s vs Z)
    ax0 = axes[0]
    ax0.scatter(s_pts[bg_sub], z_pts[bg_sub], s=0.35, c="#CBD5E1", alpha=0.35, rasterized=True)
    seen_labels: set[str] = set()
    for cid, (col, cname, alpha, sz) in palette.items():
        if cid == 0:
            continue
        m = fg_sub[lbl[fg_sub] == cid]
        if len(m) == 0:
            continue
        lbl_tag = cname if cname not in seen_labels else None
        if lbl_tag:
            seen_labels.add(cname)
        ax0.scatter(s_pts[m], z_pts[m], s=sz, c=col, alpha=alpha, label=lbl_tag, rasterized=True)
    ax0.set_title(
        "(a) Side Elevation — 5 cm SparseResUNet3D Full-Point Semantic Back-Projection (cloud247_Seg1, 974,953 pts)",
        fontsize=10.5, fontweight="bold", loc="left", color="#0F172A",
    )
    ax0.set_ylabel("Rel. Z (m)", fontsize=9.5)
    ax0.set_ylim(-2.8, 7.2)
    ax0.grid(True, linestyle="--", linewidth=0.4, alpha=0.5)
    ax0.legend(loc="upper right", ncol=3, fontsize=8, markerscale=3.5, framealpha=0.92)

    # Panel (b): Top-Down Plan View — Raw Predictions + Extracted 3D Vector Polylines (s vs Y)
    ax1 = axes[1]
    ax1.scatter(s_pts[bg_sub], y_pts[bg_sub], s=0.3, c="#E2E8F0", alpha=0.35, rasterized=True)
    for poly in res.polylines:
        if poly.length_m < 15.0:
            continue
        v_rel = poly.vertices_xyz - xyz0
        ps = v_rel[:, :2] @ u_long
        py = v_rel[:, :2] @ u_lat
        if poly.class_name == "Rail":
            ax1.plot(ps, py, color="#DC2626", linewidth=1.8, label="3D Rail Vector" if "r" not in seen_labels else None)
            seen_labels.add("r")
        elif poly.class_name == "Contact wire":
            ax1.plot(ps, py, color="#16A34A", linewidth=1.5, linestyle="--", label="3D Contact Wire Vector" if "cw" not in seen_labels else None)
            seen_labels.add("cw")
    ax1.set_title(
        "(b) Plan View (XY) — Dual-Track 4-Rail Separation & Staggered Contact-Wire 3D Polylines (GeoJSON / AutoCAD DXF)",
        fontsize=10.5, fontweight="bold", loc="left", color="#0F172A",
    )
    ax1.set_ylabel("Cross-Track Y (m)", fontsize=9.5)
    ax1.set_ylim(-6.5, 6.5)
    ax1.grid(True, linestyle="--", linewidth=0.4, alpha=0.5)
    ax1.legend(loc="upper right", ncol=2, fontsize=8.5, framealpha=0.92)

    # Panel (c): Side Elevation Vectorized 3D Polylines & Clearance Profile (s vs Z)
    ax2 = axes[2]
    ax2.scatter(s_pts[fg_sub], z_pts[fg_sub], s=0.4, c="#94A3B8", alpha=0.25, rasterized=True)
    for poly in res.polylines:
        if poly.length_m < 15.0:
            continue
        v_rel = poly.vertices_xyz - xyz0
        ps = v_rel[:, :2] @ u_long
        pz = v_rel[:, 2]
        if poly.class_name == "Rail":
            ax2.plot(ps, pz, color="#DC2626", linewidth=2.0)
        elif poly.class_name == "Contact wire":
            h_txt = f"Contact Wire (H = {poly.mean_height_above_rail_m:.2f} m)" if poly.mean_height_above_rail_m else "Contact Wire"
            tag = h_txt if "cwh" not in seen_labels else None
            seen_labels.add("cwh")
            ax2.plot(ps, pz, color="#16A34A", linewidth=1.9, label=tag)
        elif poly.class_name == "Catenary":
            h_txt = f"Catenary Wire (H = {poly.mean_height_above_rail_m:.2f} m)" if poly.mean_height_above_rail_m else "Catenary"
            tag = h_txt if "cath" not in seen_labels else None
            seen_labels.add("cath")
            ax2.plot(ps, pz, color="#2563EB", linewidth=1.8, linestyle="-.", label=tag)
    ax2.set_title(
        "(c) Side Elevation — Vectorized 3D Spline Profiles & Slope-Compensated Wire Height Above Rail Plane",
        fontsize=10.5, fontweight="bold", loc="left", color="#0F172A",
    )
    ax2.set_xlabel("Corridor Longitudinal Station s (m)", fontsize=9.5)
    ax2.set_ylabel("Rel. Z (m)", fontsize=9.5)
    ax2.set_ylim(-2.8, 7.2)
    ax2.grid(True, linestyle="--", linewidth=0.4, alpha=0.5)
    ax2.legend(loc="upper right", ncol=2, fontsize=8.5, framealpha=0.92)

    plt.tight_layout()
    if args.stdout_bundle:
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=300, bbox_inches="tight")
        plt.close(fig)
        bundle = {
            "png_b64": base64.b64encode(buf.getvalue()).decode("ascii"),
            "geojson": json.dumps(polylines_to_geojson_dict(res.polylines), indent=2, ensure_ascii=False),
            "dxf": polylines_to_dxf_text(res.polylines),
        }
        sys.stdout.write(json.dumps(bundle))
    else:
        out_fig = ROOT / "assets" / "corridor_segmentation_and_3d_vectors.png"
        fig.savefig(out_fig, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"[Rendered] {out_fig} ({out_fig.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
