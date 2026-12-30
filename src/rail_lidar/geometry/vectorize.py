"""Anisotropic 3D strand clustering and robust cubic-spline centerline vectorization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class VectorizationConfig:
    """Parameters for corridor linear-element strand clustering and 3D polyline fitting."""

    scale_long_m: float = 1.35      # Along-track connectivity radius (bridges minor scan gaps)
    scale_lat_m: float = 0.28       # Cross-track radius (< 0.5 * 1.435 m gauge to keep dual rails separate)
    scale_vert_m: float = 0.32      # Vertical radius (separates contact wire from upper catenary wire)
    bin_size_m: float = 1.00        # Longitudinal node bin width (m)
    sample_step_m: float = 0.50     # Output 3D polyline vertex spacing along track (m)
    inlier_thresh_m: float = 0.08   # Robust MAD/RANSAC lateral/vertical outlier cutoff (m)
    min_points: int = 35            # Minimum classified points to form a valid strand
    min_length_m: float = 3.00      # Minimum longitudinal span (m)


@dataclass(frozen=True)
class Polyline3D:
    """A vectorized 3D infrastructure polyline in world coordinates."""

    strand_id: str
    class_id: int
    class_name: str
    vertices_xyz: np.ndarray                 # (K, 3) float64 world [X, Y, Z]
    stations_s: np.ndarray                   # (K,) float64 longitudinal corridor station (m)
    length_m: float
    point_support: int
    rms_residual_mm: float
    mean_height_above_rail_m: float | None = None


def _compute_corridor_xy_axes(xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Estimate unit longitudinal and lateral XY axes via 2D PCA."""
    xy = np.asarray(xyz[:, :2], dtype=np.float64)
    mu_xy = xy.mean(axis=0)
    centered = xy - mu_xy
    cov = (centered.T @ centered) / max(len(centered), 1)
    eigvals, eigvecs = np.linalg.eigh(cov)
    u_long = eigvecs[:, int(np.argmax(eigvals))]
    if u_long[0] < 0 or (abs(u_long[0]) < 1e-6 and u_long[1] < 0):
        u_long = -u_long
    u_lat = np.array([-u_long[1], u_long[0]], dtype=np.float64)
    return mu_xy, u_long, u_lat


def _cluster_anisotropic_strands(
    s: np.ndarray,
    y_lat: np.ndarray,
    z: np.ndarray,
    cfg: VectorizationConfig,
) -> list[np.ndarray]:
    """Separate parallel rails/wires via anisotropic KD-Tree radius graph connected components."""
    n = len(s)
    if n < cfg.min_points:
        return []

    scaled = np.column_stack([
        s / float(cfg.scale_long_m),
        y_lat / float(cfg.scale_lat_m),
        z / float(cfg.scale_vert_m),
    ])
    tree = cKDTree(scaled)
    pairs = tree.query_pairs(r=1.0, output_type="ndarray")
    if len(pairs) == 0:
        return []

    rows = np.concatenate([pairs[:, 0], pairs[:, 1]])
    cols = np.concatenate([pairs[:, 1], pairs[:, 0]])
    data = np.ones(len(rows), dtype=np.uint8)
    graph = coo_matrix((data, (rows, cols)), shape=(n, n))
    n_comp, comp_ids = connected_components(graph, directed=False)

    order = np.argsort(comp_ids, kind="mergesort")
    sorted_c = comp_ids[order]
    starts = np.flatnonzero(np.concatenate([[True], sorted_c[1:] != sorted_c[:-1]]))
    ends = np.append(starts[1:], len(sorted_c))

    clusters: list[np.ndarray] = []
    for st, en in zip(starts, ends):
        if (en - st) < cfg.min_points:
            continue
        member_idx = order[st:en]
        span = float(s[member_idx].max() - s[member_idx].min())
        if span >= cfg.min_length_m:
            clusters.append(member_idx)

    # Sort strands deterministically by mean lateral offset (left-to-right across corridor)
    clusters.sort(key=lambda idx: float(np.median(y_lat[idx])))
    return clusters


def _robust_trimmed_nodes(
    s: np.ndarray,
    y_lat: np.ndarray,
    z: np.ndarray,
    cfg: VectorizationConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract outlier-rejected longitudinal nodes `(node_s, node_y, node_z)` and inlier mask."""
    s_min, s_max = float(s.min()), float(s.max())
    n_bins = max(int(np.ceil((s_max - s_min) / float(cfg.bin_size_m))), 2)
    edges = np.linspace(s_min, s_max + 1e-6, n_bins + 1)
    bin_idx = np.clip(np.digitize(s, edges) - 1, 0, n_bins - 1)

    node_s: list[float] = []
    node_y: list[float] = []
    node_z: list[float] = []
    inlier_mask = np.zeros(len(s), dtype=bool)

    for b in range(n_bins):
        members = np.flatnonzero(bin_idx == b)
        if len(members) < 2:
            continue
        yb = y_lat[members]
        zb = z[members]
        med_y = float(np.median(yb))
        med_z = float(np.median(zb))
        mad_y = float(np.median(np.abs(yb - med_y))) * 1.4826
        mad_z = float(np.median(np.abs(zb - med_z))) * 1.4826
        tol_y = max(3.0 * mad_y, float(cfg.inlier_thresh_m))
        tol_z = max(3.0 * mad_z, float(cfg.inlier_thresh_m))

        keep = (np.abs(yb - med_y) <= tol_y) & (np.abs(zb - med_z) <= tol_z)
        if not keep.any():
            keep = np.ones(len(members), dtype=bool)

        inliers = members[keep]
        inlier_mask[inliers] = True
        node_s.append(float(np.mean(s[inliers])))
        node_y.append(float(np.mean(y_lat[inliers])))
        node_z.append(float(np.mean(z[inliers])))

    s_arr = np.asarray(node_s, dtype=np.float64)
    y_arr = np.asarray(node_y, dtype=np.float64)
    z_arr = np.asarray(node_z, dtype=np.float64)

    # Ensure strictly increasing `s` for spline interpolation
    if len(s_arr) > 1:
        uniq_mask = np.concatenate([[True], np.diff(s_arr) > 1e-4])
        s_arr, y_arr, z_arr = s_arr[uniq_mask], y_arr[uniq_mask], z_arr[uniq_mask]
    return s_arr, y_arr, z_arr, inlier_mask


def _evaluate_polyline_arc_length(vertices_xyz: np.ndarray) -> float:
    if len(vertices_xyz) < 2:
        return 0.0
    diffs = np.diff(vertices_xyz, axis=0)
    return float(np.linalg.norm(diffs, axis=1).sum())


def extract_corridor_polylines(
    xyz_world: np.ndarray,
    labels: np.ndarray,
    *,
    rail_class_ids: Sequence[int] = (1,),
    wire_class_ids: Sequence[int] = (2, 3),
    class_names: Sequence[str] | None = None,
    cfg: VectorizationConfig | None = None,
) -> list[Polyline3D]:
    """Extract smooth 3D polylines for rails and overhead wires from semantic point cloud predictions.

    Default class IDs match `SemanticRail3D-V2` (`1=Rail`, `2=Catenary`, `3=Contact wire`).
    For `WHU-Railway3D`, pass `rail_class_ids=(0,)`, `wire_class_ids=(4,)`.
    """
    if len(xyz_world) == 0:
        return []
    vcfg = cfg or VectorizationConfig()
    xyz = np.asarray(xyz_world, dtype=np.float64)
    lbl = np.asarray(labels, dtype=np.int64)

    target_ids = list(dict.fromkeys([*rail_class_ids, *wire_class_ids]))
    anchor_mask = np.isin(lbl, rail_class_ids)
    if int(anchor_mask.sum()) < vcfg.min_points:
        anchor_mask = np.isin(lbl, target_ids)
    if int(anchor_mask.sum()) < vcfg.min_points:
        return []

    mu_xy, u_long, u_lat = _compute_corridor_xy_axes(xyz[anchor_mask])
    rel_xy = xyz[:, :2] - mu_xy
    s_all = rel_xy @ u_long
    y_all = rel_xy @ u_lat
    z_all = xyz[:, 2]

    rail_z_evaluators: list[tuple[float, float, CubicSpline]] = []
    prelim_results: list[tuple[int, str, np.ndarray, np.ndarray, np.ndarray, float, int, float]] = []

    for cid in target_ids:
        cls_idx = np.flatnonzero(lbl == cid)
        if len(cls_idx) < vcfg.min_points:
            continue
        cls_name = (
            str(class_names[cid])
            if (class_names is not None and 0 <= cid < len(class_names))
            else f"class_{cid}"
        )

        s_c = s_all[cls_idx]
        y_c = y_all[cls_idx]
        z_c = z_all[cls_idx]
        clusters = _cluster_anisotropic_strands(s_c, y_c, z_c, vcfg)

        for k_idx, local_members in enumerate(clusters):
            sm = s_c[local_members]
            ym = y_c[local_members]
            zm = z_c[local_members]
            ns, ny, nz, inliers = _robust_trimmed_nodes(sm, ym, zm, vcfg)
            if len(ns) < 2:
                continue

            s_start, s_end = float(ns[0]), float(ns[-1])
            n_samples = max(int(np.ceil((s_end - s_start) / float(vcfg.sample_step_m))) + 1, 2)
            s_grid = np.linspace(s_start, s_end, n_samples)

            if len(ns) >= 4:
                sp_y = CubicSpline(ns, ny, bc_type="natural")
                sp_z = CubicSpline(ns, nz, bc_type="natural")
                y_grid = sp_y(s_grid)
                z_grid = sp_z(s_grid)
                y_fit_pts = sp_y(sm[inliers])
                z_fit_pts = sp_z(sm[inliers])
            else:
                y_grid = np.interp(s_grid, ns, ny)
                z_grid = np.interp(s_grid, ns, nz)
                y_fit_pts = np.interp(sm[inliers], ns, ny)
                z_fit_pts = np.interp(sm[inliers], ns, nz)
                sp_z = None

            residuals_sq = (ym[inliers] - y_fit_pts) ** 2 + (zm[inliers] - z_fit_pts) ** 2
            rms_mm = float(np.sqrt(np.mean(residuals_sq)) * 1000.0) if len(residuals_sq) > 0 else 0.0

            xy_world = mu_xy + np.outer(s_grid, u_long) + np.outer(y_grid, u_lat)
            verts = np.column_stack([xy_world, z_grid])
            arc_len = _evaluate_polyline_arc_length(verts)
            if arc_len < vcfg.min_length_m:
                continue

            if cid in rail_class_ids and sp_z is not None:
                rail_z_evaluators.append((s_start, s_end, sp_z))

            strand_id = f"{cls_name.lower().replace(' ', '_')}_{k_idx:02d}"
            prelim_results.append((
                int(cid),
                cls_name,
                verts,
                s_grid,
                z_grid,
                arc_len,
                int(len(local_members)),
                rms_mm,
            ))

    # Attach slope-compensated height above local rail plane for overhead wire strands
    polylines: list[Polyline3D] = []
    cls_counters: dict[int, int] = {}
    for cid, cls_name, verts, s_grid, z_grid, arc_len, support, rms_mm in prelim_results:
        idx_num = cls_counters.get(cid, 0)
        cls_counters[cid] = idx_num + 1
        strand_id = f"{cls_name.lower().replace(' ', '_')}_{idx_num:02d}"

        height_above_rail: float | None = None
        if cid in wire_class_ids and rail_z_evaluators:
            rail_zs = []
            for r_s0, r_s1, r_spz in rail_z_evaluators:
                s_clipped = np.clip(s_grid, r_s0, r_s1)
                rail_zs.append(r_spz(s_clipped))
            mean_rail_profile = np.mean(np.vstack(rail_zs), axis=0)
            height_above_rail = round(float(np.mean(z_grid - mean_rail_profile)), 4)

        polylines.append(
            Polyline3D(
                strand_id=strand_id,
                class_id=cid,
                class_name=cls_name,
                vertices_xyz=verts,
                stations_s=s_grid,
                length_m=round(arc_len, 3),
                point_support=support,
                rms_residual_mm=round(rms_mm, 2),
                mean_height_above_rail_m=height_above_rail,
            )
        )

    return polylines
