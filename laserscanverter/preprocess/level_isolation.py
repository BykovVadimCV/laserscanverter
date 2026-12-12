from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from scipy.spatial import Delaunay, QhullError

from laserscanverter.contracts import (
    IngestManifest,
    LevelEnvelope,
    PreprocessWarning,
    ScanTopology,
    VoxelField,
    VoxelFlags,
)


@dataclass(frozen=True)
class LevelIsolationConfig:
    """Configuration for per-column local ceiling detection and per-story height-field isolation."""

    hf_cell_m: float = 0.50
    hull_cell_m: float = 0.20
    horiz_nz_min: float = 0.92
    horiz_nz_tilted_min: float = 0.86
    world_tilt_deg_max: float = 3.0
    local_ceil_min_height_m: float = 1.80
    ceil_close_radius_m: float = 0.60
    interior_buffer_m: float = 0.60
    bev_context_buffer_m: float = 1.50
    min_unseeded_component_m2: float = 4.0
    open_ceiling_ratio_min: float = 0.15
    open_ceiling_min_voxels: int = 50
    z_hist_bin_m: float = 0.05
    z_hist_sigma: float = 1.0
    slab_mode_min_area_m2: float = 3.0
    story_merge_sep_m: float = 1.80
    floor_window_below_m: float = 0.30
    floor_window_above_m: float = 0.65
    ceil_window_min_m: float = 1.80
    ceil_window_max_m: float = 7.50
    ceil_cluster_halfwidth_m: float = 0.12
    alpha_radius_m: float = 1.20
    compute_alpha_boundary: bool = True
    max_alpha_points: int = 25_000


def _collect_camera_origins(manifest: IngestManifest) -> np.ndarray:
    origins: list[np.ndarray] = []
    if manifest.scan_topology in (
        ScanTopology.STRUCTURED_MULTISTATION,
        ScanTopology.SINGLE_STRUCTURED_STATION,
    ):
        for stn in manifest.stations:
            if stn.optical_origin is not None:
                origins.append(stn.optical_origin.astype(np.float64))
    if manifest.camera_origins.size > 0:
        for center in manifest.camera_origins:
            if not any(float(np.linalg.norm(center - existing)) <= 0.05 for existing in origins):
                origins.append(center.astype(np.float64))
    if not origins:
        return np.empty((0, 3), dtype=np.float64)
    return np.vstack(origins)


def _detect_world_tilt(
    voxel_field: VoxelField,
    manifest: IngestManifest,
    config: LevelIsolationConfig,
    warnings: list[PreprocessWarning],
) -> float:
    horiz_nz = config.horiz_nz_min
    is_planar = (voxel_field.flags & int(VoxelFlags.IS_PLANAR)) != 0
    near_horiz = is_planar & (np.abs(voxel_field.normals[:, 2]) >= 0.85)
    tilt_deg = 0.0
    if int(near_horiz.sum()) >= 50:
        n_h = voxel_field.normals[near_horiz].astype(np.float64)
        signs = np.where(n_h[:, 2] >= 0.0, 1.0, -1.0)
        mean_n = np.mean(n_h * signs[:, None], axis=0)
        n_norm = float(np.linalg.norm(mean_n))
        if n_norm > 1e-6:
            cos_z = float(np.clip(mean_n[2] / n_norm, -1.0, 1.0))
            tilt_deg = float(np.degrees(np.arccos(cos_z)))

    station_tilted = any(stn.tilt_deg > 1.0 for stn in manifest.stations)
    if tilt_deg > config.world_tilt_deg_max or (station_tilted and tilt_deg > 1.5):
        horiz_nz = config.horiz_nz_tilted_min
        warnings.append(
            PreprocessWarning(
                code="WORLD_TILT_DETECTED",
                module="level_isolation",
                station_id=None,
                message=(
                    f"Dominant horizontal normal deviates {tilt_deg:.2f} deg from +Z; "
                    f"relaxing horiz_nz threshold to {horiz_nz:.2f}"
                ),
            )
        )
    return horiz_nz


def _delaunay_alpha_boundary(
    mask: np.ndarray,
    origin_xy: tuple[float, float],
    cell_m: float,
    alpha_m: float,
    max_points: int,
) -> np.ndarray | None:
    rows, cols = np.nonzero(mask)
    if len(rows) < 4:
        return None
    if len(rows) > max_points:
        stride = max(2, len(rows) // max_points + 1)
        rows = rows[::stride]
        cols = cols[::stride]
    pts = np.column_stack(
        (origin_xy[0] + (cols + 0.5) * cell_m, origin_xy[1] + (rows + 0.5) * cell_m)
    ).astype(np.float64)
    try:
        tri = Delaunay(pts)
    except QhullError:
        return None

    simplices = tri.simplices
    pa = pts[simplices[:, 0]]
    pb = pts[simplices[:, 1]]
    pc = pts[simplices[:, 2]]
    ab = np.linalg.norm(pb - pa, axis=1)
    bc = np.linalg.norm(pc - pb, axis=1)
    ca = np.linalg.norm(pa - pc, axis=1)
    twice_area = np.abs(
        (pb[:, 0] - pa[:, 0]) * (pc[:, 1] - pa[:, 1])
        - (pb[:, 1] - pa[:, 1]) * (pc[:, 0] - pa[:, 0])
    )
    valid_tri = twice_area > 1e-9
    circum_r = np.full(len(simplices), np.inf, dtype=np.float64)
    circum_r[valid_tri] = (ab[valid_tri] * bc[valid_tri] * ca[valid_tri]) / (
        2.0 * twice_area[valid_tri]
    )
    kept = simplices[circum_r <= alpha_m]
    if len(kept) == 0:
        return None

    edges = np.vstack((kept[:, [0, 1]], kept[:, [1, 2]], kept[:, [2, 0]]))
    edges.sort(axis=1)
    u_edges, edge_counts = np.unique(edges, axis=0, return_counts=True)
    boundary = u_edges[edge_counts == 1]
    if len(boundary) == 0:
        return None
    return np.stack((pts[boundary[:, 0]], pts[boundary[:, 1]]), axis=1).astype(np.float32)


def _xy_to_grid_indices(
    xy: np.ndarray, origin_xy: tuple[float, float], cell_m: float, shape: tuple[int, int]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    cols = np.floor((xy[:, 0] - origin_xy[0]) / cell_m).astype(np.int32)
    rows = np.floor((xy[:, 1] - origin_xy[1]) / cell_m).astype(np.int32)
    in_bounds = (rows >= 0) & (rows < shape[0]) & (cols >= 0) & (cols < shape[1])
    return rows, cols, in_bounds


def _build_interior_hull(
    xyz: np.ndarray,
    is_planar: np.ndarray,
    horiz_mask: np.ndarray,
    camera_origins: np.ndarray,
    config: LevelIsolationConfig,
    warnings: list[PreprocessWarning],
) -> tuple[
    tuple[float, float],
    np.ndarray,
    np.ndarray,
    np.ndarray | None,
    float,
    bool,
    bool,
]:
    pad_m = config.bev_context_buffer_m + config.interior_buffer_m + 1.0
    x_min = float(xyz[:, 0].min()) - pad_m
    y_min = float(xyz[:, 1].min()) - pad_m
    x_max = float(xyz[:, 0].max()) + pad_m
    y_max = float(xyz[:, 1].max()) + pad_m

    hull_cell = config.hull_cell_m
    hull_w = max(4, int(np.ceil((x_max - x_min) / hull_cell)))
    hull_h = max(4, int(np.ceil((y_max - y_min) / hull_cell)))
    hull_origin = (x_min, y_min)

    # Phase 1: per-column (0.50 m) local ceiling detection.
    hf_cell = config.hf_cell_m
    horiz_idx = np.flatnonzero(horiz_mask)
    local_ceil_idx = np.empty(0, dtype=np.int64)
    ceiling_coverage_ratio = 0.0

    if horiz_idx.size > 0:
        h_xyz = xyz[horiz_idx]
        col_x = np.floor((h_xyz[:, 0] - x_min) / hf_cell).astype(np.int64)
        col_y = np.floor((h_xyz[:, 1] - y_min) / hf_cell).astype(np.int64)
        col_stride = int(col_x.max()) + 1
        col_keys = col_y * col_stride + col_x
        u_cols, inv_cols = np.unique(col_keys, return_inverse=True)

        z_col_min = np.full(len(u_cols), np.inf, dtype=np.float64)
        np.minimum.at(z_col_min, inv_cols, h_xyz[:, 2])
        is_local_ceil = (h_xyz[:, 2] - z_col_min[inv_cols]) >= config.local_ceil_min_height_m
        local_ceil_idx = horiz_idx[is_local_ceil]

        n_ceil_cols = int(np.unique(inv_cols[is_local_ceil]).size) if np.any(is_local_ceil) else 0
        ceiling_coverage_ratio = float(n_ceil_cols / max(len(u_cols), 1))

    open_ceiling = (
        ceiling_coverage_ratio < config.open_ceiling_ratio_min
        or local_ceil_idx.size < config.open_ceiling_min_voxels
    )

    occ = np.zeros((hull_h, hull_w), dtype=bool)
    if open_ceiling:
        warnings.append(
            PreprocessWarning(
                code="OPEN_CEILING_FALLBACK",
                module="level_isolation",
                station_id=None,
                message=(
                    f"Ceiling coverage ratio {ceiling_coverage_ratio:.3f} "
                    f"({local_ceil_idx.size} ceiling voxels) below threshold; "
                    "falling back to planar floor/wall footprint hull"
                ),
            )
        )
        src_xy = xyz[is_planar, :2] if np.any(is_planar) else xyz[:, :2]
    else:
        src_xy = xyz[local_ceil_idx, :2]

    rows, cols, valid = _xy_to_grid_indices(src_xy, hull_origin, hull_cell, (hull_h, hull_w))
    occ[rows[valid], cols[valid]] = True

    close_iters = max(1, int(round(config.ceil_close_radius_m / hull_cell)))
    struct_8 = np.ones((3, 3), dtype=bool)
    closed = ndimage.binary_closing(occ, structure=struct_8, iterations=close_iters)
    closed = ndimage.binary_fill_holes(closed)

    labeled, n_comp = ndimage.label(closed, structure=struct_8)
    retained_core = np.zeros_like(closed)
    seeded_by_cameras = False

    if n_comp > 0:
        if len(camera_origins) > 0:
            cam_r, cam_c, cam_ok = _xy_to_grid_indices(
                camera_origins[:, :2], hull_origin, hull_cell, (hull_h, hull_w)
            )
            hit_labels: set[int] = set()
            for r_i, c_i, ok in zip(cam_r, cam_c, cam_ok, strict=True):
                if not ok:
                    continue
                r_lo = max(0, int(r_i) - 2)
                r_hi = min(hull_h, int(r_i) + 3)
                c_lo = max(0, int(c_i) - 2)
                c_hi = min(hull_w, int(c_i) + 3)
                patch_labels = labeled[r_lo:r_hi, c_lo:c_hi]
                nonzero = patch_labels[patch_labels > 0]
                for lbl in nonzero:
                    hit_labels.add(int(lbl))
            if hit_labels:
                seeded_by_cameras = True
                for lbl in hit_labels:
                    retained_core |= labeled == lbl

        if not np.any(retained_core):
            comp_sizes = np.bincount(labeled.ravel())
            comp_sizes[0] = 0
            if open_ceiling:
                best_lbl = int(np.argmax(comp_sizes))
                if best_lbl > 0:
                    retained_core = labeled == best_lbl
            else:
                min_cells = int(np.ceil(config.min_unseeded_component_m2 / (hull_cell * hull_cell)))
                keep_lbls = np.flatnonzero(comp_sizes >= min_cells)
                if keep_lbls.size == 0:
                    best_lbl = int(np.argmax(comp_sizes))
                    if best_lbl > 0:
                        keep_lbls = np.array([best_lbl])
                for lbl in keep_lbls:
                    retained_core |= labeled == int(lbl)

    # Open-top balcony extension: retain uncovered floor slab directly under a calibrated camera.
    if len(camera_origins) > 0 and horiz_idx.size > 0:
        cam_r, cam_c, cam_ok = _xy_to_grid_indices(
            camera_origins[:, :2], hull_origin, hull_cell, (hull_h, hull_w)
        )
        uncovered_cams = [
            idx
            for idx, (r_i, c_i, ok) in enumerate(zip(cam_r, cam_c, cam_ok, strict=True))
            if ok and not retained_core[r_i, c_i]
        ]
        if uncovered_cams:
            h_occ = np.zeros((hull_h, hull_w), dtype=bool)
            hr, hc, hok = _xy_to_grid_indices(
                xyz[horiz_idx, :2], hull_origin, hull_cell, (hull_h, hull_w)
            )
            h_occ[hr[hok], hc[hok]] = True
            h_closed = ndimage.binary_closing(h_occ, structure=struct_8, iterations=2)
            h_lbl, _ = ndimage.label(h_closed, structure=struct_8)
            for idx in uncovered_cams:
                lbl = int(h_lbl[cam_r[idx], cam_c[idx]])
                if lbl > 0:
                    balcony_comp = h_lbl == lbl
                    # Restrict extension to within 2.5 m of the ceiling core.
                    dist_from_core = ndimage.distance_transform_edt(~retained_core) * hull_cell
                    retained_core |= balcony_comp & (dist_from_core <= 2.5)

    if not np.any(retained_core):
        retained_core = closed if np.any(closed) else np.ones((hull_h, hull_w), dtype=bool)

    dist_core = ndimage.distance_transform_edt(~retained_core) * hull_cell
    interior_hull_mask = dist_core <= config.interior_buffer_m

    dist_hull = ndimage.distance_transform_edt(~interior_hull_mask) * hull_cell
    bev_context_mask = dist_hull <= config.bev_context_buffer_m

    alpha_boundary: np.ndarray | None = None
    if config.compute_alpha_boundary:
        alpha_boundary = _delaunay_alpha_boundary(
            retained_core,
            hull_origin,
            hull_cell,
            config.alpha_radius_m,
            config.max_alpha_points,
        )

    return (
        hull_origin,
        interior_hull_mask,
        bev_context_mask,
        alpha_boundary,
        ceiling_coverage_ratio,
        seeded_by_cameras,
        open_ceiling,
    )


def _detect_story_bases(
    xyz_int: np.ndarray,
    int_horiz_mask: np.ndarray,
    config: LevelIsolationConfig,
    *,
    open_ceiling: bool = False,
) -> list[float]:
    if not np.any(int_horiz_mask):
        return []

    h_xyz = xyz_int[int_horiz_mask]
    nh_xyz = xyz_int[~int_horiz_mask]

    z_min = float(h_xyz[:, 2].min()) - 0.10
    z_max = float(h_xyz[:, 2].max()) + 0.10
    bin_m = config.z_hist_bin_m
    n_bins = max(3, int(np.ceil((z_max - z_min) / bin_m)))

    # Measure horizontal footprint area (m^2) per 5 cm Z-bin using unique 0.20 m XY cells.
    z_bins = np.clip(np.floor((h_xyz[:, 2] - z_min) / bin_m).astype(np.int64), 0, n_bins - 1)
    cell_m = config.hull_cell_m
    cx = np.floor((h_xyz[:, 0] - float(h_xyz[:, 0].min())) / cell_m).astype(np.int64)
    cy = np.floor((h_xyz[:, 1] - float(h_xyz[:, 1].min())) / cell_m).astype(np.int64)
    x_span = int(cx.max()) + 1
    y_span = int(cy.max()) + 1
    pair_keys = (z_bins * y_span + cy) * x_span + cx
    unique_pairs = np.unique(pair_keys)
    unique_z_bins = unique_pairs // (x_span * y_span)
    area_hist = np.bincount(unique_z_bins, minlength=n_bins).astype(np.float64) * (cell_m * cell_m)

    smooth = ndimage.gaussian_filter1d(area_hist, sigma=config.z_hist_sigma)

    # Local maxima with footprint area >= slab_mode_min_area_m2.
    peaks: list[tuple[float, float]] = []
    for b_idx in range(n_bins):
        left = smooth[b_idx - 1] if b_idx > 0 else -1.0
        right = smooth[b_idx + 1] if b_idx + 1 < n_bins else -1.0
        if smooth[b_idx] >= left and smooth[b_idx] > right:
            lo_b = max(0, b_idx - 1)
            hi_b = min(n_bins, b_idx + 2)
            local_area = float(area_hist[lo_b:hi_b].sum())
            if local_area >= config.slab_mode_min_area_m2:
                z_peak = z_min + (b_idx + 0.5) * bin_m
                peaks.append((z_peak, local_area))

    if not peaks:
        return []

    # Unoriented slab role classification: floor iff nh_above >= nh_below over mode footprint.
    hf_m = config.hf_cell_m
    x0 = float(xyz_int[:, 0].min())
    y0 = float(xyz_int[:, 1].min())
    h_cx = np.floor((h_xyz[:, 0] - x0) / hf_m).astype(np.int64)
    h_cy = np.floor((h_xyz[:, 1] - y0) / hf_m).astype(np.int64)
    nh_cx = np.floor((nh_xyz[:, 0] - x0) / hf_m).astype(np.int64)
    nh_cy = np.floor((nh_xyz[:, 1] - y0) / hf_m).astype(np.int64)
    stride = max(int(h_cx.max()), int(nh_cx.max()) if len(nh_cx) else 0) + 1
    h_cell = h_cy * stride + h_cx
    nh_cell = nh_cy * stride + nh_cx

    lowest_peak = min(z_p for z_p, _ in peaks)
    floor_modes: list[tuple[float, float]] = []
    for z_peak, local_area in peaks:
        in_mode = np.abs(h_xyz[:, 2] - z_peak) <= 0.12
        if not np.any(in_mode):
            continue
        mode_cells = np.unique(h_cell[in_mode])

        # Upper-story floor candidates must have an overhead ceiling >= 1.80 m above them.
        if not open_ceiling and z_peak > lowest_peak + config.story_merge_sep_m:
            h_in_fp = np.isin(h_cell, mode_cells)
            overhead_ceil = h_xyz[h_in_fp, 2] >= (z_peak + config.local_ceil_min_height_m)
            if int(overhead_ceil.sum()) < 20:
                continue

        if len(nh_xyz) == 0:
            floor_modes.append((z_peak, local_area))
            continue
        in_fp = np.isin(nh_cell, mode_cells)
        nh_z = nh_xyz[in_fp, 2]
        nh_above = int(np.sum((nh_z >= z_peak + 0.15) & (nh_z <= z_peak + 1.20)))
        nh_below = int(np.sum((nh_z >= z_peak - 1.20) & (nh_z <= z_peak - 0.15)))
        if nh_above >= nh_below:
            floor_modes.append((z_peak, local_area))

    if not floor_modes:
        return []

    # Merge floor modes within < 1.80 m into a single story base (keeping dominant mode elevation).
    floor_modes.sort(key=lambda pair: pair[0])
    merged_groups: list[list[tuple[float, float]]] = [[floor_modes[0]]]
    for z_peak, area in floor_modes[1:]:
        if z_peak - merged_groups[-1][0][0] < config.story_merge_sep_m:
            merged_groups[-1].append((z_peak, area))
        else:
            merged_groups.append([(z_peak, area)])

    story_bases = [max(group, key=lambda pair: pair[1])[0] for group in merged_groups]
    return story_bases


def _inpaint_grid(
    grid: np.ndarray, observed: np.ndarray, active_footprint: np.ndarray
) -> np.ndarray:
    filled = grid.copy()
    if not np.any(observed):
        filled[~active_footprint] = np.nan
        return filled
    if np.any(active_footprint & (~observed)):
        _, nearest_idx = ndimage.distance_transform_edt(~observed, return_indices=True)
        nr, nc = nearest_idx[0], nearest_idx[1]
        missing = active_footprint & (~observed)
        filled[missing] = grid[nr[missing], nc[missing]]
    filled[~active_footprint] = np.nan
    return filled


def isolate_levels(
    voxel_field: VoxelField,
    manifest: IngestManifest,
    config: LevelIsolationConfig | None = None,
) -> tuple[LevelEnvelope, ...]:
    """Isolate interior stories, spatially varying (z_floor, z_ceil) height fields, and masks."""
    cfg = config if config is not None else LevelIsolationConfig()
    warnings: list[PreprocessWarning] = []

    xyz = voxel_field.xyz.astype(np.float64)
    is_planar = (voxel_field.flags & int(VoxelFlags.IS_PLANAR)) != 0
    horiz_nz = _detect_world_tilt(voxel_field, manifest, cfg, warnings)
    horiz_mask = is_planar & (np.abs(voxel_field.normals[:, 2]) >= horiz_nz)

    camera_origins = _collect_camera_origins(manifest)
    (
        hull_origin,
        interior_hull_mask,
        bev_context_mask,
        alpha_boundary,
        ceiling_coverage_ratio,
        seeded_by_cameras,
        open_ceiling,
    ) = _build_interior_hull(xyz, is_planar, horiz_mask, camera_origins, cfg, warnings)

    hull_shape = interior_hull_mask.shape
    v_r, v_c, v_ok = _xy_to_grid_indices(xyz[:, :2], hull_origin, cfg.hull_cell_m, hull_shape)
    in_interior = np.zeros(len(xyz), dtype=bool)
    in_interior[v_ok] = interior_hull_mask[v_r[v_ok], v_c[v_ok]]

    if not np.any(in_interior):
        in_interior = np.ones(len(xyz), dtype=bool)

    xyz_int = xyz[in_interior]
    int_horiz_mask = horiz_mask[in_interior]

    story_bases = _detect_story_bases(xyz_int, int_horiz_mask, cfg, open_ceiling=open_ceiling)

    # 0.50 m height-field grid spanning interior points.
    hf_cell = cfg.hf_cell_m
    hf_x0 = float(xyz_int[:, 0].min()) - hf_cell
    hf_y0 = float(xyz_int[:, 1].min()) - hf_cell
    hf_x1 = float(xyz_int[:, 0].max()) + hf_cell
    hf_y1 = float(xyz_int[:, 1].max()) + hf_cell
    hf_w = max(2, int(np.ceil((hf_x1 - hf_x0) / hf_cell)))
    hf_h = max(2, int(np.ceil((hf_y1 - hf_y0) / hf_cell)))
    hf_origin = (hf_x0, hf_y0)

    # Map hull interior mask onto 0.50 m grid centers for active footprint bounds.
    grid_rows, grid_cols = np.indices((hf_h, hf_w))
    hf_centers = np.column_stack(
        (
            hf_origin[0] + (grid_cols.ravel() + 0.5) * hf_cell,
            hf_origin[1] + (grid_rows.ravel() + 0.5) * hf_cell,
        )
    )
    hr_c, hc_c, hok_c = _xy_to_grid_indices(hf_centers, hull_origin, cfg.hull_cell_m, hull_shape)
    hf_in_hull = np.zeros(hf_h * hf_w, dtype=bool)
    hf_in_hull[hok_c] = interior_hull_mask[hr_c[hok_c], hc_c[hok_c]]
    hf_in_hull = hf_in_hull.reshape(hf_h, hf_w)

    if not story_bases:
        warnings.append(
            PreprocessWarning(
                code="SINGLE_LEVEL_PERCENTILE_FALLBACK",
                module="level_isolation",
                station_id=None,
                message=(
                    "No interior floor slab mode detected; synthesizing single level from p2/p98"
                ),
            )
        )
        z_fl = float(np.percentile(xyz_int[:, 2], 2.0))
        z_cl = float(np.percentile(xyz_int[:, 2], 98.0))
        z_floor_grid = np.where(hf_in_hull, z_fl, np.nan).astype(np.float32)
        z_ceil_grid = np.where(hf_in_hull, z_cl, np.nan).astype(np.float32)
        obs_empty = np.zeros((hf_h, hf_w), dtype=bool)
        cam_xy = (
            camera_origins[:, :2].copy()
            if len(camera_origins) > 0
            else np.empty((0, 2), dtype=np.float64)
        )
        return (
            LevelEnvelope(
                schema_version="1.0",
                level_id=0,
                label="L1",
                z_floor_median_m=z_fl,
                z_ceil_median_m=z_cl,
                z_bounds_m=(z_fl - 0.40, z_cl + 0.25),
                hf_origin_xy=hf_origin,
                hf_cell_m=hf_cell,
                z_floor_grid=z_floor_grid,
                z_ceil_grid=z_ceil_grid,
                z_floor_observed_mask=obs_empty.copy(),
                z_ceil_observed_mask=obs_empty.copy(),
                hull_origin_xy=hull_origin,
                hull_cell_m=cfg.hull_cell_m,
                interior_hull_mask=interior_hull_mask.copy(),
                bev_context_mask=bev_context_mask.copy(),
                alpha_boundary_xy=None if alpha_boundary is None else alpha_boundary.copy(),
                ceiling_coverage_ratio=ceiling_coverage_ratio,
                seeded_by_cameras=seeded_by_cameras,
                camera_origins_xy=cam_xy,
                warnings=tuple(warnings),
            ),
        )

    # Sort interior horizontal voxels once by 0.50 m cell ID.
    h_xyz = xyz_int[int_horiz_mask]
    h_r, h_c, h_ok = _xy_to_grid_indices(h_xyz[:, :2], hf_origin, hf_cell, (hf_h, hf_w))
    h_xyz = h_xyz[h_ok]
    h_cell_id = (h_r[h_ok] * hf_w + h_c[h_ok]).astype(np.int64)
    h_order = np.argsort(h_cell_id, kind="quicksort")
    h_cell_sorted = h_cell_id[h_order]
    h_z_sorted = h_xyz[h_order, 2]

    first_h = np.empty(len(h_cell_sorted), dtype=bool)
    first_h[0] = True
    first_h[1:] = h_cell_sorted[1:] != h_cell_sorted[:-1]
    h_starts = np.flatnonzero(first_h)
    h_ends = np.empty_like(h_starts)
    h_ends[:-1] = h_starts[1:]
    h_ends[-1] = len(h_cell_sorted)
    h_unique_cells = h_cell_sorted[h_starts]

    # Pre-index all interior voxels by 0.50 m cell for active story footprint & open-ceiling p98.
    all_r, all_c, all_ok = _xy_to_grid_indices(xyz_int[:, :2], hf_origin, hf_cell, (hf_h, hf_w))
    all_cell_id = (all_r[all_ok] * hf_w + all_c[all_ok]).astype(np.int64)
    all_z_int = xyz_int[all_ok, 2]

    envelopes: list[LevelEnvelope] = []
    for level_id, z_base in enumerate(story_bases):
        z_fl_lo = z_base - cfg.floor_window_below_m
        z_fl_hi = z_base + cfg.floor_window_above_m

        z_floor_grid = np.full((hf_h, hf_w), np.nan, dtype=np.float32)
        z_ceil_grid = np.full((hf_h, hf_w), np.nan, dtype=np.float32)
        z_floor_obs = np.zeros((hf_h, hf_w), dtype=bool)
        z_ceil_obs = np.zeros((hf_h, hf_w), dtype=bool)

        for idx_g in range(len(h_unique_cells)):
            cid = int(h_unique_cells[idx_g])
            r_idx = cid // hf_w
            c_idx = cid % hf_w
            cell_z = h_z_sorted[int(h_starts[idx_g]) : int(h_ends[idx_g])]
            fl_cand = cell_z[(cell_z >= z_fl_lo) & (cell_z <= z_fl_hi)]
            if fl_cand.size > 0:
                z_hi = float(np.percentile(fl_cand, 85.0))
                fl_cluster = fl_cand[np.abs(fl_cand - z_hi) <= cfg.ceil_cluster_halfwidth_m]
                z_floor_grid[r_idx, c_idx] = (
                    float(np.median(fl_cluster)) if fl_cluster.size > 0 else z_hi
                )
                z_floor_obs[r_idx, c_idx] = True

        # Active story footprint: hull cells with observed floor or points in the story band.
        in_story_band = (all_z_int >= z_fl_lo) & (all_z_int <= z_base + 2.80)
        story_occ = np.zeros((hf_h, hf_w), dtype=bool)
        if np.any(in_story_band):
            band_cells = np.unique(all_cell_id[in_story_band])
            story_occ[band_cells // hf_w, band_cells % hf_w] = True
        active_fp = (z_floor_obs | story_occ) & hf_in_hull
        if not np.any(active_fp):
            active_fp = hf_in_hull

        if not np.any(z_floor_obs):
            z_floor_grid[active_fp] = float(z_base)
        else:
            z_floor_grid = _inpaint_grid(z_floor_grid, z_floor_obs, active_fp)

        # Ceiling per cell: lowest local ceiling cluster in [z_floor + 1.80, z_floor + 7.50].
        if not open_ceiling:
            for idx_g in range(len(h_unique_cells)):
                cid = int(h_unique_cells[idx_g])
                r_idx = cid // hf_w
                c_idx = cid % hf_w
                if not active_fp[r_idx, c_idx]:
                    continue
                zf_cell = float(z_floor_grid[r_idx, c_idx])
                if not np.isfinite(zf_cell):
                    continue
                cell_z = h_z_sorted[int(h_starts[idx_g]) : int(h_ends[idx_g])]
                cl_cand = cell_z[
                    (cell_z >= zf_cell + cfg.ceil_window_min_m)
                    & (cell_z <= zf_cell + cfg.ceil_window_max_m)
                ]
                if cl_cand.size > 0:
                    z_low = float(np.percentile(cl_cand, 15.0))
                    cluster = cl_cand[np.abs(cl_cand - z_low) <= cfg.ceil_cluster_halfwidth_m]
                    z_ceil_grid[r_idx, c_idx] = (
                        float(np.median(cluster)) if cluster.size > 0 else z_low
                    )
                    z_ceil_obs[r_idx, c_idx] = True
        else:
            # Open-ceiling fallback: use p98 per occupied cell above floor + 1.80 m.
            order_all = np.argsort(all_cell_id, kind="quicksort")
            sc_all = all_cell_id[order_all]
            sz_all = all_z_int[order_all]
            first_a = np.empty(len(sc_all), dtype=bool)
            first_a[0] = True
            first_a[1:] = sc_all[1:] != sc_all[:-1]
            a_starts = np.flatnonzero(first_a)
            a_ends = np.empty_like(a_starts)
            a_ends[:-1] = a_starts[1:]
            a_ends[-1] = len(sc_all)
            a_cells = sc_all[a_starts]
            for idx_a in range(len(a_cells)):
                cid = int(a_cells[idx_a])
                r_idx = cid // hf_w
                c_idx = cid % hf_w
                if not active_fp[r_idx, c_idx]:
                    continue
                zf_cell = float(z_floor_grid[r_idx, c_idx])
                cz = sz_all[int(a_starts[idx_a]) : int(a_ends[idx_a])]
                above = cz[cz >= zf_cell + cfg.ceil_window_min_m]
                if above.size > 0:
                    z_ceil_grid[r_idx, c_idx] = float(np.percentile(above, 98.0))
                    z_ceil_obs[r_idx, c_idx] = True

        if not np.any(z_ceil_obs):
            fallback_ceil = float(np.percentile(xyz_int[:, 2], 98.0))
            if fallback_ceil < z_base + cfg.ceil_window_min_m:
                fallback_ceil = z_base + 2.80
            z_ceil_grid[active_fp] = fallback_ceil
        else:
            z_ceil_grid = _inpaint_grid(z_ceil_grid, z_ceil_obs, active_fp)

        valid_fl = z_floor_grid[np.isfinite(z_floor_grid)]
        valid_cl = z_ceil_grid[np.isfinite(z_ceil_grid)]
        z_floor_med = float(np.median(valid_fl)) if valid_fl.size > 0 else float(z_base)
        z_ceil_med = float(np.median(valid_cl)) if valid_cl.size > 0 else float(z_base + 2.80)
        z_lo_bound = float(valid_fl.min()) - 0.40 if valid_fl.size > 0 else z_floor_med - 0.40
        z_hi_bound = float(valid_cl.max()) + 0.25 if valid_cl.size > 0 else z_ceil_med + 0.25

        # Assign cameras to this level by elevation proximity.
        if len(camera_origins) > 0:
            if len(story_bases) == 1:
                lvl_cams = camera_origins[:, :2].copy()
            else:
                # Assign each camera to the highest story base below (or within 0.30 m of) its Z.
                cam_keep = []
                for cam in camera_origins:
                    best_lvl = 0
                    for s_idx, sb in enumerate(story_bases):
                        if cam[2] >= sb - 0.30:
                            best_lvl = s_idx
                    if best_lvl == level_id:
                        cam_keep.append(cam[:2])
                lvl_cams = (
                    np.asarray(cam_keep, dtype=np.float64).reshape(-1, 2)
                    if cam_keep
                    else np.empty((0, 2), dtype=np.float64)
                )
        else:
            lvl_cams = np.empty((0, 2), dtype=np.float64)

        envelopes.append(
            LevelEnvelope(
                schema_version="1.0",
                level_id=level_id,
                label=f"L{level_id + 1}",
                z_floor_median_m=z_floor_med,
                z_ceil_median_m=z_ceil_med,
                z_bounds_m=(z_lo_bound, z_hi_bound),
                hf_origin_xy=hf_origin,
                hf_cell_m=hf_cell,
                z_floor_grid=z_floor_grid,
                z_ceil_grid=z_ceil_grid,
                z_floor_observed_mask=z_floor_obs,
                z_ceil_observed_mask=z_ceil_obs,
                hull_origin_xy=hull_origin,
                hull_cell_m=cfg.hull_cell_m,
                interior_hull_mask=interior_hull_mask.copy(),
                bev_context_mask=bev_context_mask.copy(),
                alpha_boundary_xy=None if alpha_boundary is None else alpha_boundary.copy(),
                ceiling_coverage_ratio=ceiling_coverage_ratio,
                seeded_by_cameras=seeded_by_cameras,
                camera_origins_xy=lvl_cams,
                warnings=tuple(warnings) if level_id == 0 else (),
            )
        )

    return tuple(envelopes)


def query_level_heights(
    envelope: LevelEnvelope, xy: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized lookup returning (z_floor, z_ceil, in_bev_context) for shifted world XY points."""
    pts_xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
    n_pts = len(pts_xy)
    z_floor = np.full(n_pts, np.nan, dtype=np.float32)
    z_ceil = np.full(n_pts, np.nan, dtype=np.float32)
    in_bev = np.zeros(n_pts, dtype=bool)
    if n_pts == 0:
        return z_floor, z_ceil, in_bev

    hf_r, hf_c, hf_ok = _xy_to_grid_indices(
        pts_xy, envelope.hf_origin_xy, envelope.hf_cell_m, envelope.z_floor_grid.shape
    )
    if np.any(hf_ok):
        z_floor[hf_ok] = envelope.z_floor_grid[hf_r[hf_ok], hf_c[hf_ok]]
        z_ceil[hf_ok] = envelope.z_ceil_grid[hf_r[hf_ok], hf_c[hf_ok]]

    # Fill exterior points inside bev_context_mask with level medians outside HF footprint.
    hull_r, hull_c, hull_ok = _xy_to_grid_indices(
        pts_xy, envelope.hull_origin_xy, envelope.hull_cell_m, envelope.bev_context_mask.shape
    )
    if np.any(hull_ok):
        in_bev[hull_ok] = envelope.bev_context_mask[hull_r[hull_ok], hull_c[hull_ok]]

    missing_in_bev = in_bev & (~np.isfinite(z_floor))
    if np.any(missing_in_bev):
        z_floor[missing_in_bev] = np.float32(envelope.z_floor_median_m)
        z_ceil[missing_in_bev] = np.float32(envelope.z_ceil_median_m)

    return z_floor, z_ceil, in_bev


def interior_voxel_mask(voxel_field: VoxelField, envelopes: Sequence[LevelEnvelope]) -> np.ndarray:
    """Return boolean mask of voxels inside at least one LevelEnvelope.interior_hull_mask."""
    n_voxels = len(voxel_field.xyz)
    inside = np.zeros(n_voxels, dtype=bool)
    if n_voxels == 0 or not envelopes:
        return inside
    xy = voxel_field.xyz[:, :2].astype(np.float64)
    for env in envelopes:
        r_idx, c_idx, ok = _xy_to_grid_indices(
            xy, env.hull_origin_xy, env.hull_cell_m, env.interior_hull_mask.shape
        )
        if np.any(ok):
            inside[ok] |= env.interior_hull_mask[r_idx[ok], c_idx[ok]]
    return inside
