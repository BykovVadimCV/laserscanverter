from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from scipy.spatial import Delaunay, QhullError

from laserscanverter.contracts import (
    IngestManifest,
    LevelEnvelope,
    NormalSource,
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
    min_story_floor_area_m2: float = 10.0
    min_story_area_frac: float = 0.10
    upper_floor_ceil_clearance_m: float = 0.10
    upper_floor_clamp_dilate_cells: int = 1
    level_band_pad_m: float = 0.15
    z_bounds_pad_m: float = 0.20
    max_upper_story_floor_iqr_m: float = 0.40
    max_upper_story_ceil_iqr_m: float = 0.75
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


def _index_cells_1d(
    xy: np.ndarray,
    z_vals: np.ndarray,
    hf_origin: tuple[float, float],
    hf_cell: float,
    hf_shape: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if len(xy) == 0:
        empty_i = np.empty(0, dtype=np.int64)
        empty_f = np.empty(0, dtype=np.float64)
        return empty_i, empty_i, empty_i, empty_f
    r_i, c_i, ok = _xy_to_grid_indices(xy, hf_origin, hf_cell, hf_shape)
    if not np.any(ok):
        empty_i = np.empty(0, dtype=np.int64)
        empty_f = np.empty(0, dtype=np.float64)
        return empty_i, empty_i, empty_i, empty_f
    cell_id = (r_i[ok] * hf_shape[1] + c_i[ok]).astype(np.int64)
    order = np.argsort(cell_id, kind="quicksort")
    cell_sorted = cell_id[order]
    z_sorted = z_vals[ok][order]
    first = np.empty(len(cell_sorted), dtype=bool)
    first[0] = True
    first[1:] = cell_sorted[1:] != cell_sorted[:-1]
    starts = np.flatnonzero(first)
    ends = np.empty_like(starts)
    ends[:-1] = starts[1:]
    ends[-1] = len(cell_sorted)
    return cell_sorted[starts], starts, ends, z_sorted


def _detect_story_bases(
    xyz_int: np.ndarray,
    int_floor_horiz_mask: np.ndarray,
    int_ceil_horiz_mask: np.ndarray,
    config: LevelIsolationConfig,
    *,
    open_ceiling: bool = False,
    has_oriented_normals: bool = False,
) -> list[float]:
    if not np.any(int_floor_horiz_mask):
        return []

    h_xyz = xyz_int[int_floor_horiz_mask]
    c_xyz = xyz_int[int_ceil_horiz_mask]
    nh_xyz = xyz_int[~(int_floor_horiz_mask | int_ceil_horiz_mask)]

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

    smooth: np.ndarray = ndimage.gaussian_filter1d(area_hist, sigma=config.z_hist_sigma)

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

    hf_m = config.hf_cell_m
    x0 = float(xyz_int[:, 0].min())
    y0 = float(xyz_int[:, 1].min())
    h_cx = np.floor((h_xyz[:, 0] - x0) / hf_m).astype(np.int64)
    h_cy = np.floor((h_xyz[:, 1] - y0) / hf_m).astype(np.int64)
    c_cx = np.floor((c_xyz[:, 0] - x0) / hf_m).astype(np.int64)
    c_cy = np.floor((c_xyz[:, 1] - y0) / hf_m).astype(np.int64)
    nh_cx = np.floor((nh_xyz[:, 0] - x0) / hf_m).astype(np.int64)
    nh_cy = np.floor((nh_xyz[:, 1] - y0) / hf_m).astype(np.int64)
    max_cx = max(
        int(h_cx.max()),
        int(c_cx.max()) if len(c_cx) else 0,
        int(nh_cx.max()) if len(nh_cx) else 0,
    )
    stride = max_cx + 1
    h_cell = h_cy * stride + h_cx
    c_cell = c_cy * stride + c_cx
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
            c_in_fp = np.isin(c_cell, mode_cells)
            overhead_ceil = c_xyz[c_in_fp, 2] >= (z_peak + config.local_ceil_min_height_m)
            if int(overhead_ceil.sum()) < 20:
                continue

        if has_oriented_normals or len(nh_xyz) == 0:
            floor_modes.append((z_peak, local_area))
            continue
        # Unoriented slab role classification: floor iff nh_above >= nh_below over mode footprint.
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

    return [max(group, key=lambda pair: pair[1])[0] for group in merged_groups]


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


def _assign_level_cameras(
    camera_origins: np.ndarray,
    story_bases: Sequence[float],
    level_id: int,
) -> np.ndarray:
    if len(camera_origins) == 0:
        return np.empty((0, 3), dtype=np.float64)
    if len(story_bases) == 1:
        return camera_origins.copy()
    kept_cams = []
    for cam in camera_origins:
        best_lvl = 0
        for s_idx, sb in enumerate(story_bases):
            if cam[2] >= sb - 0.30:
                best_lvl = s_idx
        if best_lvl == level_id:
            kept_cams.append(cam)
    if not kept_cams:
        return np.empty((0, 3), dtype=np.float64)
    return np.asarray(kept_cams, dtype=np.float64).reshape(-1, 3)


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
    has_oriented_normals = voxel_field.normal_source in (
        NormalSource.PRECOMPUTED_VERIFIED,
        NormalSource.PCA_BILATERAL_RAY_ORIENTED,
    )
    if has_oriented_normals:
        floor_horiz_mask = is_planar & (voxel_field.normals[:, 2] >= horiz_nz)
        ceil_horiz_mask = is_planar & (voxel_field.normals[:, 2] <= -horiz_nz)
    else:
        floor_horiz_mask = horiz_mask
        ceil_horiz_mask = horiz_mask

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
    int_planar = is_planar[in_interior]
    int_horiz = horiz_mask[in_interior]
    int_floor_horiz = floor_horiz_mask[in_interior]
    int_ceil_horiz = ceil_horiz_mask[in_interior]

    story_bases = _detect_story_bases(
        xyz_int,
        int_floor_horiz,
        int_ceil_horiz,
        cfg,
        open_ceiling=open_ceiling,
        has_oriented_normals=has_oriented_normals,
    )

    hf_cell = cfg.hf_cell_m
    hf_x0 = float(xyz_int[:, 0].min()) - hf_cell
    hf_y0 = float(xyz_int[:, 1].min()) - hf_cell
    hf_x1 = float(xyz_int[:, 0].max()) + hf_cell
    hf_y1 = float(xyz_int[:, 1].max()) + hf_cell
    hf_w = max(2, int(np.ceil((hf_x1 - hf_x0) / hf_cell)))
    hf_h = max(2, int(np.ceil((hf_y1 - hf_y0) / hf_cell)))
    hf_origin = (hf_x0, hf_y0)

    grid_rows, grid_cols = np.indices((hf_h, hf_w))
    hf_centers = np.column_stack(
        (
            hf_origin[0] + (grid_cols.ravel() + 0.5) * hf_cell,
            hf_origin[1] + (grid_rows.ravel() + 0.5) * hf_cell,
        )
    )
    hr_c, hc_c, hok_c = _xy_to_grid_indices(hf_centers, hull_origin, cfg.hull_cell_m, hull_shape)
    hf_in_hull_flat = np.zeros(hf_h * hf_w, dtype=bool)
    hf_in_hull_flat[hok_c] = interior_hull_mask[hr_c[hok_c], hc_c[hok_c]]
    hf_in_hull = hf_in_hull_flat.reshape(hf_h, hf_w)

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
                z_bounds_m=(z_fl - cfg.z_bounds_pad_m, z_cl + cfg.z_bounds_pad_m),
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

    f_cells, f_starts, f_ends, f_z_sorted = _index_cells_1d(
        xyz_int[int_floor_horiz, :2], xyz_int[int_floor_horiz, 2], hf_origin, hf_cell, (hf_h, hf_w)
    )
    c_cells, c_starts, c_ends, c_z_sorted = _index_cells_1d(
        xyz_int[int_ceil_horiz, :2], xyz_int[int_ceil_horiz, 2], hf_origin, hf_cell, (hf_h, hf_w)
    )

    all_r, all_c, all_ok = _xy_to_grid_indices(xyz_int[:, :2], hf_origin, hf_cell, (hf_h, hf_w))
    all_cell_id = (all_r[all_ok] * hf_w + all_c[all_ok]).astype(np.int64)
    all_z_int = xyz_int[all_ok, 2]

    # Pass A: Build candidate floor grids, suppress upper-story lower-ceiling contamination,
    # and prune ghost upper stories below area thresholds.
    floor_candidates: list[tuple[float, np.ndarray, np.ndarray, float]] = []
    for cand_idx, z_base in enumerate(story_bases):
        below_margin = (
            min(cfg.floor_window_below_m, 0.18)
            if (cand_idx >= 1 and not has_oriented_normals)
            else cfg.floor_window_below_m
        )
        z_fl_lo = z_base - below_margin
        z_fl_hi = z_base + cfg.floor_window_above_m

        z_floor_grid = np.full((hf_h, hf_w), np.nan, dtype=np.float32)
        z_floor_obs = np.zeros((hf_h, hf_w), dtype=bool)

        has_above_dil: np.ndarray | None = None
        if cand_idx >= 1:
            above_pts = (all_z_int >= z_base + 0.15) & (all_z_int <= z_base + 2.50)
            above_grid = np.zeros((hf_h, hf_w), dtype=bool)
            if np.any(above_pts):
                above_cells = np.unique(all_cell_id[above_pts])
                above_grid[above_cells // hf_w, above_cells % hf_w] = True
            has_above_dil = ndimage.maximum_filter(above_grid, size=3)

        for idx_g in range(len(f_cells)):
            cid = int(f_cells[idx_g])
            r_idx = cid // hf_w
            c_idx = cid % hf_w
            if not hf_in_hull[r_idx, c_idx]:
                continue
            if has_above_dil is not None and not has_above_dil[r_idx, c_idx]:
                continue
            cell_z = f_z_sorted[int(f_starts[idx_g]) : int(f_ends[idx_g])]
            fl_cand = cell_z[(cell_z >= z_fl_lo) & (cell_z <= z_fl_hi)]
            if fl_cand.size > 0:
                z_hi = float(np.percentile(fl_cand, 85.0))
                fl_cluster = fl_cand[np.abs(fl_cand - z_hi) <= cfg.ceil_cluster_halfwidth_m]
                z_floor_grid[r_idx, c_idx] = (
                    float(np.median(fl_cluster)) if fl_cluster.size > 0 else z_hi
                )
                z_floor_obs[r_idx, c_idx] = True

        obs_area_m2 = float(z_floor_obs.sum()) * (hf_cell * hf_cell)
        floor_candidates.append((z_base, z_floor_grid, z_floor_obs, obs_area_m2))

    primary_idx = int(np.argmax([cand[3] for cand in floor_candidates]))
    primary_area_m2 = floor_candidates[primary_idx][3]
    kept_stories = [
        cand
        for idx, cand in enumerate(floor_candidates)
        if idx == primary_idx
        or (
            cand[3] >= cfg.min_story_floor_area_m2
            and cand[3] >= cfg.min_story_area_frac * primary_area_m2
        )
    ]
    kept_stories.sort(key=lambda cand: cand[0])
    kept_bases = [cand[0] for cand in kept_stories]

    # Sort all interior voxels once when open_ceiling fallback is active.
    a_cells = np.empty(0, dtype=np.int64)
    a_starts = np.empty(0, dtype=np.int64)
    a_ends = np.empty(0, dtype=np.int64)
    sz_all = np.empty(0, dtype=np.float64)
    if open_ceiling:
        a_cells, a_starts, a_ends, sz_all = _index_cells_1d(
            xyz_int[:, :2], xyz_int[:, 2], hf_origin, hf_cell, (hf_h, hf_w)
        )

    all_r_full, all_c_full, all_ok_full = _xy_to_grid_indices(
        xyz_int[:, :2], hf_origin, hf_cell, (hf_h, hf_w)
    )

    # Pass B: Clamp ceiling search under overhead upper floors and build per-level masks.
    envelopes: list[LevelEnvelope] = []
    for level_id, (z_base, z_floor_raw, z_floor_obs, _) in enumerate(kept_stories):
        has_upper = level_id + 1 < len(kept_stories)
        z_next_base = kept_stories[level_id + 1][0] if has_upper else None
        z_occ_lo = z_base - cfg.floor_window_below_m if level_id == 0 else z_base + 0.10
        z_occ_hi = (
            min(z_base + 2.80, z_next_base - 0.15) if z_next_base is not None else z_base + 2.80
        )
        in_story_band = (all_z_int >= z_occ_lo) & (all_z_int <= z_occ_hi)
        story_occ = np.zeros((hf_h, hf_w), dtype=bool)
        if np.any(in_story_band):
            band_cells = np.unique(all_cell_id[in_story_band])
            story_occ[band_cells // hf_w, band_cells % hf_w] = True
        active_fp = (z_floor_obs | story_occ) & hf_in_hull
        if not np.any(active_fp):
            active_fp = hf_in_hull

        if not np.any(z_floor_obs):
            z_floor_grid = np.where(active_fp, np.float32(z_base), np.nan).astype(np.float32)
        else:
            z_floor_grid = _inpaint_grid(z_floor_raw, z_floor_obs, active_fp)

        next_floor_fp: np.ndarray | None = None
        next_floor_z: np.ndarray | None = None
        if has_upper:
            _, next_raw_z, next_obs, _ = kept_stories[level_id + 1]
            # Fill holes inside L2 slab so unhit interior tiles still cap L1's ceiling below L2.
            next_floor_fp = ndimage.binary_fill_holes(next_obs)
            if cfg.upper_floor_clamp_dilate_cells > 0:
                next_floor_fp = ndimage.binary_dilation(
                    next_floor_fp,
                    structure=np.ones((3, 3), dtype=bool),
                    iterations=cfg.upper_floor_clamp_dilate_cells,
                )
            next_floor_z = _inpaint_grid(next_raw_z, next_obs, next_floor_fp)

        z_ceil_grid = np.full((hf_h, hf_w), np.nan, dtype=np.float32)
        z_ceil_obs = np.zeros((hf_h, hf_w), dtype=bool)

        if not open_ceiling:
            for idx_g in range(len(c_cells)):
                cid = int(c_cells[idx_g])
                r_idx = cid // hf_w
                c_idx = cid % hf_w
                if not active_fp[r_idx, c_idx]:
                    continue
                zf_cell = float(z_floor_grid[r_idx, c_idx])
                if not np.isfinite(zf_cell):
                    continue
                z_ceil_hi = zf_cell + cfg.ceil_window_max_m
                if (
                    next_floor_fp is not None
                    and next_floor_z is not None
                    and next_floor_fp[r_idx, c_idx]
                    and np.isfinite(next_floor_z[r_idx, c_idx])
                ):
                    z_ceil_hi = min(
                        z_ceil_hi,
                        float(next_floor_z[r_idx, c_idx]) - cfg.upper_floor_ceil_clearance_m,
                    )
                z_ceil_lo = zf_cell + cfg.ceil_window_min_m
                if z_ceil_hi < z_ceil_lo:
                    continue
                cell_z = c_z_sorted[int(c_starts[idx_g]) : int(c_ends[idx_g])]
                cl_cand = cell_z[(cell_z >= z_ceil_lo) & (cell_z <= z_ceil_hi)]
                if cl_cand.size > 0:
                    z_low = float(np.percentile(cl_cand, 15.0))
                    cluster = cl_cand[np.abs(cl_cand - z_low) <= cfg.ceil_cluster_halfwidth_m]
                    z_ceil_grid[r_idx, c_idx] = (
                        float(np.median(cluster)) if cluster.size > 0 else z_low
                    )
                    z_ceil_obs[r_idx, c_idx] = True
        else:
            for idx_a in range(len(a_cells)):
                cid = int(a_cells[idx_a])
                r_idx = cid // hf_w
                c_idx = cid % hf_w
                if not active_fp[r_idx, c_idx]:
                    continue
                zf_cell = float(z_floor_grid[r_idx, c_idx])
                cz = sz_all[int(a_starts[idx_a]) : int(a_ends[idx_a])]
                above = cz[cz >= zf_cell + cfg.ceil_window_min_m]
                if (
                    next_floor_fp is not None
                    and next_floor_z is not None
                    and next_floor_fp[r_idx, c_idx]
                    and np.isfinite(next_floor_z[r_idx, c_idx])
                ):
                    above = above[
                        above
                        <= float(next_floor_z[r_idx, c_idx]) - cfg.upper_floor_ceil_clearance_m
                    ]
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

        if next_floor_fp is not None and next_floor_z is not None:
            clamp_mask = active_fp & next_floor_fp & np.isfinite(next_floor_z)
            z_ceil_grid[clamp_mask] = np.minimum(
                z_ceil_grid[clamp_mask],
                next_floor_z[clamp_mask] - cfg.upper_floor_ceil_clearance_m,
            )

        valid_fl = z_floor_grid[np.isfinite(z_floor_grid)]
        valid_cl = z_ceil_grid[np.isfinite(z_ceil_grid)]
        if level_id >= 1:
            if valid_fl.size == 0:
                continue
            zf_iqr = float(np.percentile(valid_fl, 75.0) - np.percentile(valid_fl, 25.0))
            if zf_iqr > cfg.max_upper_story_floor_iqr_m:
                continue
            if not open_ceiling:
                if not np.any(z_ceil_obs) or valid_cl.size == 0:
                    continue
                zc_iqr = float(np.percentile(valid_cl, 75.0) - np.percentile(valid_cl, 25.0))
                if zc_iqr > cfg.max_upper_story_ceil_iqr_m:
                    continue

        z_floor_med = float(np.median(valid_fl)) if valid_fl.size > 0 else float(z_base)
        z_ceil_med = float(np.median(valid_cl)) if valid_cl.size > 0 else float(z_base + 2.80)
        z_lo_bound = (
            float(np.percentile(valid_fl, 5.0)) - cfg.z_bounds_pad_m
            if valid_fl.size > 0
            else z_floor_med - cfg.z_bounds_pad_m
        )
        z_hi_bound = (
            float(np.percentile(valid_cl, 95.0)) + cfg.z_bounds_pad_m
            if valid_cl.size > 0
            else z_ceil_med + cfg.z_bounds_pad_m
        )

        lvl_cams_3d = _assign_level_cameras(camera_origins, kept_bases, level_id)
        lvl_cams = lvl_cams_3d[:, :2].copy()

        lvl_hull_origin = hull_origin
        lvl_interior_hull = interior_hull_mask
        lvl_bev_context = bev_context_mask
        lvl_alpha_boundary = alpha_boundary
        lvl_ccr = ceiling_coverage_ratio
        lvl_seeded = seeded_by_cameras

        if len(kept_stories) >= 2:
            active_fp_dil = ndimage.binary_dilation(active_fp, iterations=1)
            zf_dil = _inpaint_grid(z_floor_grid, active_fp, active_fp_dil)
            zc_dil = _inpaint_grid(z_ceil_grid, active_fp, active_fp_dil)
            in_fp_dil = np.zeros(len(xyz_int), dtype=bool)
            in_fp_dil[all_ok_full] = active_fp_dil[all_r_full[all_ok_full], all_c_full[all_ok_full]]
            idx_fp = np.flatnonzero(in_fp_dil)
            if idx_fp.size > 0:
                zf_vox = zf_dil[all_r_full[idx_fp], all_c_full[idx_fp]]
                zc_vox = zc_dil[all_r_full[idx_fp], all_c_full[idx_fp]]
                z_v = xyz_int[idx_fp, 2]
                in_band = (
                    np.isfinite(zf_vox)
                    & np.isfinite(zc_vox)
                    & (z_v >= zf_vox - cfg.level_band_pad_m)
                    & (z_v <= zc_vox + cfg.level_band_pad_m)
                )
                lvl_idx = idx_fp[in_band]
                if lvl_idx.size > 0:
                    (
                        lvl_hull_origin,
                        lvl_interior_hull,
                        lvl_bev_context,
                        lvl_alpha_boundary,
                        lvl_ccr,
                        lvl_seeded,
                        _,
                    ) = _build_interior_hull(
                        xyz_int[lvl_idx],
                        int_planar[lvl_idx],
                        int_horiz[lvl_idx],
                        lvl_cams_3d,
                        cfg,
                        [],
                    )

        out_id = len(envelopes)
        envelopes.append(
            LevelEnvelope(
                schema_version="1.0",
                level_id=out_id,
                label=f"L{out_id + 1}",
                z_floor_median_m=z_floor_med,
                z_ceil_median_m=z_ceil_med,
                z_bounds_m=(z_lo_bound, z_hi_bound),
                hf_origin_xy=hf_origin,
                hf_cell_m=hf_cell,
                z_floor_grid=z_floor_grid,
                z_ceil_grid=z_ceil_grid,
                z_floor_observed_mask=z_floor_obs,
                z_ceil_observed_mask=z_ceil_obs,
                hull_origin_xy=lvl_hull_origin,
                hull_cell_m=cfg.hull_cell_m,
                interior_hull_mask=lvl_interior_hull.copy(),
                bev_context_mask=lvl_bev_context.copy(),
                alpha_boundary_xy=None if lvl_alpha_boundary is None else lvl_alpha_boundary.copy(),
                ceiling_coverage_ratio=lvl_ccr,
                seeded_by_cameras=lvl_seeded,
                camera_origins_xy=lvl_cams,
                warnings=tuple(warnings) if out_id == 0 else (),
            )
        )

    return tuple(envelopes)


@dataclass(frozen=True)
class WallHeightProfile:
    floor: np.ndarray
    ceiling: np.ndarray
    floor_observed: np.ndarray
    ceiling_observed: np.ndarray
    floor_step_depth_corroborated: np.ndarray


def sample_wall_heights(
    envelope: LevelEnvelope,
    xy: np.ndarray,
    normals: np.ndarray,
    thickness_m: float,
    near_m: float = 0.35,
) -> WallHeightProfile:
    """Probe both sides from the wall faces. Never use inpainted cells as step evidence."""
    normal = np.broadcast_to(normals, xy.shape)
    normal = normal / np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
    distances = np.array([near_m, 1.00, 1.50]) + thickness_m / 2
    offsets = np.array([1.0, -1.0])[:, None] * distances
    probes = xy[None, None, :, :] + offsets[:, :, None, None] * normal[None, None, :, :]
    points = probes.reshape(-1, 2)
    shape = probes.shape[:-1]
    hr, hc, inside = _xy_to_grid_indices(
        points, envelope.hull_origin_xy, envelope.hull_cell_m, envelope.interior_hull_mask.shape
    )
    inside[inside] &= envelope.interior_hull_mask[hr[inside], hc[inside]]
    # Do not jump over an exterior gap to another part of a non-convex building.
    interior = np.logical_and.accumulate(inside.reshape(shape), axis=1)
    r, c, valid = _xy_to_grid_indices(
        points, envelope.hf_origin_xy, envelope.hf_cell_m, envelope.z_floor_grid.shape
    )
    r = np.where(valid, r, 0)
    c = np.where(valid, c, 0)
    usable = interior & valid.reshape(shape)
    floors = envelope.z_floor_grid[r, c].reshape(shape)
    ceilings = envelope.z_ceil_grid[r, c].reshape(shape)
    f_ok = usable & np.isfinite(floors) & envelope.z_floor_observed_mask[r, c].reshape(shape)
    c_ok = usable & np.isfinite(ceilings) & envelope.z_ceil_observed_mask[r, c].reshape(shape)
    floor = np.min(np.where(f_ok, floors, np.inf), axis=(0, 1)).astype(np.float64)
    # Preserve local soffits. Use deeper ceilings only where near observations are missing.
    tops = np.max(np.where(c_ok, ceilings, -np.inf), axis=0)
    ceiling = np.where(
        np.isfinite(tops[0]), tops[0], np.where(np.isfinite(tops[1]), tops[1], tops[2])
    ).astype(np.float64)
    seen_f = np.isfinite(floor)
    seen_c = np.isfinite(ceiling)
    agrees = f_ok & (np.abs(floors - np.where(seen_f, floor, 0.0)) <= 0.06)
    confirmed = (agrees[:, 0] & agrees[:, 1:].any(axis=1)).any(axis=0)
    return WallHeightProfile(
        np.where(seen_f, floor, envelope.z_floor_median_m),
        np.where(seen_c, ceiling, envelope.z_ceil_median_m),
        seen_f,
        seen_c,
        confirmed,
    )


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
