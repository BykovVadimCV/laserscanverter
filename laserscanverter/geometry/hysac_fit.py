from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy import ndimage, optimize, signal

from laserscanverter.contracts import (
    LevelEnvelope,
    SemanticBEVBundle,
    ThicknessSource,
    VoxelField,
    VoxelFlags,
    WallFaceCandidate,
)
from laserscanverter.geometry.density_gate import (
    DensityGateConfig,
    StreamingWallTileAccumulator,
    WallPlaneSpec,
    evaluate_adaptive_wall_tiles,
)


@dataclass(frozen=True)
class HysacConfig:
    """Configuration for semantic-gated HYSAC 3D twin-face and curved bay-arc fitting."""

    semantic_prob_min: float = 0.40
    angle_hist_sigma_deg: float = 2.0
    angle_peak_sep_deg: int = 12
    angle_cluster_tol_deg: float = 10.0
    corridor_cell_m: float = 0.25
    kde_bin_m: float = 0.01
    kde_sigma_m: float = 0.012
    kde_min_peak_dist_m: float = 0.06
    kde_min_height_frac: float = 0.12
    kde_min_prom_frac: float = 0.08
    inlier_band_m: float = 0.032
    inlier_normal_cos_min: float = 0.85
    huber_delta_m: float = 0.012
    huber_iters: int = 5
    segment_gap_m: float = 0.45
    opening_bridge_prob_min: float = 0.40
    min_face_length_m: float = 0.30
    min_face_voxels: int = 25
    twin_max_angle_deg: float = 3.0
    twin_min_sep_m: float = 0.06
    twin_max_sep_m: float = 0.65
    twin_min_overlap_m: float = 0.35
    twin_min_overlap_frac: float = 0.30
    snap_max_angle_deg: float = 1.2
    snap_max_p95_m: float = 0.020
    reveal_min_voxels: int = 40
    reveal_min_span_m: float = 0.10
    reveal_max_depth_m: float = 0.65
    reveal_min_depth_m: float = 0.04
    reveal_outer_setback_m: float = 0.06
    arc_unexplained_dist_m: float = 0.035
    arc_min_length_m: float = 1.0
    arc_min_turn_deg: float = 18.0
    arc_max_turn_deg: float = 270.0
    arc_min_radius_m: float = 2.0
    arc_max_radius_m: float = 30.0
    arc_max_p90_m: float = 0.025
    arc_min_sagitta_m: float = 0.04
    arc_soft_l1_scale_m: float = 0.015


@dataclass(frozen=True)
class CurvedBayArc:
    """Parametric circular bay-wall candidate (R >= 2.0 m) emitted by fit_curved_bay_arcs."""

    arc_id: int
    p1_xy: tuple[float, float]
    p2_xy: tuple[float, float]
    center_xy: tuple[float, float]
    radius_m: float
    ccw: bool
    inlier_voxel_count: int
    fit_rmse_m: float
    p90_radial_m: float
    thickness_m: float = 0.25
    thickness_source: ThicknessSource = "prior_default"


def should_snap_faces(
    angle_diff_deg: float,
    combined_p95_m: float,
    *,
    max_angle_deg: float = 1.2,
    max_p95_m: float = 0.020,
) -> bool:
    """Dual-gate angular snap rule: straighten neural jitter while preserving 1.5-5.0 deg kinks."""
    return abs(angle_diff_deg) <= max_angle_deg and combined_p95_m <= max_p95_m


def _huber_irls_line_2d(
    pts_xy: np.ndarray, delta_m: float = 0.012, n_iters: int = 5
) -> tuple[np.ndarray, float, float, float]:
    """Fit 2D line n @ p + d = 0 via Huber IRLS total least squares; return (n, d, rmse, p95)."""
    weights = np.ones(len(pts_xy), dtype=np.float64)
    normal = np.array([1.0, 0.0], dtype=np.float64)
    d_val = 0.0
    residuals = np.zeros(len(pts_xy), dtype=np.float64)

    for _ in range(n_iters):
        w_sum = max(float(weights.sum()), 1e-12)
        mean = np.sum(pts_xy * weights[:, None], axis=0) / w_sum
        centered = pts_xy - mean[None, :]
        cov = (centered.T * weights[None, :]) @ centered / w_sum
        _, eigvecs = np.linalg.eigh(cov)
        normal = eigvecs[:, 0]
        n_norm = max(float(np.hypot(normal[0], normal[1])), 1e-12)
        normal = normal / n_norm
        d_val = -float(np.dot(normal, mean))
        residuals = np.abs(pts_xy @ normal + d_val)
        weights = np.where(residuals <= delta_m, 1.0, delta_m / np.maximum(residuals, 1e-9))

    rmse = float(np.sqrt(np.mean(residuals * residuals)))
    p95 = float(np.percentile(residuals, 95.0))
    return normal, d_val, rmse, p95


def _xy_to_bev_ij(
    xy: np.ndarray, semantic_bev: SemanticBEVBundle
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    height, width = semantic_bev.shape_hw
    j = np.floor((xy[:, 0] - semantic_bev.origin_xy[0]) / semantic_bev.pixel_m).astype(np.int32)
    i = (
        height
        - 1
        - np.floor((xy[:, 1] - semantic_bev.origin_xy[1]) / semantic_bev.pixel_m).astype(np.int32)
    )
    ok = (i >= 0) & (i < height) & (j >= 0) & (j < width)
    return i, j, ok


def _sample_bev_prob(
    xy: np.ndarray, semantic_bev: SemanticBEVBundle, class_indices: Sequence[int]
) -> np.ndarray:
    i, j, ok = _xy_to_bev_ij(xy, semantic_bev)
    probs = np.zeros(len(xy), dtype=np.float32)
    if not np.any(ok):
        return probs
    for cls_idx in class_indices:
        if cls_idx < semantic_bev.prob.shape[0]:
            probs[ok] += semantic_bev.prob[cls_idx, i[ok], j[ok]]
    return probs


def _orient_normal_toward_room(
    p1: np.ndarray, p2: np.ndarray, normal: np.ndarray, semantic_bev: SemanticBEVBundle
) -> np.ndarray:
    mid = 0.5 * (p1 + p2)
    probes = np.vstack((mid + 0.15 * normal, mid - 0.15 * normal))
    room_p = _sample_bev_prob(probes, semantic_bev, (1, 6))
    if float(room_p[1]) > float(room_p[0]) + 0.05:
        return -normal
    return normal


def _split_face_along_tangent(
    pts_xy: np.ndarray,
    pts_z: np.ndarray,
    normal: np.ndarray,
    d_val: float,
    semantic_bev: SemanticBEVBundle,
    config: HysacConfig,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, float, float]]:
    """Split inliers along tangent u at gaps > segment_gap_m unless bridged by semantic opening."""
    tangent = np.array([-normal[1], normal[0]], dtype=np.float64)
    origin_on_line = -d_val * normal
    u_vals = (pts_xy - origin_on_line[None, :]) @ tangent
    order = np.argsort(u_vals)
    u_sorted = u_vals[order]
    diffs = np.diff(u_sorted)
    gap_positions = np.flatnonzero(diffs > config.segment_gap_m)

    split_points = [0]
    for g_pos in gap_positions:
        u_lo = float(u_sorted[g_pos])
        u_hi = float(u_sorted[g_pos + 1])
        # Bridge across real doors/windows/full_openings where Tier 3 p_open >= 0.40.
        n_probe = max(3, int(math.ceil((u_hi - u_lo) / 0.10)))
        u_probes = np.linspace(u_lo + 0.05, u_hi - 0.05, n_probe)
        xy_probes = origin_on_line[None, :] + u_probes[:, None] * tangent[None, :]
        p_open = _sample_bev_prob(xy_probes, semantic_bev, (3, 4, 5))
        if float(np.mean(p_open)) < config.opening_bridge_prob_min:
            split_points.append(int(g_pos) + 1)
    split_points.append(len(u_sorted))

    segments: list[tuple[np.ndarray, np.ndarray, np.ndarray, float, float]] = []
    for s_idx in range(len(split_points) - 1):
        lo = split_points[s_idx]
        hi = split_points[s_idx + 1]
        if (hi - lo) < config.min_face_voxels:
            continue
        seg_u_min = float(u_sorted[lo])
        seg_u_max = float(u_sorted[hi - 1])
        if (seg_u_max - seg_u_min) < config.min_face_length_m:
            continue
        seg_idx = order[lo:hi]
        p1 = origin_on_line + seg_u_min * tangent
        p2 = origin_on_line + seg_u_max * tangent
        z_lo = float(np.percentile(pts_z[seg_idx], 2.0))
        z_hi = float(np.percentile(pts_z[seg_idx], 98.0))
        if z_hi <= z_lo:
            z_lo = float(pts_z[seg_idx].min())
            z_hi = float(pts_z[seg_idx].max()) + 0.05
        segments.append((p1, p2, seg_idx, z_lo, z_hi))
    return segments


def _pair_twin_faces(raw_faces: list[dict[str, object]], config: HysacConfig) -> dict[int, int]:
    n_f = len(raw_faces)
    best_pairs: list[tuple[float, int, int]] = []
    cos_min = math.cos(math.radians(config.twin_max_angle_deg))

    for i in range(n_f):
        fi = raw_faces[i]
        p1_i = np.array(fi["p1_xy"], dtype=np.float64)
        p2_i = np.array(fi["p2_xy"], dtype=np.float64)
        n_i = np.array(fi["normal_xy"], dtype=np.float64)
        t_i = p2_i - p1_i
        len_i = float(np.hypot(t_i[0], t_i[1]))
        if len_i < 1e-4:
            continue
        u_i = t_i / len_i

        for j in range(i + 1, n_f):
            fj = raw_faces[j]
            n_j = np.array(fj["normal_xy"], dtype=np.float64)
            if abs(float(np.dot(n_i, n_j))) < cos_min:
                continue
            p1_j = np.array(fj["p1_xy"], dtype=np.float64)
            p2_j = np.array(fj["p2_xy"], dtype=np.float64)
            mid_j = 0.5 * (p1_j + p2_j)
            sep = abs(float(np.dot(mid_j - p1_i, n_i)))
            if sep < config.twin_min_sep_m or sep > config.twin_max_sep_m:
                continue
            u_j1 = float(np.dot(p1_j - p1_i, u_i))
            u_j2 = float(np.dot(p2_j - p1_i, u_i))
            ov_lo = max(0.0, min(u_j1, u_j2))
            ov_hi = min(len_i, max(u_j1, u_j2))
            overlap = ov_hi - ov_lo
            len_j = float(np.hypot(*(p2_j - p1_j)))
            min_len = min(len_i, len_j)
            if overlap >= config.twin_min_overlap_m or (
                min_len > 0.0 and overlap / min_len >= config.twin_min_overlap_frac
            ):
                # Prefer tightest valid separation with high overlap.
                best_pairs.append((sep - 0.05 * overlap, i, j))

    best_pairs.sort(key=lambda entry: entry[0])
    paired: dict[int, int] = {}
    for _, i, j in best_pairs:
        if i not in paired and j not in paired:
            paired[i] = j
            paired[j] = i
    return paired


def extract_hysac_wall_faces(
    voxel_field: VoxelField,
    semantic_bev: SemanticBEVBundle,
    envelope: LevelEnvelope,
    *,
    config: HysacConfig | None = None,
    density_config: DensityGateConfig | None = None,
) -> tuple[WallFaceCandidate, ...]:
    """Extract semantic-gated 3D twin wall faces via bimodal 1D HYSAC + Huber IRLS."""
    if semantic_bev.level_id != envelope.level_id:
        raise ValueError(
            f"Level mismatch: semantic_bev.level_id={semantic_bev.level_id} "
            f"!= envelope.level_id={envelope.level_id}"
        )
    cfg = config if config is not None else HysacConfig()
    d_cfg = density_config if density_config is not None else DensityGateConfig()

    if len(voxel_field.xyz) == 0:
        return ()

    flags = voxel_field.flags
    is_vert_planar = ((flags & int(VoxelFlags.IS_PLANAR)) != 0) & (
        (flags & int(VoxelFlags.IS_VERTICAL)) != 0
    )
    z_lo_lvl, z_hi_lvl = envelope.z_bounds_m
    xyz = voxel_field.xyz.astype(np.float64)
    in_z = (xyz[:, 2] >= z_lo_lvl) & (xyz[:, 2] <= z_hi_lvl)
    cand_mask = is_vert_planar & in_z
    if not np.any(cand_mask):
        return ()

    cand_idx = np.flatnonzero(cand_mask)
    cand_xy = xyz[cand_idx, :2]
    i_bev, j_bev, ok_bev = _xy_to_bev_ij(cand_xy, semantic_bev)
    if not np.any(ok_bev):
        return ()

    cand_idx = cand_idx[ok_bev]
    i_bev = i_bev[ok_bev]
    j_bev = j_bev[ok_bev]
    # Semantic wall + opening probability P_struct = prob[2..5].
    p_struct = (
        semantic_bev.prob[2, i_bev, j_bev]
        + semantic_bev.prob[3, i_bev, j_bev]
        + semantic_bev.prob[4, i_bev, j_bev]
        + semantic_bev.prob[5, i_bev, j_bev]
    )
    sem_ok = p_struct >= cfg.semantic_prob_min
    if int(sem_ok.sum()) < cfg.min_face_voxels:
        return ()

    sel_idx = cand_idx[sem_ok]
    sel_xy = xyz[sel_idx, :2]
    sel_z = xyz[sel_idx, 2]
    sel_n_xy = voxel_field.normals[sel_idx, :2].astype(np.float64)
    n_xy_norm = np.hypot(sel_n_xy[:, 0], sel_n_xy[:, 1])
    valid_n = n_xy_norm > 1e-5
    if int(valid_n.sum()) < cfg.min_face_voxels:
        return ()

    sel_idx = sel_idx[valid_n]
    sel_xy = sel_xy[valid_n]
    sel_z = sel_z[valid_n]
    sel_n_xy = sel_n_xy[valid_n] / n_xy_norm[valid_n, None]
    sel_p_struct = p_struct[sem_ok][valid_n]

    # 1. Non-Manhattan 180-deg circular azimuth histogram.
    angles_deg = np.degrees(np.arctan2(sel_n_xy[:, 1], sel_n_xy[:, 0])) % 180.0
    hist, _ = np.histogram(angles_deg, bins=180, range=(0.0, 180.0))
    smooth_hist = ndimage.gaussian_filter1d(
        hist.astype(np.float64), sigma=cfg.angle_hist_sigma_deg, mode="wrap"
    )
    # Circular peak detection by tiling 3 periods.
    tiled = np.concatenate((smooth_hist, smooth_hist, smooth_hist))
    peaks_raw, _ = signal.find_peaks(
        tiled, distance=cfg.angle_peak_sep_deg, height=max(float(smooth_hist.max()) * 0.03, 5.0)
    )
    peak_angles = sorted({int(p - 180) for p in peaks_raw if 180 <= p < 360})
    if not peak_angles:
        peak_angles = [int(np.argmax(smooth_hist))]

    # Assign each voxel to nearest orientation peak within +/- angle_cluster_tol_deg.
    peak_arr = np.array(peak_angles, dtype=np.float64)
    ang_diff = np.abs(((angles_deg[:, None] - peak_arr[None, :] + 90.0) % 180.0) - 90.0)
    best_cluster = np.argmin(ang_diff, axis=1)
    best_diff = ang_diff[np.arange(len(angles_deg)), best_cluster]

    raw_faces: list[dict[str, object]] = []
    struct_8 = np.ones((3, 3), dtype=int)

    for c_idx, deg_center in enumerate(peak_angles):
        c_mask = (best_cluster == c_idx) & (best_diff <= cfg.angle_cluster_tol_deg)
        if int(c_mask.sum()) < cfg.min_face_voxels:
            continue
        c_xy = sel_xy[c_mask]
        c_z = sel_z[c_mask]
        c_n = sel_n_xy[c_mask]
        c_p = sel_p_struct[c_mask]

        rad = math.radians(deg_center)
        n_ref = np.array([math.cos(rad), math.sin(rad)], dtype=np.float64)

        # 2. Spatial connected-component corridors on 0.25 m grid so distant walls never merge.
        cell_m = cfg.corridor_cell_m
        x0 = float(c_xy[:, 0].min()) - cell_m
        y0 = float(c_xy[:, 1].min()) - cell_m
        gx = np.floor((c_xy[:, 0] - x0) / cell_m).astype(np.int32)
        gy = np.floor((c_xy[:, 1] - y0) / cell_m).astype(np.int32)
        grid = np.zeros((int(gy.max()) + 2, int(gx.max()) + 2), dtype=bool)
        grid[gy, gx] = True
        labeled, n_comp = ndimage.label(grid, structure=struct_8)
        pt_comp = labeled[gy, gx]

        for comp_id in range(1, n_comp + 1):
            comp_mask = pt_comp == comp_id
            if int(comp_mask.sum()) < cfg.min_face_voxels:
                continue
            comp_xy = c_xy[comp_mask]
            comp_z = c_z[comp_mask]
            comp_n = c_n[comp_mask]
            comp_p = c_p[comp_mask]

            # 3. Bimodal 1D perpendicular KDE peak separation (separates 8-20 cm twin faces).
            offsets = comp_xy @ n_ref
            s_min = float(offsets.min()) - 0.05
            s_max = float(offsets.max()) + 0.05
            n_bins = max(5, int(math.ceil((s_max - s_min) / cfg.kde_bin_m)))
            s_hist, _ = np.histogram(offsets, bins=n_bins, range=(s_min, s_max))
            sigma_bins = cfg.kde_sigma_m / cfg.kde_bin_m
            s_kde = ndimage.gaussian_filter1d(s_hist.astype(np.float64), sigma=sigma_bins)
            kde_max = float(s_kde.max())
            if kde_max <= 0.0:
                continue

            min_dist_bins = max(1, int(round(cfg.kde_min_peak_dist_m / cfg.kde_bin_m)))
            s_peaks, _ = signal.find_peaks(
                s_kde,
                distance=min_dist_bins,
                height=kde_max * cfg.kde_min_height_frac,
                prominence=kde_max * cfg.kde_min_prom_frac,
            )
            if len(s_peaks) == 0:
                s_peaks = np.array([int(np.argmax(s_kde))], dtype=np.int64)

            for pk_bin in s_peaks:
                s_center = s_min + (float(pk_bin) + 0.5) * cfg.kde_bin_m
                inlier_mask = (np.abs(offsets - s_center) <= cfg.inlier_band_m) & (
                    np.abs(comp_n @ n_ref) >= cfg.inlier_normal_cos_min
                )
                if int(inlier_mask.sum()) < cfg.min_face_voxels:
                    continue
                in_xy = comp_xy[inlier_mask]
                in_z = comp_z[inlier_mask]
                in_p = comp_p[inlier_mask]

                # 4. Huber IRLS 2D line refinement.
                fit_n, fit_d, fit_rmse, _ = _huber_irls_line_2d(
                    in_xy, delta_m=cfg.huber_delta_m, n_iters=cfg.huber_iters
                )
                # Keep refined inliers within inlier_band_m of Huber line.
                ref_ok = np.abs(in_xy @ fit_n + fit_d) <= cfg.inlier_band_m
                if int(ref_ok.sum()) < cfg.min_face_voxels:
                    continue
                in_xy = in_xy[ref_ok]
                in_z = in_z[ref_ok]
                in_p = in_p[ref_ok]

                splits = _split_face_along_tangent(in_xy, in_z, fit_n, fit_d, semantic_bev, cfg)
                for p1, p2, seg_idx, z_lo, z_hi in splits:
                    oriented_n = _orient_normal_toward_room(p1, p2, fit_n, semantic_bev)
                    raw_faces.append(
                        {
                            "p1_xy": (float(p1[0]), float(p1[1])),
                            "p2_xy": (float(p2[0]), float(p2[1])),
                            "normal_xy": (float(oriented_n[0]), float(oriented_n[1])),
                            "z_min_m": z_lo,
                            "z_max_m": z_hi,
                            "inlier_voxel_count": int(len(seg_idx)),
                            "fit_rmse_m": fit_rmse,
                            "semantic_wall_prob": float(np.mean(in_p[seg_idx])),
                        }
                    )

    if not raw_faces:
        return ()

    # Score tile_support_frac directly from VoxelField.counts (zero extra E57 pass).
    specs = [
        WallPlaneSpec(
            wall_id=idx,
            p1_xy=f["p1_xy"],  # type: ignore[arg-type]
            p2_xy=f["p2_xy"],  # type: ignore[arg-type]
            normal_xy=f["normal_xy"],  # type: ignore[arg-type]
            band_half_m=0.05,
        )
        for idx, f in enumerate(raw_faces)
    ]
    tile_acc = StreamingWallTileAccumulator(
        specs,
        z_min_m=envelope.z_floor_median_m,
        z_max_m=envelope.z_ceil_median_m,
        config=d_cfg,
    )
    tile_acc.accumulate_voxel_field(voxel_field)

    occ_counts: list[np.ndarray] = []
    for idx in range(len(raw_faces)):
        g = tile_acc.wall_grid(idx)
        occ = g[g >= d_cfg.n_min]
        if occ.size > 0:
            occ_counts.append(occ)
    global_med = float(np.median(np.concatenate(occ_counts))) if occ_counts else float(d_cfg.n_min)

    paired_map = _pair_twin_faces(raw_faces, cfg)
    candidates: list[WallFaceCandidate] = []
    for idx, f in enumerate(raw_faces):
        _, support_frac = evaluate_adaptive_wall_tiles(
            tile_acc.wall_grid(idx), global_med, config=d_cfg
        )
        candidates.append(
            WallFaceCandidate(
                face_id=idx,
                p1_xy=f["p1_xy"],  # type: ignore[arg-type]
                p2_xy=f["p2_xy"],  # type: ignore[arg-type]
                normal_xy=f["normal_xy"],  # type: ignore[arg-type]
                z_min_m=float(f["z_min_m"]),
                z_max_m=float(f["z_max_m"]),
                inlier_voxel_count=int(f["inlier_voxel_count"]),
                fit_rmse_m=float(f["fit_rmse_m"]),
                tile_support_frac=support_frac,
                gate_mode="adaptive_relative",
                semantic_wall_prob=float(f["semantic_wall_prob"]),
                paired_face_id=paired_map.get(idx),
            )
        )
    return tuple(candidates)


def estimate_exterior_reveal_thickness(
    face: WallFaceCandidate,
    voxel_field: VoxelField,
    semantic_bev: SemanticBEVBundle,
    *,
    config: HysacConfig | None = None,
) -> tuple[float, ThicknessSource] | None:
    """Estimate single-sided exterior wall thickness from perpendicular window/door reveals."""
    cfg = config if config is not None else HysacConfig()
    if len(voxel_field.xyz) == 0:
        return None

    p1 = np.array(face.p1_xy, dtype=np.float64)
    p2 = np.array(face.p2_xy, dtype=np.float64)
    delta = p2 - p1
    length = float(np.hypot(delta[0], delta[1]))
    if length < 0.30:
        return None
    u_vec = delta / length
    n_in = np.array(face.normal_xy, dtype=np.float64)

    # Identify u-intervals along the face where Tier 3 marks p_window + p_door >= 0.40.
    n_steps = max(4, int(math.ceil(length / 0.04)))
    u_grid = np.linspace(0.0, length, n_steps)
    xy_line = p1[None, :] + u_grid[:, None] * u_vec[None, :]
    p_dw = _sample_bev_prob(xy_line, semantic_bev, (3, 4))
    open_u = p_dw >= 0.40
    if not np.any(open_u):
        return None

    xyz = voxel_field.xyz.astype(np.float64)
    in_z = (xyz[:, 2] >= face.z_min_m) & (xyz[:, 2] <= face.z_max_m)
    if not np.any(in_z):
        return None
    sub_idx = np.flatnonzero(in_z)
    rel = xyz[sub_idx, :2] - p1[None, :]
    d_perp = rel @ n_in
    # Strictly behind inner face in [-reveal_max_depth_m, -reveal_min_depth_m].
    behind = (d_perp <= -cfg.reveal_min_depth_m) & (d_perp >= -cfg.reveal_max_depth_m)
    if not np.any(behind):
        return None
    sub_idx = sub_idx[behind]
    rel = rel[behind]
    depths = -d_perp[behind]
    u_pts = rel @ u_vec
    u_in = (u_pts >= 0.0) & (u_pts <= length)
    if not np.any(u_in):
        return None
    sub_idx = sub_idx[u_in]
    depths = depths[u_in]
    u_pts = u_pts[u_in]

    # Restrict to opening u-columns (with 0.12 m jamb margin) and perpendicular reveal normals.
    step_u = length / max(n_steps - 1, 1)
    u_bin = np.clip(np.rint(u_pts / max(step_u, 1e-6)).astype(np.int32), 0, n_steps - 1)
    open_dilated = ndimage.binary_dilation(open_u, iterations=3)
    in_open = open_dilated[u_bin]
    if not np.any(in_open):
        return None

    sub_idx = sub_idx[in_open]
    depths = depths[in_open]
    vox_n = voxel_field.normals[sub_idx].astype(np.float64)
    perp_mask = np.abs(vox_n[:, 0] * n_in[0] + vox_n[:, 1] * n_in[1]) <= 0.30
    if int(perp_mask.sum()) < cfg.reveal_min_voxels:
        return None

    rev_depths = depths[perp_mask]
    span = float(np.percentile(rev_depths, 95.0) - np.percentile(rev_depths, 5.0))
    if span < cfg.reveal_min_span_m:
        return None
    thickness = float(np.percentile(rev_depths, 95.0)) + cfg.reveal_outer_setback_m
    return thickness, "reveal_estimated"


def _circle_fit_hyper(xy: np.ndarray) -> tuple[float, float, float]:
    """Al-Sharadqah & Chernov (2009) Hyper algebraic circle fit returning (cx, cy, r)."""
    mean = xy.mean(axis=0)
    x = xy[:, 0] - mean[0]
    y = xy[:, 1] - mean[1]
    z = x * x + y * y
    z_mean = float(z.mean())
    n = float(len(xy))

    m_xx = float(np.dot(x, x)) / n
    m_yy = float(np.dot(y, y)) / n
    m_xy = float(np.dot(x, y)) / n
    m_xz = float(np.dot(x, z)) / n
    m_yz = float(np.dot(y, z)) / n
    m_zz = float(np.dot(z, z)) / n

    cov_xy = m_xx * m_yy - m_xy * m_xy
    var_z = m_zz - z_mean * z_mean
    a2 = 4.0 * cov_xy - 3.0 * z_mean * z_mean - m_zz
    a1 = var_z * z_mean + 4.0 * cov_xy * z_mean - m_xz * m_xz - m_yz * m_yz
    a0 = m_xz * (m_xz * m_yy - m_yz * m_xy) + m_yz * (m_yz * m_xx - m_xz * m_xy) - var_z * cov_xy
    a22 = a2 + a2

    x_root = 0.0
    y_val = a0
    for _ in range(99):
        dy = a1 + x_root * (a22 + 16.0 * x_root * x_root)
        if abs(dy) < 1e-14:
            break
        x_next = x_root - y_val / dy
        if x_next == x_root or not math.isfinite(x_next):
            break
        y_next = a0 + x_next * (a1 + x_next * (a2 + 4.0 * x_next * x_next))
        if abs(y_next) >= abs(y_val):
            break
        x_root = x_next
        y_val = y_next

    det = x_root * x_root - x_root * z_mean + cov_xy
    if abs(det) < 1e-12:
        # Fallback to centroid + mean radius if nearly collinear.
        r_fb = max(float(np.mean(np.hypot(x, y))), 1.0)
        return float(mean[0]), float(mean[1]), r_fb

    x_center = (m_xz * (m_yy - x_root) - m_yz * m_xy) / (2.0 * det)
    y_center = (m_yz * (m_xx - x_root) - m_xz * m_xy) / (2.0 * det)
    radius = math.sqrt(max(x_center * x_center + y_center * y_center + z_mean + 2.0 * x_root, 1e-6))
    return float(x_center + mean[0]), float(y_center + mean[1]), float(radius)


def fit_curved_bay_arcs(
    voxel_field: VoxelField,
    semantic_bev: SemanticBEVBundle,
    envelope: LevelEnvelope,
    straight_faces: Sequence[WallFaceCandidate],
    *,
    config: HysacConfig | None = None,
) -> tuple[CurvedBayArc, ...]:
    """Recover curved bay walls (R >= 2.0 m) via Hyper-initialized Huber geometric arc fitting."""
    if semantic_bev.level_id != envelope.level_id:
        raise ValueError(
            f"Level mismatch: semantic_bev.level_id={semantic_bev.level_id} "
            f"!= envelope.level_id={envelope.level_id}"
        )
    cfg = config if config is not None else HysacConfig()
    if len(voxel_field.xyz) == 0:
        return ()

    flags = voxel_field.flags
    is_vert = (flags & int(VoxelFlags.IS_VERTICAL)) != 0
    z_lo, z_hi = envelope.z_bounds_m
    xyz = voxel_field.xyz.astype(np.float64)
    cand = is_vert & (xyz[:, 2] >= z_lo) & (xyz[:, 2] <= z_hi)
    if not np.any(cand):
        return ()
    cand_idx = np.flatnonzero(cand)
    cand_xy = xyz[cand_idx, :2]

    p_struct = _sample_bev_prob(cand_xy, semantic_bev, (2, 3, 4, 5))
    keep = p_struct >= cfg.semantic_prob_min
    if int(keep.sum()) < cfg.min_face_voxels:
        return ()
    cand_idx = cand_idx[keep]
    cand_xy = cand_xy[keep]

    # Exclude voxels already explained by straight HYSAC faces.
    unexplained = np.ones(len(cand_xy), dtype=bool)
    for face in straight_faces:
        p1 = np.array(face.p1_xy, dtype=np.float64)
        p2 = np.array(face.p2_xy, dtype=np.float64)
        d_seg = p2 - p1
        seg_len = float(np.hypot(d_seg[0], d_seg[1]))
        if seg_len < 1e-4:
            continue
        u_vec = d_seg / seg_len
        n_vec = np.array(face.normal_xy, dtype=np.float64)
        rel = cand_xy - p1[None, :]
        u_proj = rel @ u_vec
        d_perp = np.abs(rel @ n_vec)
        on_face = (
            (u_proj >= -0.05) & (u_proj <= seg_len + 0.05) & (d_perp <= cfg.arc_unexplained_dist_m)
        )
        unexplained &= ~on_face

    if int(unexplained.sum()) < cfg.min_face_voxels:
        return ()

    rem_idx = cand_idx[unexplained]
    rem_xy = cand_xy[unexplained]
    rem_n = voxel_field.normals[rem_idx, :2].astype(np.float64)

    cell_m = cfg.corridor_cell_m
    x0 = float(rem_xy[:, 0].min()) - cell_m
    y0 = float(rem_xy[:, 1].min()) - cell_m
    gx = np.floor((rem_xy[:, 0] - x0) / cell_m).astype(np.int32)
    gy = np.floor((rem_xy[:, 1] - y0) / cell_m).astype(np.int32)
    grid = np.zeros((int(gy.max()) + 2, int(gx.max()) + 2), dtype=bool)
    grid[gy, gx] = True
    labeled, n_comp = ndimage.label(grid, structure=np.ones((3, 3), dtype=int))
    pt_comp = labeled[gy, gx]

    arcs: list[CurvedBayArc] = []
    for comp_id in range(1, n_comp + 1):
        c_mask = pt_comp == comp_id
        if int(c_mask.sum()) < cfg.min_face_voxels:
            continue
        pts_xy = rem_xy[c_mask]
        c_normals = rem_n[c_mask]

        # Check normal azimuth spread (must turn at least arc_min_turn_deg).
        n_norm = np.hypot(c_normals[:, 0], c_normals[:, 1])
        valid_n = n_norm > 1e-5
        if int(valid_n.sum()) < cfg.min_face_voxels:
            continue

        cx0, cy0, r0 = _circle_fit_hyper(pts_xy)
        if not (math.isfinite(cx0) and math.isfinite(cy0) and math.isfinite(r0)):
            continue

        def _radial_residuals(params: np.ndarray, pts: np.ndarray = pts_xy) -> np.ndarray:
            return np.hypot(pts[:, 0] - params[0], pts[:, 1] - params[1]) - params[2]

        opt = optimize.least_squares(
            _radial_residuals,
            x0=np.array([cx0, cy0, r0], dtype=np.float64),
            loss="soft_l1",
            f_scale=cfg.arc_soft_l1_scale_m,
            max_nfev=80,
        )
        cx, cy, radius = float(opt.x[0]), float(opt.x[1]), abs(float(opt.x[2]))
        if radius < cfg.arc_min_radius_m or radius > cfg.arc_max_radius_m:
            continue

        radial_err = np.abs(np.hypot(pts_xy[:, 0] - cx, pts_xy[:, 1] - cy) - radius)
        inliers = radial_err <= (cfg.arc_max_p90_m * 1.5)
        if int(inliers.sum()) < cfg.min_face_voxels:
            continue
        in_err = radial_err[inliers]
        p90 = float(np.percentile(in_err, 90.0))
        if p90 > cfg.arc_max_p90_m:
            continue
        rmse = float(np.sqrt(np.mean(in_err * in_err)))

        # Compute angular span along circle via largest gap complement.
        in_xy = pts_xy[inliers]
        thetas = np.sort(np.arctan2(in_xy[:, 1] - cy, in_xy[:, 0] - cx))
        gaps = np.diff(np.append(thetas, thetas[0] + 2.0 * math.pi))
        max_gap_idx = int(np.argmax(gaps))
        sweep_rad = float(2.0 * math.pi - gaps[max_gap_idx])
        sweep_deg = math.degrees(sweep_rad)
        if sweep_deg < cfg.arc_min_turn_deg or sweep_deg > cfg.arc_max_turn_deg:
            continue

        arc_len = radius * sweep_rad
        sagitta = radius * (1.0 - math.cos(0.5 * min(sweep_rad, math.pi)))
        if arc_len < cfg.arc_min_length_m or sagitta <= cfg.arc_min_sagitta_m:
            continue

        t_start = float(thetas[(max_gap_idx + 1) % len(thetas)])
        t_end = t_start + sweep_rad
        p1 = (cx + radius * math.cos(t_start), cy + radius * math.sin(t_start))
        p2 = (cx + radius * math.cos(t_end), cy + radius * math.sin(t_end))
        arcs.append(
            CurvedBayArc(
                arc_id=len(arcs),
                p1_xy=p1,
                p2_xy=p2,
                center_xy=(cx, cy),
                radius_m=radius,
                ccw=True,
                inlier_voxel_count=int(inliers.sum()),
                fit_rmse_m=rmse,
                p90_radial_m=p90,
            )
        )
    return tuple(arcs)
