from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TypedDict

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
    build_wall_valid_tile_mask,
    evaluate_adaptive_wall_tiles,
)
from laserscanverter.preprocess.level_isolation import query_level_heights


class _RawFace(TypedDict):
    p1_xy: tuple[float, float]
    p2_xy: tuple[float, float]
    normal_xy: tuple[float, float]
    z_min_m: float
    z_max_m: float
    inlier_voxel_count: int
    fit_rmse_m: float
    semantic_wall_prob: float


class _DraftCenterline(_RawFace):
    thickness_m: float
    thickness_source: ThicknessSource
    tile_support_frac: float
    source_face_ids: tuple[int, ...]


class _TwinGroup(TypedDict):
    anchor_p1: np.ndarray
    u_vec: np.ndarray
    n_vec: np.ndarray
    side_a_s: list[tuple[float, float]]
    side_b_s: list[tuple[float, float]]
    u_min: float
    u_max: float
    source_ids: list[int]
    tile_support_frac: float
    voxel_count: int
    rmse_num: float
    sem_num: float
    w_sum: float
    z_min_m: float
    z_max_m: float


@dataclass(frozen=True)
class HysacConfig:
    """Configuration for semantic-gated HYSAC 3D twin-face and curved bay-arc fitting."""

    semantic_prob_min: float = 0.30
    angle_hist_sigma_deg: float = 2.0
    angle_peak_sep_deg: int = 12
    angle_cluster_tol_deg: float = 10.0
    corridor_cell_m: float = 0.25
    kde_bin_m: float = 0.01
    kde_sigma_m: float = 0.012
    kde_min_peak_dist_m: float = 0.06
    kde_min_height_frac: float = 0.12
    kde_min_prom_frac: float = 0.08
    kde_max_peel_passes: int = 2
    kde_peel_min_voxels: int = 200
    kde_peel_u_pad_m: float = 0.05
    kde_peel_flush_clutter_sep_m: float = 0.12
    kde_peel_max_overlap_frac: float = 0.30
    inlier_band_m: float = 0.032
    inlier_normal_cos_min: float = 0.85
    huber_delta_m: float = 0.012
    huber_iters: int = 5
    segment_gap_m: float = 0.45
    opening_bridge_prob_min: float = 0.35
    opening_bridge_max_gap_m: float = 4.5
    opening_bridge_strip_half_m: float = 0.12
    min_face_length_m: float = 0.30
    min_face_voxels: int = 25
    twin_max_angle_deg: float = 3.0
    twin_min_sep_m: float = 0.06
    twin_max_sep_m: float = 0.45
    twin_min_overlap_m: float = 0.35
    twin_min_overlap_frac: float = 0.30
    twin_thick_outer_check_m: float = 0.28
    twin_core_max_room_frac: float = 0.30
    twin_outer_min_seen_frac: float = 0.35
    twin_absorb_perp_tol_m: float = 0.04
    twin_absorb_min_overlap_m: float = 0.20
    face_dedup_perp_m: float = 0.030
    collinear_merge_perp_max_m: float = 0.04
    collinear_merge_defl_max_m: float = 0.020
    centerline_dedup_max_sep_m: float = 0.32
    centerline_dedup_min_overlap_m: float = 0.25
    centerline_merge_max_angle_deg: float = 3.8
    centerline_collinear_max_angle_deg: float = 2.0
    centerline_merge_max_perp_m: float = 0.24
    centerline_door_gap_m: float = 1.20
    centerline_merge_max_gap_m: float = 4.5
    default_interior_thickness_m: float = 0.12
    interior_probe_offsets_m: tuple[float, ...] = (0.30, 0.55, 0.80)
    ceil_rescue_top_band_m: float = 0.32
    ceil_rescue_story_overshoot_m: float = 0.15
    ceil_rescue_min_z_above_floor_m: float = 1.90
    ceil_rescue_cell_m: float = 0.10
    ceil_rescue_min_voxels_per_cell: int = 3
    ceil_rescue_min_height_m: float = 1.75
    ceil_rescue_min_length_m: float = 0.65
    ceil_rescue_max_rmse_m: float = 0.015
    ceil_rescue_min_tile_support: float = 0.55
    floating_face_floor_margin_m: float = 0.55
    floating_face_ceil_margin_m: float = 0.55
    floating_face_room_probe_m: float = 0.80
    snap_max_angle_deg: float = 1.2
    snap_max_p95_m: float = 0.020
    reveal_min_voxels: int = 40
    reveal_min_span_m: float = 0.10
    reveal_max_depth_m: float = 0.45
    reveal_max_thickness_m: float = 0.45
    reveal_crosswall_check_m: float = 0.35
    reveal_crosswall_max_ratio: float = 0.15
    reveal_p5_max_m: float = 0.14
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
class WallCenterline:
    """Consolidated wall centerline primitive ready for DCEL arrangement construction."""

    centerline_id: int
    p1_xy: tuple[float, float]
    p2_xy: tuple[float, float]
    normal_xy: tuple[float, float]
    thickness_m: float
    left_face_offset_m: float
    right_face_offset_m: float
    thickness_source: ThicknessSource
    z_min_m: float
    z_max_m: float
    tile_support_frac: float
    fit_rmse_m: float
    inlier_voxel_count: int
    semantic_wall_prob: float
    source_face_ids: tuple[int, ...]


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


def _sample_bev_prob_strip_max(
    xy: np.ndarray,
    normal: np.ndarray,
    semantic_bev: SemanticBEVBundle,
    class_indices: Sequence[int],
    strip_half_m: float,
) -> np.ndarray:
    if len(xy) == 0:
        return np.zeros(0, dtype=np.float32)
    px_m = max(float(semantic_bev.pixel_m), 1e-3)
    n_half = max(1, int(math.ceil(strip_half_m / px_m)))
    offsets = np.linspace(-strip_half_m, strip_half_m, 2 * n_half + 1, dtype=np.float64)
    n_unit = normal / max(float(np.hypot(normal[0], normal[1])), 1e-12)
    sample_xy = (xy[:, None, :] + offsets[None, :, None] * n_unit[None, None, :]).reshape(-1, 2)
    sampled = _sample_bev_prob(sample_xy, semantic_bev, class_indices)
    return np.max(sampled.reshape(len(xy), len(offsets)), axis=1)


def is_perimeter_rail_transition(
    xy: np.ndarray,
    normal: np.ndarray,
    thickness_m: float,
    semantic_bev: SemanticBEVBundle,
) -> bool:
    """Return True if one side is scanned room and the other is outside/unseen."""
    if len(xy) == 0:
        return False
    n_unit = normal / max(float(np.hypot(normal[0], normal[1])), 1e-12)
    probe_offset = max(0.30, 0.5 * thickness_m + 0.28)
    pos_xy = xy + probe_offset * n_unit[None, :]
    neg_xy = xy - probe_offset * n_unit[None, :]

    pos_i, pos_j, pos_ok = _xy_to_bev_ij(pos_xy, semantic_bev)
    neg_i, neg_j, neg_ok = _xy_to_bev_ij(neg_xy, semantic_bev)
    seen_pos = np.zeros(len(xy), dtype=bool)
    seen_neg = np.zeros(len(xy), dtype=bool)
    seen_pos[pos_ok] = semantic_bev.seen_mask[pos_i[pos_ok], pos_j[pos_ok]]
    seen_neg[neg_ok] = semantic_bev.seen_mask[neg_i[neg_ok], neg_j[neg_ok]]

    p_room_pos = np.where(seen_pos, _sample_bev_prob(pos_xy, semantic_bev, (1, 6)), 0.0)
    p_room_neg = np.where(seen_neg, _sample_bev_prob(neg_xy, semantic_bev, (1, 6)), 0.0)
    p_out_pos = _sample_bev_prob(pos_xy, semantic_bev, (0,))
    p_out_neg = _sample_bev_prob(neg_xy, semantic_bev, (0,))

    int_pos = seen_pos & (p_room_pos >= 0.35)
    int_neg = seen_neg & (p_room_neg >= 0.35)
    ext_pos = (~seen_pos) | (p_out_pos >= 0.40)
    ext_neg = (~seen_neg) | (p_out_neg >= 0.40)

    frac_pos_int = float(np.mean(int_pos & ext_neg))
    frac_neg_int = float(np.mean(int_neg & ext_pos))
    return max(frac_pos_int, frac_neg_int) >= 0.55


def _orient_normal_toward_room(
    p1: np.ndarray, p2: np.ndarray, normal: np.ndarray, semantic_bev: SemanticBEVBundle
) -> np.ndarray:
    span = max(float(np.hypot(p2[0] - p1[0], p2[1] - p1[1])), 1e-6)
    n_probe = max(5, int(math.ceil(span / 0.20)))
    ts = np.linspace(0.0, 1.0, n_probe)[:, None]
    pts_line = (1.0 - ts) * p1[None, :] + ts * p2[None, :]
    n_unit = normal / max(float(np.hypot(normal[0], normal[1])), 1e-12)

    pos_vals: list[np.ndarray] = []
    neg_vals: list[np.ndarray] = []
    for off_m in (0.15, 0.30, 0.45):
        for target_list, s_sign in ((pos_vals, 1.0), (neg_vals, -1.0)):
            q_xy = pts_line + (s_sign * off_m) * n_unit[None, :]
            qi, qj, qok = _xy_to_bev_ij(q_xy, semantic_bev)
            seen_q = np.zeros(n_probe, dtype=bool)
            seen_q[qok] = semantic_bev.seen_mask[qi[qok], qj[qok]]
            p_room = _sample_bev_prob(q_xy, semantic_bev, (1, 6, 7))
            target_list.append(np.where(seen_q, p_room, 0.0))

    pos_score = float(np.mean(np.concatenate(pos_vals)))
    neg_score = float(np.mean(np.concatenate(neg_vals)))
    if neg_score > pos_score + 0.03:
        return -n_unit
    return n_unit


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
        gap_len = u_hi - u_lo
        if gap_len > config.opening_bridge_max_gap_m:
            split_points.append(int(g_pos) + 1)
            continue
        # Bridge across real doors/windows/full_openings where strip-max p_open >= threshold.
        n_probe = max(3, int(math.ceil(gap_len / 0.10)))
        pad = min(0.05, 0.15 * gap_len)
        u_probes = np.linspace(u_lo + pad, u_hi - pad, n_probe)
        xy_probes = origin_on_line[None, :] + u_probes[:, None] * tangent[None, :]
        p_open = _sample_bev_prob_strip_max(
            xy_probes,
            normal,
            semantic_bev,
            (3, 4, 5),
            config.opening_bridge_strip_half_m,
        )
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


def _visible_gap(a: np.ndarray, b: np.ndarray, bev: SemanticBEVBundle) -> bool:
    """Require a seen strip of room pixels flanked by two structural runs."""
    mid = 0.5 * (a + b)
    i, j, ok = _xy_to_bev_ij(mid, bev)
    seen = np.zeros(len(mid), dtype=bool)
    seen[ok] = bev.seen_mask[i[ok], j[ok]]
    free = seen & (_sample_bev_prob(mid, bev, (1, 6, 7)) >= 0.65)
    for side in (a, b):
        free &= _sample_bev_prob(side, bev, (2, 3)) >= 0.5
    return bool(np.mean(free) >= 0.6)


def _is_valid_twin_pair(
    p1_i: np.ndarray,
    u_i: np.ndarray,
    n_i: np.ndarray,
    mid_j: np.ndarray,
    sep: float,
    ov_lo: float,
    ov_hi: float,
    semantic_bev: SemanticBEVBundle,
    config: HysacConfig,
) -> bool:
    """Validate candidate twin faces: reject hollow pockets and outer-unseen balcony skins."""
    overlap = ov_hi - ov_lo
    if overlap <= 1e-4:
        return False
    s_dir = n_i if float(np.dot(mid_j - p1_i, n_i)) >= 0.0 else -n_i
    n_s = max(4, int(math.ceil(overlap / 0.15)))
    u_s = np.linspace(ov_lo, ov_hi, n_s)
    xy_ov = p1_i[None, :] + u_s[:, None] * u_i[None, :]

    def _seen_frac(xy_pts: np.ndarray) -> float:
        pi, pj, pok = _xy_to_bev_ij(xy_pts, semantic_bev)
        seen_pts = np.zeros(len(xy_pts), dtype=bool)
        seen_pts[pok] = semantic_bev.seen_mask[pi[pok], pj[pok]]
        return float(np.mean(seen_pts))

    def _seen_room_frac(xy_pts: np.ndarray, thresh: float) -> float:
        pi, pj, pok = _xy_to_bev_ij(xy_pts, semantic_bev)
        seen_pts = np.zeros(len(xy_pts), dtype=bool)
        seen_pts[pok] = semantic_bev.seen_mask[pi[pok], pj[pok]]
        p_rm = _sample_bev_prob(xy_pts, semantic_bev, (1, 6, 7))
        return float(np.mean(seen_pts & (p_rm >= thresh)))

    xy_a = xy_ov - 0.25 * s_dir[None, :]
    xy_b = xy_ov + (sep + 0.25) * s_dir[None, :]
    if (
        _seen_frac(xy_a) < config.twin_outer_min_seen_frac
        or _seen_frac(xy_b) < config.twin_outer_min_seen_frac
    ):
        return False

    if sep < 0.18 and _visible_gap(xy_ov, xy_ov + sep * s_dir, semantic_bev):
        return False
    if sep >= 0.18:
        xy_mid = xy_ov + (0.5 * sep) * s_dir[None, :]
        if _seen_room_frac(xy_mid, 0.45) >= config.twin_core_max_room_frac:
            return False

    if sep > config.twin_thick_outer_check_m:
        if _seen_room_frac(xy_a, 0.30) < 0.35 or _seen_room_frac(xy_b, 0.30) < 0.35:
            return False

    return True


def _pair_twin_faces(
    raw_faces: list[_RawFace],
    semantic_bev: SemanticBEVBundle,
    config: HysacConfig,
) -> dict[int, int]:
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
            if (
                overlap >= config.twin_min_overlap_m
                or (min_len > 0.0 and overlap / min_len >= config.twin_min_overlap_frac)
            ) and _is_valid_twin_pair(
                p1_i,
                u_i,
                n_i,
                mid_j,
                sep,
                ov_lo,
                ov_hi,
                semantic_bev,
                config,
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


def _axial_circular_mean_normal(normals_xy: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    if len(normals_xy) == 0:
        return fallback
    ang2 = 2.0 * np.arctan2(normals_xy[:, 1], normals_xy[:, 0])
    mean_sin = float(np.mean(np.sin(ang2)))
    mean_cos = float(np.mean(np.cos(ang2)))
    if math.hypot(mean_sin, mean_cos) < 1e-8:
        return fallback
    mean_ang = 0.5 * math.atan2(mean_sin, mean_cos)
    return np.array([math.cos(mean_ang), math.sin(mean_ang)], dtype=np.float64)


def _merge_collinear_raw_faces(
    raw_faces: list[_RawFace],
    semantic_bev: SemanticBEVBundle,
    config: HysacConfig,
) -> list[_RawFace]:
    """Deduplicate same-plane fragments and bridge collinear gaps across semantic openings."""
    if len(raw_faces) <= 1:
        return list(raw_faces)

    cos_snap = math.cos(math.radians(config.snap_max_angle_deg))
    work: list[_RawFace] = sorted(
        raw_faces,
        key=lambda f: (
            -int(f["inlier_voxel_count"]),
            -math.hypot(
                float(f["p2_xy"][0]) - float(f["p1_xy"][0]),
                float(f["p2_xy"][1]) - float(f["p1_xy"][1]),
            ),
        ),
    )

    changed = True
    while changed and len(work) > 1:
        changed = False
        merged_pass: list[_RawFace] = []
        consumed: set[int] = set()

        for i in range(len(work)):
            if i in consumed:
                continue
            cur = work[i].copy()
            consumed.add(i)

            for j in range(i + 1, len(work)):
                if j in consumed:
                    continue
                other = work[j]
                p1_a = np.array(cur["p1_xy"], dtype=np.float64)
                p2_a = np.array(cur["p2_xy"], dtype=np.float64)
                n_a = np.array(cur["normal_xy"], dtype=np.float64)
                p1_b = np.array(other["p1_xy"], dtype=np.float64)
                p2_b = np.array(other["p2_xy"], dtype=np.float64)
                n_b = np.array(other["normal_xy"], dtype=np.float64)

                dot_n = float(np.dot(n_a, n_b))
                if abs(dot_n) < cos_snap:
                    continue

                cnt_a = max(int(cur["inlier_voxel_count"]), 1)
                cnt_b = max(int(other["inlier_voxel_count"]), 1)
                n_b_aligned = n_b if dot_n >= 0.0 else -n_b
                n_comb = cnt_a * n_a + cnt_b * n_b_aligned
                n_norm = max(float(np.hypot(n_comb[0], n_comb[1])), 1e-12)
                n_comb = n_comb / n_norm
                t_comb = np.array([-n_comb[1], n_comb[0]], dtype=np.float64)

                mid_a = 0.5 * (p1_a + p2_a)
                mid_b = 0.5 * (p1_b + p2_b)
                perp_mid = abs(float(np.dot(mid_b - mid_a, n_comb)))

                ua = (float(np.dot(p1_a, t_comb)), float(np.dot(p2_a, t_comb)))
                ub = (float(np.dot(p1_b, t_comb)), float(np.dot(p2_b, t_comb)))
                ua_lo, ua_hi = min(ua), max(ua)
                ub_lo, ub_hi = min(ub), max(ub)
                overlap = min(ua_hi, ub_hi) - max(ua_lo, ub_lo)

                if overlap > 0.0:
                    if perp_mid > config.face_dedup_perp_m:
                        continue
                else:
                    gap = -overlap
                    if perp_mid > config.collinear_merge_perp_max_m:
                        continue
                    pts_all = [p1_a, p2_a, p1_b, p2_b]
                    u_all = [float(np.dot(pt, t_comb)) for pt in pts_all]
                    q_lo = pts_all[int(np.argmin(u_all))]
                    q_hi = pts_all[int(np.argmax(u_all))]
                    chord = q_hi - q_lo
                    chord_len = float(np.hypot(chord[0], chord[1]))
                    if chord_len < 1e-6:
                        continue
                    n_chord = np.array(
                        [-chord[1] / chord_len, chord[0] / chord_len], dtype=np.float64
                    )
                    max_defl = max(abs(float(np.dot(pt - q_lo, n_chord))) for pt in pts_all)
                    if max_defl > config.collinear_merge_defl_max_m:
                        continue
                    if gap > config.segment_gap_m:
                        if gap > config.opening_bridge_max_gap_m:
                            continue
                        u_gap_lo = min(ua_hi, ub_hi)
                        u_gap_hi = max(ua_lo, ub_lo)
                        n_probe = max(3, int(math.ceil(gap / 0.10)))
                        pad = min(0.05, 0.15 * gap)
                        m_comb = (cnt_a * mid_a + cnt_b * mid_b) / float(cnt_a + cnt_b)
                        u_probes = np.linspace(u_gap_lo + pad, u_gap_hi - pad, n_probe)
                        xy_probes = (
                            m_comb[None, :]
                            + (u_probes - float(np.dot(m_comb, t_comb)))[:, None] * t_comb[None, :]
                        )
                        p_open = _sample_bev_prob_strip_max(
                            xy_probes,
                            n_comb,
                            semantic_bev,
                            (3, 4, 5),
                            config.opening_bridge_strip_half_m,
                        )
                        if float(np.mean(p_open)) < config.opening_bridge_prob_min:
                            continue

                # Merge other into cur along pooled centerline.
                m_comb = (cnt_a * mid_a + cnt_b * mid_b) / float(cnt_a + cnt_b)
                m_u = float(np.dot(m_comb, t_comb))
                u_min = min(ua_lo, ub_lo)
                u_max = max(ua_hi, ub_hi)
                new_p1 = m_comb + (u_min - m_u) * t_comb
                new_p2 = m_comb + (u_max - m_u) * t_comb
                oriented_n = _orient_normal_toward_room(new_p1, new_p2, n_comb, semantic_bev)

                len_min = max(min(ua_hi - ua_lo, ub_hi - ub_lo), 1e-6)
                new_cnt = max(cnt_a, cnt_b) if overlap > 0.5 * len_min else (cnt_a + cnt_b)
                w_tot = float(cnt_a + cnt_b)
                rmse_a = float(cur["fit_rmse_m"])
                rmse_b = float(other["fit_rmse_m"])
                p_a = float(cur["semantic_wall_prob"])
                p_b = float(other["semantic_wall_prob"])

                cur = {
                    "p1_xy": (float(new_p1[0]), float(new_p1[1])),
                    "p2_xy": (float(new_p2[0]), float(new_p2[1])),
                    "normal_xy": (float(oriented_n[0]), float(oriented_n[1])),
                    "z_min_m": min(float(cur["z_min_m"]), float(other["z_min_m"])),
                    "z_max_m": max(float(cur["z_max_m"]), float(other["z_max_m"])),
                    "inlier_voxel_count": new_cnt,
                    "fit_rmse_m": (cnt_a * rmse_a + cnt_b * rmse_b) / w_tot,
                    "semantic_wall_prob": (cnt_a * p_a + cnt_b * p_b) / w_tot,
                }
                consumed.add(j)
                changed = True

            merged_pass.append(cur)
        work = merged_pass

    return work


def extract_hysac_wall_faces(
    voxel_field: VoxelField,
    semantic_bev: SemanticBEVBundle,
    envelope: LevelEnvelope,
    *,
    config: HysacConfig | None = None,
    density_config: DensityGateConfig | None = None,
    trace: dict[str, np.ndarray] | None = None,
) -> tuple[WallFaceCandidate, ...]:
    """Extract semantic-gated 3D twin wall faces via bimodal 1D HYSAC + Huber IRLS."""
    if semantic_bev.level_id != envelope.level_id:
        raise ValueError(
            f"Level mismatch: semantic_bev.level_id={semantic_bev.level_id} "
            f"!= envelope.level_id={envelope.level_id}"
        )
    cfg = config if config is not None else HysacConfig()
    d_cfg = density_config if density_config is not None else DensityGateConfig()

    if trace is not None:
        for stage in ("vertical", "semantic_gate", "after_rescue"):
            trace[stage] = np.zeros(semantic_bev.sem.shape, dtype=np.uint32)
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
    cand_xy = cand_xy[ok_bev]
    i_bev = i_bev[ok_bev]
    j_bev = j_bev[ok_bev]
    # Semantic wall + opening probability P_struct = 3x3 max-pooled prob[2..5] (+/- 2 cm tolerance).
    p_struct_2d = (
        semantic_bev.prob[2] + semantic_bev.prob[3] + semantic_bev.prob[4] + semantic_bev.prob[5]
    )
    p_struct_pooled = ndimage.maximum_filter(p_struct_2d, size=3)
    p_struct = p_struct_pooled[i_bev, j_bev]
    sem_ok = p_struct >= cfg.semantic_prob_min
    if trace is not None:
        np.add.at(trace["vertical"], (i_bev, j_bev), 1)
        np.add.at(trace["semantic_gate"], (i_bev[sem_ok], j_bev[sem_ok]), 1)

    # Rescue floor-to-ceiling structural vertical planar walls mislabeled as interior clutter/MEP.
    zf_v, zc_v, in_hf = query_level_heights(envelope, cand_xy)
    cand_z = xyz[cand_idx, 2]
    z_ceil_med = float(envelope.z_ceil_median_m)
    z_floor_med = float(envelope.z_floor_median_m)
    top_local = (
        in_hf
        & np.isfinite(zf_v)
        & np.isfinite(zc_v)
        & (cand_z >= zc_v - cfg.ceil_rescue_top_band_m)
        & (cand_z <= zc_v - 0.02)
        & (cand_z >= zf_v + cfg.ceil_rescue_min_z_above_floor_m)
    )
    top_story = (
        in_hf
        & np.isfinite(zf_v)
        & (cand_z >= z_ceil_med - cfg.ceil_rescue_top_band_m)
        & (cand_z <= z_ceil_med + cfg.ceil_rescue_story_overshoot_m)
        & (cand_z >= np.maximum(zf_v, z_floor_med) + cfg.ceil_rescue_min_z_above_floor_m)
    )
    top_band = top_local | top_story
    if np.any(top_band):
        ox_hf, oy_hf = envelope.hf_origin_xy
        r_cell = max(float(cfg.ceil_rescue_cell_m), 1e-3)
        col_all = np.floor((cand_xy[:, 0] - ox_hf) / r_cell).astype(np.int32)
        row_all = np.floor((cand_xy[:, 1] - oy_hf) / r_cell).astype(np.int32)
        r_off = int(row_all.min())
        c_off = int(col_all.min())
        r_loc = row_all - r_off
        c_loc = col_all - c_off
        top_counts = np.zeros((int(r_loc.max()) + 1, int(c_loc.max()) + 1), dtype=np.int32)
        np.add.at(top_counts, (r_loc[top_band], c_loc[top_band]), 1)
        top_cells = top_counts >= cfg.ceil_rescue_min_voxels_per_cell
        top_dil = ndimage.binary_dilation(
            top_cells, structure=np.ones((3, 3), dtype=bool), iterations=1
        )
        p_out_bev = semantic_bev.prob[0, i_bev, j_bev]
        z_hi_resc = np.where(np.isfinite(zc_v), np.maximum(zc_v, z_ceil_med), z_ceil_med)
        rescued_mask = (
            top_dil[r_loc, c_loc]
            & in_hf
            & np.isfinite(zf_v)
            & np.isfinite(zc_v)
            & (cand_z >= zf_v + 0.05)
            & (cand_z <= z_hi_resc + cfg.ceil_rescue_story_overshoot_m)
            & (p_out_bev < 0.50)
        )
        sem_ok = sem_ok | rescued_mask

    if trace is not None:
        np.add.at(trace["after_rescue"], (i_bev[sem_ok], j_bev[sem_ok]), 1)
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
    smooth_hist: np.ndarray = ndimage.gaussian_filter1d(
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

    raw_faces: list[_RawFace] = []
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

            # 3. Local axial normal + residual KDE peel recovers stepped disjoint-span walls.
            n_loc = _axial_circular_mean_normal(comp_n, n_ref)
            t_loc = np.array([-n_loc[1], n_loc[0]], dtype=np.float64)
            offsets_all = comp_xy @ n_loc
            explained = np.zeros(len(comp_xy), dtype=bool)
            pass0_spans: list[tuple[float, float, float]] = []
            for peel_pass in range(max(1, cfg.kde_max_peel_passes)):
                min_req = (
                    cfg.min_face_voxels
                    if peel_pass == 0
                    else max(cfg.min_face_voxels, cfg.kde_peel_min_voxels)
                )
                rem_idx = np.flatnonzero(~explained)
                if rem_idx.size < min_req:
                    break
                r_xy = comp_xy[rem_idx]
                r_z = comp_z[rem_idx]
                r_n = comp_n[rem_idx]
                r_p = comp_p[rem_idx]
                offsets = offsets_all[rem_idx]

                s_min = float(offsets.min()) - 0.05
                s_max = float(offsets.max()) + 0.05
                n_bins = max(5, int(math.ceil((s_max - s_min) / cfg.kde_bin_m)))
                s_hist, _ = np.histogram(offsets, bins=n_bins, range=(s_min, s_max))
                sigma_bins = cfg.kde_sigma_m / cfg.kde_bin_m
                s_kde: np.ndarray = ndimage.gaussian_filter1d(
                    s_hist.astype(np.float64), sigma=sigma_bins
                )
                kde_max = float(s_kde.max())
                if kde_max <= 0.0:
                    break

                min_dist_bins = max(1, int(round(cfg.kde_min_peak_dist_m / cfg.kde_bin_m)))
                s_peaks, _ = signal.find_peaks(
                    s_kde,
                    distance=min_dist_bins,
                    height=kde_max * cfg.kde_min_height_frac,
                    prominence=kde_max * cfg.kde_min_prom_frac,
                )
                if len(s_peaks) == 0:
                    s_peaks = np.array([int(np.argmax(s_kde))], dtype=np.int64)

                found_any = False
                for pk_bin in s_peaks:
                    s_center = s_min + (float(pk_bin) + 0.5) * cfg.kde_bin_m
                    inlier_mask = (np.abs(offsets - s_center) <= cfg.inlier_band_m) & (
                        np.abs(r_n @ n_loc) >= cfg.inlier_normal_cos_min
                    )
                    if int(inlier_mask.sum()) < min_req:
                        continue
                    in_xy = r_xy[inlier_mask]
                    in_z = r_z[inlier_mask]
                    in_p = r_p[inlier_mask]

                    # 4. Huber IRLS 2D line refinement + post-Huber corridor inlier re-gathering.
                    fit_n, fit_d, fit_rmse, _ = _huber_irls_line_2d(
                        in_xy, delta_m=cfg.huber_delta_m, n_iters=cfg.huber_iters
                    )
                    regather_mask = (np.abs(r_xy @ fit_n + fit_d) <= cfg.inlier_band_m) & (
                        np.abs(r_n @ fit_n) >= cfg.inlier_normal_cos_min
                    )
                    if (
                        int(regather_mask.sum()) > int(inlier_mask.sum())
                        and int(regather_mask.sum()) >= min_req
                    ):
                        in_xy = r_xy[regather_mask]
                        in_z = r_z[regather_mask]
                        in_p = r_p[regather_mask]
                        fit_n, fit_d, fit_rmse, _ = _huber_irls_line_2d(
                            in_xy, delta_m=cfg.huber_delta_m, n_iters=cfg.huber_iters
                        )

                    ref_ok = np.abs(in_xy @ fit_n + fit_d) <= cfg.inlier_band_m
                    if int(ref_ok.sum()) < min_req:
                        continue
                    in_xy = in_xy[ref_ok]
                    in_z = in_z[ref_ok]
                    in_p = in_p[ref_ok]

                    splits = _split_face_along_tangent(in_xy, in_z, fit_n, fit_d, semantic_bev, cfg)
                    t_fit = np.array([-fit_n[1], fit_n[0]], dtype=np.float64)
                    d_all = np.abs(comp_xy @ fit_n + fit_d)
                    u_all = comp_xy @ t_fit
                    for p1, p2, seg_idx, z_lo, z_hi in splits:
                        seg_s = float(np.dot(0.5 * (p1 + p2), n_loc))
                        seg_u1 = float(np.dot(p1, t_loc))
                        seg_u2 = float(np.dot(p2, t_loc))
                        seg_u_lo, seg_u_hi = min(seg_u1, seg_u2), max(seg_u1, seg_u2)
                        seg_len = max(seg_u_hi - seg_u_lo, 1e-6)
                        if peel_pass > 0:
                            if len(seg_idx) < min_req:
                                continue
                            is_flush_clutter = any(
                                abs(seg_s - p_s) <= cfg.kde_peel_flush_clutter_sep_m
                                and max(0.0, min(seg_u_hi, p_u_hi) - max(seg_u_lo, p_u_lo))
                                / seg_len
                                > cfg.kde_peel_max_overlap_frac
                                for p_s, p_u_lo, p_u_hi in pass0_spans
                            )
                            if is_flush_clutter:
                                continue
                        else:
                            pass0_spans.append((seg_s, seg_u_lo, seg_u_hi))

                        found_any = True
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
                        u_lo = min(float(np.dot(p1, t_fit)), float(np.dot(p2, t_fit)))
                        u_hi = max(float(np.dot(p1, t_fit)), float(np.dot(p2, t_fit)))
                        explained |= (
                            (d_all <= cfg.kde_min_peak_dist_m)
                            & (u_all >= u_lo - cfg.kde_peel_u_pad_m)
                            & (u_all <= u_hi + cfg.kde_peel_u_pad_m)
                        )
                if not found_any:
                    break

    if not raw_faces:
        return ()

    raw_faces = _merge_collinear_raw_faces(raw_faces, semantic_bev, cfg)
    if not raw_faces:
        return ()

    # Score tile_support_frac directly from VoxelField.counts over valid slab & solid columns.
    specs = [
        WallPlaneSpec(
            wall_id=idx,
            p1_xy=f["p1_xy"],
            p2_xy=f["p2_xy"],
            normal_xy=f["normal_xy"],
            band_half_m=0.05,
        )
        for idx, f in enumerate(raw_faces)
    ]
    z_lo_bound, z_hi_bound = envelope.z_bounds_m
    tile_acc = StreamingWallTileAccumulator(
        specs,
        z_min_m=z_lo_bound,
        z_max_m=z_hi_bound,
        config=d_cfg,
    )
    tile_acc.accumulate_voxel_field(voxel_field)

    valid_masks: list[np.ndarray] = []
    occ_counts: list[np.ndarray] = []
    for idx in range(len(raw_faces)):
        g = tile_acc.wall_grid(idx)
        vmask = build_wall_valid_tile_mask(
            specs[idx],
            z_lo_bound,
            g.shape[0],
            g.shape[1],
            envelope,
            semantic_bev,
            config=d_cfg,
        )
        valid_masks.append(vmask)
        occ = g[vmask & (g >= d_cfg.n_min)]
        if occ.size > 0:
            occ_counts.append(occ)
    global_med = float(np.median(np.concatenate(occ_counts))) if occ_counts else float(d_cfg.n_min)

    raw_supports: list[float] = []
    for idx in range(len(raw_faces)):
        _, support_frac = evaluate_adaptive_wall_tiles(
            tile_acc.wall_grid(idx),
            global_med,
            config=d_cfg,
            valid_tile_mask=valid_masks[idx],
        )
        raw_supports.append(support_frac)

    kept_raw_faces: list[_RawFace] = []
    kept_supports: list[float] = []
    for idx, f in enumerate(raw_faces):
        support_frac = raw_supports[idx]
        p1_f = np.array(f["p1_xy"], dtype=np.float64)
        p2_f = np.array(f["p2_xy"], dtype=np.float64)
        z_min_f = float(f["z_min_m"])
        z_max_f = float(f["z_max_m"])
        n_f = np.array(f["normal_xy"], dtype=np.float64)
        n_f_norm = max(float(np.hypot(n_f[0], n_f[1])), 1e-12)
        n_f = n_f / n_f_norm
        mid_pt = 0.5 * (p1_f + p2_f)
        ref_off = max(cfg.floating_face_room_probe_m, 1.5 * float(envelope.hf_cell_m))
        probe_xy = np.vstack((mid_pt, mid_pt + ref_off * n_f, mid_pt - ref_off * n_f))
        zf_f, zc_f, ok_f = query_level_heights(envelope, probe_xy)
        fin_zf = zf_f[ok_f & np.isfinite(zf_f)]
        fin_zc = zc_f[ok_f & np.isfinite(zc_f)]
        local_z_floor = (
            float(np.min(fin_zf)) if fin_zf.size > 0 else float(envelope.z_floor_median_m)
        )
        local_z_ceil = float(np.max(fin_zc)) if fin_zc.size > 0 else float(envelope.z_ceil_median_m)
        if (
            z_min_f > local_z_floor + cfg.floating_face_floor_margin_m
            and z_max_f < local_z_ceil - cfg.floating_face_ceil_margin_m
        ):
            continue
        if float(f["semantic_wall_prob"]) < cfg.semantic_prob_min:
            span_f = float(np.hypot(*(p2_f - p1_f)))
            ts_q = np.linspace(0.0, 1.0, 5)[:, None]
            q_xy = (1.0 - ts_q) * p1_f[None, :] + ts_q * p2_f[None, :]
            _, q_zc, q_in = query_level_heights(envelope, q_xy)
            fin_zc = q_zc[q_in & np.isfinite(q_zc)]
            local_ceil_q = float(np.median(fin_zc)) if fin_zc.size > 0 else local_z_ceil
            ceil_ref = min(local_ceil_q, float(envelope.z_ceil_median_m))
            if not (
                span_f >= cfg.ceil_rescue_min_length_m
                and (z_max_f - z_min_f) >= cfg.ceil_rescue_min_height_m
                and z_max_f >= ceil_ref - cfg.ceil_rescue_top_band_m
                and float(f["fit_rmse_m"]) <= cfg.ceil_rescue_max_rmse_m
                and support_frac >= cfg.ceil_rescue_min_tile_support
            ):
                continue
        kept_raw_faces.append(f)
        kept_supports.append(support_frac)

    if not kept_raw_faces:
        return ()

    paired_map = _pair_twin_faces(kept_raw_faces, semantic_bev, cfg)
    candidates: list[WallFaceCandidate] = []
    for idx, f in enumerate(kept_raw_faces):
        candidates.append(
            WallFaceCandidate(
                face_id=idx,
                p1_xy=f["p1_xy"],
                p2_xy=f["p2_xy"],
                normal_xy=f["normal_xy"],
                z_min_m=float(f["z_min_m"]),
                z_max_m=float(f["z_max_m"]),
                inlier_voxel_count=int(f["inlier_voxel_count"]),
                fit_rmse_m=float(f["fit_rmse_m"]),
                tile_support_frac=kept_supports[idx],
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
    sub_idx_z = np.flatnonzero(in_z)
    rel_z = xyz[sub_idx_z, :2] - p1[None, :]
    u_z = rel_z @ u_vec
    u_in_z = (u_z >= 0.0) & (u_z <= length)
    if not np.any(u_in_z):
        return None
    sub_idx_u = sub_idx_z[u_in_z]
    d_perp_u = rel_z[u_in_z] @ n_in
    u_pts_u = u_z[u_in_z]

    # Restrict to opening u-columns (with 0.12 m jamb margin) and perpendicular reveal normals.
    step_u = length / max(n_steps - 1, 1)
    u_bin = np.clip(np.rint(u_pts_u / max(step_u, 1e-6)).astype(np.int32), 0, n_steps - 1)
    open_dilated = ndimage.binary_dilation(open_u, iterations=3)
    in_open = open_dilated[u_bin]
    if not np.any(in_open):
        return None

    sub_idx_o = sub_idx_u[in_open]
    d_perp_o = d_perp_u[in_open]

    behind = (d_perp_o <= -cfg.reveal_min_depth_m) & (d_perp_o >= -cfg.reveal_max_depth_m)
    if not np.any(behind):
        return None
    vox_n_rev = voxel_field.normals[sub_idx_o[behind]].astype(np.float64)
    perp_mask = np.abs(vox_n_rev[:, 0] * n_in[0] + vox_n_rev[:, 1] * n_in[1]) <= 0.30
    if int(perp_mask.sum()) < cfg.reveal_min_voxels:
        return None

    rev_depths = (-d_perp_o[behind])[perp_mask]
    p5 = float(np.percentile(rev_depths, 5.0))
    p95 = float(np.percentile(rev_depths, 95.0))
    if p5 > cfg.reveal_p5_max_m:
        return None
    if (p95 - p5) < cfg.reveal_min_span_m:
        return None

    deep_behind = (d_perp_o < -cfg.reveal_max_depth_m) & (
        d_perp_o >= -(cfg.reveal_max_depth_m + cfg.reveal_crosswall_check_m)
    )
    deep_perp_count = 0
    if np.any(deep_behind):
        vox_n_deep = voxel_field.normals[sub_idx_o[deep_behind]].astype(np.float64)
        deep_perp_count = int(
            (np.abs(vox_n_deep[:, 0] * n_in[0] + vox_n_deep[:, 1] * n_in[1]) <= 0.30).sum()
        )
    if deep_perp_count > cfg.reveal_crosswall_max_ratio * len(rev_depths):
        return None

    thickness = min(p95 + cfg.reveal_outer_setback_m, cfg.reveal_max_thickness_m)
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
        arc_p1 = (cx + radius * math.cos(t_start), cy + radius * math.sin(t_start))
        arc_p2 = (cx + radius * math.cos(t_end), cy + radius * math.sin(t_end))
        arcs.append(
            CurvedBayArc(
                arc_id=len(arcs),
                p1_xy=arc_p1,
                p2_xy=arc_p2,
                center_xy=(cx, cy),
                radius_m=radius,
                ccw=True,
                inlier_voxel_count=int(inliers.sum()),
                fit_rmse_m=rmse,
                p90_radial_m=p90,
            )
        )
    return tuple(arcs)


def _face_span(face: WallFaceCandidate) -> float:
    return math.hypot(face.p2_xy[0] - face.p1_xy[0], face.p2_xy[1] - face.p1_xy[1])


def _thickness_consensus(values: Sequence[float]) -> float | None:
    """Quartiles underestimate disagreement for two or three independent votes."""
    if len(values) < 2:
        return None
    spread = np.ptp(values) if len(values) < 4 else np.ptp(np.percentile(values, [25, 75]))
    return float(np.median(values)) if spread <= 0.060 + 1e-9 else None


def consolidate_wall_centerlines(
    faces: Sequence[WallFaceCandidate],
    voxel_field: VoxelField | None,
    semantic_bev: SemanticBEVBundle,
    *,
    config: HysacConfig | None = None,
    default_exterior_thickness_m: float = 0.35,
    default_interior_thickness_m: float = 0.12,
) -> tuple[WallCenterline, ...]:
    """Consolidate twin-paired (1-to-many) and single-sided faces into wall centerlines."""
    if not faces:
        return ()

    cfg = config if config is not None else HysacConfig()
    cos_twin = math.cos(math.radians(cfg.twin_max_angle_deg))
    face_by_id = {f.face_id: f for f in faces}
    ordered_faces = sorted(faces, key=lambda f: (-_face_span(f), -f.inlier_voxel_count, f.face_id))

    used_ids: set[int] = set()
    primary_pairs: list[tuple[WallFaceCandidate, WallFaceCandidate]] = []

    # 1a. Collect pre-paired primary twins (longer face leads as anchor).
    for face in ordered_faces:
        if face.face_id in used_ids or face.paired_face_id is None:
            continue
        partner = face_by_id.get(face.paired_face_id)
        if partner is None or partner.face_id == face.face_id or partner.face_id in used_ids:
            continue
        used_ids.add(face.face_id)
        used_ids.add(partner.face_id)
        if _face_span(partner) > _face_span(face):
            primary_pairs.append((partner, face))
        else:
            primary_pairs.append((face, partner))

    # 1b. Fallback 1-to-1 greedy pairing for unpaired candidates lacking paired_face_id links.
    remaining = [f for f in ordered_faces if f.face_id not in used_ids]
    fallback_candidates: list[tuple[float, WallFaceCandidate, WallFaceCandidate]] = []
    # Face normals can point into a visible slot. Place each solid away from it.
    gap_normals: dict[int, list[np.ndarray]] = defaultdict(list)
    protected_pairs: set[tuple[int, int]] = set()
    for i in range(len(remaining)):
        fi = remaining[i]
        p1_i = np.array(fi.p1_xy, dtype=np.float64)
        p2_i = np.array(fi.p2_xy, dtype=np.float64)
        n_i = np.array(fi.normal_xy, dtype=np.float64)
        len_i = max(_face_span(fi), 1e-6)
        u_i = (p2_i - p1_i) / len_i
        for j in range(i + 1, len(remaining)):
            fj = remaining[j]
            n_j = np.array(fj.normal_xy, dtype=np.float64)
            if abs(float(np.dot(n_i, n_j))) < cos_twin:
                continue
            p1_j = np.array(fj.p1_xy, dtype=np.float64)
            p2_j = np.array(fj.p2_xy, dtype=np.float64)
            mid_j = 0.5 * (p1_j + p2_j)
            sep = abs(float(np.dot(mid_j - p1_i, n_i)))
            if sep < cfg.twin_min_sep_m or sep > cfg.twin_max_sep_m:
                continue
            u_j1 = float(np.dot(p1_j - p1_i, u_i))
            u_j2 = float(np.dot(p2_j - p1_i, u_i))
            ov_lo = max(0.0, min(u_j1, u_j2))
            ov_hi = min(len_i, max(u_j1, u_j2))
            ov = ov_hi - ov_lo
            if ov >= cfg.centerline_dedup_min_overlap_m:
                stations = np.linspace(ov_lo, ov_hi, 12)
                side_i = p1_i + stations[:, None] * u_i
                toward = n_i if (mid_j - p1_i) @ n_i >= 0 else -n_i
                if _visible_gap(side_i, side_i + sep * toward, semantic_bev):
                    gap_normals[fi.face_id].append(toward)
                    gap_normals[fj.face_id].append(-toward)
                    protected_pairs.add((fi.face_id, fj.face_id))
                    protected_pairs.add((fj.face_id, fi.face_id))
                    continue
            min_len = min(len_i, max(_face_span(fj), 1e-6))
            if (
                ov >= cfg.twin_min_overlap_m
                or (min_len > 0.0 and ov / min_len >= cfg.twin_min_overlap_frac)
            ) and _is_valid_twin_pair(
                p1_i,
                u_i,
                n_i,
                mid_j,
                sep,
                ov_lo,
                ov_hi,
                semantic_bev,
                cfg,
            ):
                fallback_candidates.append((sep - 0.05 * ov, fi, fj))
    fallback_candidates.sort(key=lambda entry: entry[0])
    for _, fi, fj in fallback_candidates:
        if fi.face_id in used_ids or fj.face_id in used_ids:
            continue
        used_ids.add(fi.face_id)
        used_ids.add(fj.face_id)
        if _face_span(fj) > _face_span(fi):
            primary_pairs.append((fj, fi))
        else:
            primary_pairs.append((fi, fj))

    # Build twin groups and perform 1-to-many twin absorption of remaining co-planar faces.
    twin_groups: list[_TwinGroup] = []
    for anchor, partner in primary_pairs:
        p1_a = np.array(anchor.p1_xy, dtype=np.float64)
        p2_a = np.array(anchor.p2_xy, dtype=np.float64)
        n_a = np.array(anchor.normal_xy, dtype=np.float64)
        n_a = n_a / max(float(np.hypot(n_a[0], n_a[1])), 1e-12)
        len_a = max(_face_span(anchor), 1e-6)
        u_a = (p2_a - p1_a) / len_a

        q1 = np.array(partner.p1_xy, dtype=np.float64)
        q2 = np.array(partner.p2_xy, dtype=np.float64)
        signed_sep = float(np.dot(0.5 * (q1 + q2) - p1_a, n_a))
        uq1 = float(np.dot(q1 - p1_a, u_a))
        uq2 = float(np.dot(q2 - p1_a, u_a))
        wa = float(max(anchor.inlier_voxel_count, 1))
        wb = float(max(partner.inlier_voxel_count, 1))

        twin_groups.append(
            {
                "anchor_p1": p1_a,
                "u_vec": u_a,
                "n_vec": n_a,
                "side_a_s": [(0.0, max(len_a, 1e-3))],
                "side_b_s": [(signed_sep, max(_face_span(partner), 1e-3))],
                "u_min": min(0.0, len_a, uq1, uq2),
                "u_max": max(0.0, len_a, uq1, uq2),
                "source_ids": [anchor.face_id, partner.face_id],
                "tile_support_frac": max(anchor.tile_support_frac, partner.tile_support_frac),
                "voxel_count": anchor.inlier_voxel_count + partner.inlier_voxel_count,
                "rmse_num": anchor.fit_rmse_m * wa + partner.fit_rmse_m * wb,
                "sem_num": anchor.semantic_wall_prob * wa + partner.semantic_wall_prob * wb,
                "w_sum": wa + wb,
                "z_min_m": min(anchor.z_min_m, partner.z_min_m),
                "z_max_m": max(anchor.z_max_m, partner.z_max_m),
            }
        )

    absorbed = True
    while absorbed and twin_groups:
        absorbed = False
        for cand in ordered_faces:
            if cand.face_id in used_ids:
                continue
            p1_c = np.array(cand.p1_xy, dtype=np.float64)
            p2_c = np.array(cand.p2_xy, dtype=np.float64)
            n_c = np.array(cand.normal_xy, dtype=np.float64)
            mid_c = 0.5 * (p1_c + p2_c)

            best_group_idx = -1
            best_score = float("inf")
            best_side = "a"
            best_uc1 = 0.0
            best_uc2 = 0.0
            best_sc = 0.0

            for g_idx, group in enumerate(twin_groups):
                g_n = group["n_vec"]
                if abs(float(np.dot(n_c, g_n))) < cos_twin:
                    continue
                g_p1 = group["anchor_p1"]
                g_u = group["u_vec"]
                side_a = group["side_a_s"]
                side_b = group["side_b_s"]
                s_a = sum(s * w for s, w in side_a) / max(sum(w for _, w in side_a), 1e-6)
                s_b = sum(s * w for s, w in side_b) / max(sum(w for _, w in side_b), 1e-6)
                s_c = float(np.dot(mid_c - g_p1, g_n))
                err_a = abs(s_c - s_a)
                err_b = abs(s_c - s_b)
                side_err = min(err_a, err_b)
                if side_err > cfg.twin_absorb_perp_tol_m:
                    continue

                uc_a = float(np.dot(p1_c - g_p1, g_u))
                uc_b = float(np.dot(p2_c - g_p1, g_u))
                uc_lo, uc_hi = min(uc_a, uc_b), max(uc_a, uc_b)
                g_umin = float(group["u_min"])
                g_umax = float(group["u_max"])
                ov = min(g_umax, uc_hi) - max(g_umin, uc_lo)
                gap = max(0.0, -ov)

                can_absorb = ov >= cfg.twin_absorb_min_overlap_m
                if not can_absorb and 0.0 <= gap <= cfg.opening_bridge_max_gap_m:
                    if gap <= cfg.segment_gap_m:
                        can_absorb = True
                    else:
                        u_gap_lo = min(g_umax, uc_hi)
                        u_gap_hi = max(g_umin, uc_lo)
                        s_plane = s_a if err_a <= err_b else s_b
                        n_probe = max(3, int(math.ceil(gap / 0.10)))
                        pad = min(0.05, 0.15 * gap)
                        u_probes = np.linspace(u_gap_lo + pad, u_gap_hi - pad, n_probe)
                        xy_probes = (
                            g_p1[None, :]
                            + u_probes[:, None] * g_u[None, :]
                            + s_plane * g_n[None, :]
                        )
                        p_open = _sample_bev_prob_strip_max(
                            xy_probes,
                            g_n,
                            semantic_bev,
                            (3, 4, 5),
                            cfg.opening_bridge_strip_half_m,
                        )
                        can_absorb = float(np.mean(p_open)) >= cfg.opening_bridge_prob_min

                if not can_absorb:
                    continue
                match_score = side_err - 0.02 * max(ov, 0.0)
                if match_score < best_score:
                    best_score = match_score
                    best_group_idx = g_idx
                    best_side = "a" if err_a <= err_b else "b"
                    best_uc1 = uc_lo
                    best_uc2 = uc_hi
                    best_sc = s_c

            if best_group_idx >= 0:
                used_ids.add(cand.face_id)
                group = twin_groups[best_group_idx]
                c_span = max(_face_span(cand), 1e-3)
                side_list = group["side_a_s"] if best_side == "a" else group["side_b_s"]
                side_list.append((best_sc, c_span))
                group["u_min"] = min(float(group["u_min"]), best_uc1)
                group["u_max"] = max(float(group["u_max"]), best_uc2)
                group["source_ids"].append(cand.face_id)
                group["tile_support_frac"] = max(
                    float(group["tile_support_frac"]),
                    cand.tile_support_frac,
                )
                group["voxel_count"] = int(group["voxel_count"]) + cand.inlier_voxel_count
                wc = float(max(cand.inlier_voxel_count, 1))
                group["rmse_num"] = float(group["rmse_num"]) + cand.fit_rmse_m * wc
                group["sem_num"] = float(group["sem_num"]) + cand.semantic_wall_prob * wc
                group["w_sum"] = float(group["w_sum"]) + wc
                group["z_min_m"] = min(float(group["z_min_m"]), cand.z_min_m)
                group["z_max_m"] = max(float(group["z_max_m"]), cand.z_max_m)
                absorbed = True

    draft_centerlines: list[_DraftCenterline] = []
    for group in twin_groups:
        g_p1 = group["anchor_p1"]
        g_u = group["u_vec"]
        g_n = group["n_vec"]
        side_a = group["side_a_s"]
        side_b = group["side_b_s"]
        s_a = sum(s * w for s, w in side_a) / max(sum(w for _, w in side_a), 1e-6)
        s_b = sum(s * w for s, w in side_b) / max(sum(w for _, w in side_b), 1e-6)
        thickness = max(abs(s_b - s_a), cfg.twin_min_sep_m)
        shift = 0.5 * (s_a + s_b) * g_n
        c1 = g_p1 + float(group["u_min"]) * g_u + shift
        c2 = g_p1 + float(group["u_max"]) * g_u + shift
        span = c2 - c1
        span_len = max(float(np.hypot(span[0], span[1])), 1e-6)
        u_dir = span / span_len
        n_left = np.array([-u_dir[1], u_dir[0]], dtype=np.float64)
        w_sum = max(float(group["w_sum"]), 1.0)
        draft_centerlines.append(
            {
                "p1_xy": (float(c1[0]), float(c1[1])),
                "p2_xy": (float(c2[0]), float(c2[1])),
                "normal_xy": (float(n_left[0]), float(n_left[1])),
                "thickness_m": thickness,
                "thickness_source": "twin_face_measured",
                "z_min_m": float(group["z_min_m"]),
                "z_max_m": float(group["z_max_m"]),
                "tile_support_frac": float(group["tile_support_frac"]),
                "fit_rmse_m": float(group["rmse_num"]) / w_sum,
                "inlier_voxel_count": int(group["voxel_count"]),
                "semantic_wall_prob": float(group["sem_num"]) / w_sum,
                "source_face_ids": tuple(sorted(set(group["source_ids"]))),
            }
        )

    # 2. Single-sided unpaired faces: separate unpaired interior partitions from perimeter reveals.
    unpaired_faces = [f for f in ordered_faces if f.face_id not in used_ids]
    unpaired_records: list[
        tuple[WallFaceCandidate, bool, tuple[float, ThicknessSource] | None]
    ] = []
    reveal_thicknesses: list[float] = []
    bev_px_m = max(float(semantic_bev.pixel_m), 0.04)
    for face in unpaired_faces:
        p1_f = np.array(face.p1_xy, dtype=np.float64)
        p2_f = np.array(face.p2_xy, dtype=np.float64)
        n_face = np.array(face.normal_xy, dtype=np.float64)
        n_face = n_face / max(float(np.hypot(n_face[0], n_face[1])), 1e-12)
        span_f = max(float(np.hypot(p2_f[0] - p1_f[0], p2_f[1] - p1_f[1])), 1e-6)
        n_probe = max(4, int(math.ceil(span_f / bev_px_m)))
        t_vals = np.linspace(0.0, 1.0, n_probe)[:, None]
        base_xy = (1.0 - t_vals) * p1_f[None, :] + t_vals * p2_f[None, :]
        is_unpaired_interior = False
        for probe_off in cfg.interior_probe_offsets_m:
            probe_xy = base_xy - probe_off * n_face[None, :]
            pi, pj, pok = _xy_to_bev_ij(probe_xy, semantic_bev)
            seen_arr = np.zeros(n_probe, dtype=bool)
            seen_arr[pok] = semantic_bev.seen_mask[pi[pok], pj[pok]]
            seen_behind = float(np.mean(seen_arr))
            room_probs = _sample_bev_prob(probe_xy, semantic_bev, (1, 6, 7))
            room_behind = float(np.mean(np.where(seen_arr, room_probs, 0.0)))
            if seen_behind >= 0.45 and room_behind >= 0.40:
                is_unpaired_interior = True
                break

        est: tuple[float, ThicknessSource] | None = None
        if not is_unpaired_interior and voxel_field is not None:
            est = estimate_exterior_reveal_thickness(
                face,
                voxel_field,
                semantic_bev,
                config=cfg,
            )
            if est is not None:
                reveal_thicknesses.append(est[0])
        unpaired_records.append((face, is_unpaired_interior, est))

    consensus_t = _thickness_consensus(reveal_thicknesses)
    if consensus_t is not None and not 0.20 <= consensus_t <= cfg.reveal_max_thickness_m:
        consensus_t = None

    def _local_reveal(face: WallFaceCandidate) -> float | None:
        """Transfer measured reveal depth along the same observed facade plane only."""
        if face.fit_rmse_m > 0.015 or face.tile_support_frac < 0.50:
            return None
        p = np.asarray(face.p1_xy)
        direction = np.subtract(face.p2_xy, p)
        length = float(np.linalg.norm(direction))
        if length < 0.30:
            return None
        u = direction / length
        n = np.asarray(face.normal_xy)
        n = n / max(float(np.linalg.norm(n)), 1e-12)
        values = []
        for other, interior, measurement in unpaired_records:
            if (
                other.face_id == face.face_id
                or interior
                or measurement is None
                or measurement[0] < 0.20
                or other.fit_rmse_m > 0.015
                or other.tile_support_frac < 0.50
            ):
                continue
            other_n = np.asarray(other.normal_xy)
            other_n = other_n / max(float(np.linalg.norm(other_n)), 1e-12)
            if float(n @ other_n) < math.cos(math.radians(cfg.snap_max_angle_deg)):
                continue
            q = np.asarray((other.p1_xy, other.p2_xy)) - p
            if np.max(np.abs(q @ n)) > cfg.snap_max_p95_m:
                continue
            lo, hi = sorted(q @ u)
            gap = max(0.0, lo - length, -hi)
            if gap > 0.35:
                continue
            overlap_z = min(face.z_max_m, other.z_max_m) - max(face.z_min_m, other.z_min_m)
            if overlap_z < 1.0:
                continue
            values.append(measurement[0])
        if not values or np.ptp(values) > 0.03:
            return None
        return float(np.median(values))

    for face, is_unpaired_interior, est in unpaired_records:
        local_t = _local_reveal(face) if not is_unpaired_interior and est is None else None
        if is_unpaired_interior:
            thickness = default_interior_thickness_m
            t_src: ThicknessSource = "prior_default"
        elif est is not None:
            thickness, t_src = est
        elif local_t is not None:
            thickness = local_t
            t_src = "neighbor_propagated"
        elif consensus_t is not None:
            thickness = consensus_t
            t_src = "perimeter_consensus"
        else:
            thickness = default_exterior_thickness_m
            t_src = "prior_default"

        p1 = np.array(face.p1_xy, dtype=np.float64)
        p2 = np.array(face.p2_xy, dtype=np.float64)
        n_face = np.array(face.normal_xy, dtype=np.float64)
        n_face = n_face / max(float(np.hypot(n_face[0], n_face[1])), 1e-12)
        directions = gap_normals.get(face.face_id, [])
        if directions and all(n_face @ v < 0 for v in directions):
            n_face = -n_face
        shift = -0.5 * thickness * n_face
        c1 = p1 + shift
        c2 = p2 + shift
        span = c2 - c1
        span_len = max(float(np.hypot(span[0], span[1])), 1e-6)
        u_dir = span / span_len
        n_left = np.array([-u_dir[1], u_dir[0]], dtype=np.float64)
        draft_centerlines.append(
            {
                "p1_xy": (float(c1[0]), float(c1[1])),
                "p2_xy": (float(c2[0]), float(c2[1])),
                "normal_xy": (float(n_left[0]), float(n_left[1])),
                "thickness_m": thickness,
                "thickness_source": t_src,
                "z_min_m": face.z_min_m,
                "z_max_m": face.z_max_m,
                "tile_support_frac": face.tile_support_frac,
                "fit_rmse_m": face.fit_rmse_m,
                "inlier_voxel_count": face.inlier_voxel_count,
                "semantic_wall_prob": face.semantic_wall_prob,
                "source_face_ids": (face.face_id,),
            }
        )

    # 3. Iteratively deduplicate parallel overlaps (Pass 3a) and merge collinear gaps (Pass 3b).
    src_priority = {
        "twin_face_measured": 4,
        "reveal_estimated": 3,
        "neighbor_propagated": 2,
        "perimeter_consensus": 1,
        "prior_default": 0,
    }
    cos_merge = math.cos(math.radians(cfg.centerline_merge_max_angle_deg))
    cos_collinear = math.cos(math.radians(cfg.centerline_collinear_max_angle_deg))

    def _cl_span(d: _DraftCenterline) -> float:
        p1_d = d["p1_xy"]
        p2_d = d["p2_xy"]
        return math.hypot(
            float(p2_d[0]) - float(p1_d[0]),
            float(p2_d[1]) - float(p1_d[1]),
        )

    def _cl_overlap_key(d: _DraftCenterline) -> tuple[int, float, float, int]:
        return (
            -src_priority.get(str(d["thickness_source"]), 0),
            -float(d["tile_support_frac"]),
            -_cl_span(d),
            -int(d["inlier_voxel_count"]),
        )

    def _cl_collinear_key(d: _DraftCenterline) -> tuple[float, float, int, int]:
        return (
            -_cl_span(d),
            -float(d["tile_support_frac"]),
            -src_priority.get(str(d["thickness_source"]), 0),
            -int(d["inlier_voxel_count"]),
        )

    def _merge_cl_into(
        cur: _DraftCenterline,
        other: _DraftCenterline,
        *,
        p1_a: np.ndarray,
        u_a: np.ndarray,
        len_a: float,
        len_b: float,
        ub1: float,
        ub2: float,
        used_overlap: bool,
    ) -> None:
        u_ext_min = min(0.0, ub1, ub2)
        u_ext_max = max(len_a, ub1, ub2)
        ext_p1 = p1_a + u_ext_min * u_a
        ext_p2 = p1_a + u_ext_max * u_a
        ext_span = ext_p2 - ext_p1
        ext_len = max(float(np.hypot(ext_span[0], ext_span[1])), 1e-6)
        ext_u = ext_span / ext_len
        ext_n = np.array([-ext_u[1], ext_u[0]], dtype=np.float64)

        cnt_a = int(cur["inlier_voxel_count"])
        cnt_b = int(other["inlier_voxel_count"])
        cnt_sum = max(cnt_a + cnt_b, 1)
        sf_a = float(cur["tile_support_frac"])
        sf_b = float(other["tile_support_frac"])
        merged_sf = (
            max(sf_a, sf_b)
            if used_overlap
            else (sf_a * len_a + sf_b * len_b) / max(len_a + len_b, 1e-6)
        )

        cur["p1_xy"] = (float(ext_p1[0]), float(ext_p1[1]))
        cur["p2_xy"] = (float(ext_p2[0]), float(ext_p2[1]))
        cur["normal_xy"] = (float(ext_n[0]), float(ext_n[1]))
        cur["z_min_m"] = min(float(cur["z_min_m"]), float(other["z_min_m"]))
        cur["z_max_m"] = max(float(cur["z_max_m"]), float(other["z_max_m"]))
        cur["tile_support_frac"] = merged_sf
        cur["fit_rmse_m"] = (
            float(cur["fit_rmse_m"]) * cnt_a + float(other["fit_rmse_m"]) * cnt_b
        ) / cnt_sum
        cur["inlier_voxel_count"] = cnt_a + cnt_b
        cur["semantic_wall_prob"] = (
            float(cur["semantic_wall_prob"]) * len_a + float(other["semantic_wall_prob"]) * len_b
        ) / max(len_a + len_b, 1e-6)
        cur["source_face_ids"] = tuple(
            sorted(set(cur["source_face_ids"]) | set(other["source_face_ids"]))
        )

    kept: list[_DraftCenterline] = [d.copy() for d in draft_centerlines]
    for _ in range(8):
        changed = False

        # Pass 3a: Overlapping parallel deduplication anchored by thickness priority & support.
        kept.sort(key=_cl_overlap_key)
        consumed_a = [False] * len(kept)
        pass_a: list[_DraftCenterline] = []
        for idx_a, draft in enumerate(kept):
            if consumed_a[idx_a]:
                continue
            cur = draft.copy()
            for idx_b in range(idx_a + 1, len(kept)):
                if consumed_a[idx_b]:
                    continue
                other = kept[idx_b]
                if protected_pairs and any(
                    (a, b) in protected_pairs
                    for a in cur["source_face_ids"]
                    for b in other["source_face_ids"]
                ):
                    continue
                p1_a = np.array(cur["p1_xy"], dtype=np.float64)
                p2_a = np.array(cur["p2_xy"], dtype=np.float64)
                d_a = p2_a - p1_a
                len_a = max(float(np.hypot(d_a[0], d_a[1])), 1e-6)
                u_a = d_a / len_a
                n_a = np.array([-u_a[1], u_a[0]], dtype=np.float64)

                p1_b = np.array(other["p1_xy"], dtype=np.float64)
                p2_b = np.array(other["p2_xy"], dtype=np.float64)
                d_b = p2_b - p1_b
                len_b = max(float(np.hypot(d_b[0], d_b[1])), 1e-6)
                u_b = d_b / len_b
                n_b = np.array([-u_b[1], u_b[0]], dtype=np.float64)

                if abs(float(np.dot(n_a, n_b))) < cos_merge:
                    continue

                mid_b = 0.5 * (p1_b + p2_b)
                sep = abs(float(np.dot(mid_b - p1_a, n_a)))
                ub1 = float(np.dot(p1_b - p1_a, u_a))
                ub2 = float(np.dot(p2_b - p1_a, u_a))
                ov = min(len_a, max(ub1, ub2)) - max(0.0, min(ub1, ub2))
                t_a = float(cur["thickness_m"])
                t_b = float(other["thickness_m"])
                sep_limit = min(cfg.centerline_dedup_max_sep_m, 0.5 * (t_a + t_b) + 0.04)
                # Separate pairs of measured faces can bound a narrow void.
                both_measured = (
                    cur["thickness_source"] == other["thickness_source"] == "twin_face_measured"
                )
                if both_measured and sep > 0.025:
                    continue
                duplicate_fragment = sep <= 0.025 and ov >= 0.90 * min(len_a, len_b)
                if sep < sep_limit and (
                    ov >= cfg.centerline_dedup_min_overlap_m or duplicate_fragment
                ):
                    _merge_cl_into(
                        cur,
                        other,
                        p1_a=p1_a,
                        u_a=u_a,
                        len_a=len_a,
                        len_b=len_b,
                        ub1=ub1,
                        ub2=ub2,
                        used_overlap=True,
                    )
                    consumed_a[idx_b] = True
                    changed = True
            pass_a.append(cur)
        kept = pass_a

        # Pass 3b: Non-overlapping collinear gap merging anchored by longest primary span.
        kept.sort(key=_cl_collinear_key)
        consumed_b = [False] * len(kept)
        pass_b: list[_DraftCenterline] = []
        for idx_a, draft in enumerate(kept):
            if consumed_b[idx_a]:
                continue
            cur = draft.copy()
            for idx_b in range(idx_a + 1, len(kept)):
                if consumed_b[idx_b]:
                    continue
                other = kept[idx_b]
                if protected_pairs and any(
                    (a, b) in protected_pairs
                    for a in cur["source_face_ids"]
                    for b in other["source_face_ids"]
                ):
                    continue
                p1_a = np.array(cur["p1_xy"], dtype=np.float64)
                p2_a = np.array(cur["p2_xy"], dtype=np.float64)
                d_a = p2_a - p1_a
                len_a = max(float(np.hypot(d_a[0], d_a[1])), 1e-6)
                u_a = d_a / len_a
                n_a = np.array([-u_a[1], u_a[0]], dtype=np.float64)

                p1_b = np.array(other["p1_xy"], dtype=np.float64)
                p2_b = np.array(other["p2_xy"], dtype=np.float64)
                d_b = p2_b - p1_b
                len_b = max(float(np.hypot(d_b[0], d_b[1])), 1e-6)
                u_b = d_b / len_b
                n_b = np.array([-u_b[1], u_b[0]], dtype=np.float64)

                if abs(float(np.dot(n_a, n_b))) < cos_collinear:
                    continue

                ub1 = float(np.dot(p1_b - p1_a, u_a))
                ub2 = float(np.dot(p2_b - p1_a, u_a))
                b_u_min = min(ub1, ub2)
                b_u_max = max(ub1, ub2)
                ov = min(len_a, b_u_max) - max(0.0, b_u_min)
                gap = max(0.0, b_u_min - len_a, -b_u_max)
                if ov >= cfg.centerline_dedup_min_overlap_m or gap > cfg.centerline_merge_max_gap_m:
                    continue

                mid_b = 0.5 * (p1_b + p2_b)
                sep = abs(float(np.dot(mid_b - p1_a, n_a)))
                end_perp = max(
                    abs(float(np.dot(p1_b - p1_a, n_a))),
                    abs(float(np.dot(p2_b - p1_a, n_a))),
                )
                t_a = float(cur["thickness_m"])
                t_b = float(other["thickness_m"])
                collinear_perp_limit = min(
                    cfg.centerline_merge_max_perp_m, 0.5 * abs(t_a - t_b) + 0.06
                )
                if (
                    ov > 0
                    and sep > 0.025
                    and cur["thickness_source"] == other["thickness_source"] == "twin_face_measured"
                ):
                    continue
                # Do not flatten a genuine thickness/axis transition into a single prior.
                # Let arrangement extension resolve the join between its two observed rails.
                direct = {"twin_face_measured", "reveal_estimated"}
                if (
                    (cur["thickness_source"] in direct) != (other["thickness_source"] in direct)
                    and abs(t_a - t_b) > 0.03
                    and end_perp > 0.025
                ):
                    continue
                if sep > collinear_perp_limit or end_perp > collinear_perp_limit:
                    continue

                can_bridge = gap <= cfg.centerline_door_gap_m
                if not can_bridge:
                    g0_u, g1_u = (len_a, b_u_min) if b_u_min > len_a else (b_u_max, 0.0)
                    g0 = p1_a + g0_u * u_a
                    g1 = p1_a + g1_u * u_a
                    n_gap = max(3, int(math.ceil(gap / 0.04)) + 1)
                    gt = np.linspace(0.0, 1.0, n_gap)[:, None]
                    gap_pts = (1.0 - gt) * g0[None, :] + gt * g1[None, :]
                    band_half = max(0.10, 0.5 * max(t_a, t_b) + 0.06)
                    p_struct = _sample_bev_prob_strip_max(
                        gap_pts,
                        n_a,
                        semantic_bev,
                        (2, 3, 4, 5),
                        band_half,
                    )
                    can_bridge = float(np.mean(p_struct)) >= 0.25 or is_perimeter_rail_transition(
                        gap_pts,
                        n_a,
                        max(t_a, t_b),
                        semantic_bev,
                    )
                if not can_bridge:
                    continue

                if (
                    cur["thickness_source"] == "prior_default"
                    and other["thickness_source"] in direct
                    and abs(t_a - t_b) <= 0.03
                    and end_perp <= 0.025
                ):
                    # Keep the long observed axis; the adjacent measured width is
                    # an inference over this combined span, not a direct measurement.
                    cur["thickness_m"] = t_b
                    cur["thickness_source"] = "neighbor_propagated"
                _merge_cl_into(
                    cur,
                    other,
                    p1_a=p1_a,
                    u_a=u_a,
                    len_a=len_a,
                    len_b=len_b,
                    ub1=ub1,
                    ub2=ub2,
                    used_overlap=False,
                )
                consumed_b[idx_b] = True
                changed = True
            pass_b.append(cur)
        kept = pass_b

        if not changed:
            break

    return tuple(
        WallCenterline(
            centerline_id=idx,
            p1_xy=k["p1_xy"],
            p2_xy=k["p2_xy"],
            normal_xy=k["normal_xy"],
            thickness_m=float(k["thickness_m"]),
            left_face_offset_m=0.5 * float(k["thickness_m"]),
            right_face_offset_m=-0.5 * float(k["thickness_m"]),
            thickness_source=k["thickness_source"],
            z_min_m=float(k["z_min_m"]),
            z_max_m=float(k["z_max_m"]),
            tile_support_frac=float(k["tile_support_frac"]),
            fit_rmse_m=float(k["fit_rmse_m"]),
            inlier_voxel_count=int(k["inlier_voxel_count"]),
            semantic_wall_prob=float(k["semantic_wall_prob"]),
            source_face_ids=tuple(k["source_face_ids"]),
        )
        for idx, k in enumerate(kept)
    )
