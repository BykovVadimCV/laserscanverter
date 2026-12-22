from __future__ import annotations

import math
import time
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy import ndimage, optimize, sparse
from scipy.spatial import cKDTree

from laserscanverter.contracts import (
    ConnectionEnd,
    JunctionKind,
    LevelEnvelope,
    PanoramaOpeningPrior,
    RoomPolygon,
    SemanticBEVBundle,
    ThicknessSource,
    WallFaceCandidate,
    WallJunction,
    WallSegment,
    WallTopologyGraph,
)
from laserscanverter.geometry.hysac_fit import (
    CurvedBayArc,
    HysacConfig,
    _sample_bev_prob,
    _sample_bev_prob_strip_max,
    _xy_to_bev_ij,
    consolidate_wall_centerlines,
    is_perimeter_rail_transition,
    should_snap_faces,
)
from laserscanverter.preprocess.level_isolation import query_level_heights


@dataclass(frozen=True)
class CellPlanConfig:
    """Configuration for exact 2D vector arrangement, HiGHS MILP, and topology cleanup."""

    extend_m: float = 1.35
    max_bridge_extend_m: float = 5.5
    bridge_struct_prob_min: float = 0.25
    bridge_dropout_allow_m: float = 0.25
    bridge_band_pad_m: float = 0.18
    perim_parallel_guard_sep_m: float = 0.55
    step_jog_max_perp_m: float = 0.75
    step_jog_max_gap_m: float = 0.80
    step_jog_dedup_tol_m: float = 0.15
    hull_clip_pad_m: float = 0.60
    snap_tol_m: float = 0.01
    sliver_area_m2: float = 0.04
    min_camera_cell_area_m2: float = 0.95
    tau_edge: float = 0.38
    edge_cost_scale: float = 1.5
    solid_sem_weight: float = 0.35
    solid_hysac_weight: float = 0.65
    open_sem_weight: float = 0.85
    pano_open_weight: float = 0.20
    edge_band_pad_m: float = 0.06
    default_edge_thickness_m: float = 0.15
    outer_unseen_frac_max: float = 0.15
    small_cell_area_m2: float = 1.5
    small_cell_min_seen_frac: float = 0.30
    min_room_area_m2: float = 0.95
    min_room_inscribed_diam_m: float = 0.35
    sliver_merge_max_hysac_cov: float = 0.55
    unified_anchor_min_area_m2: float = 1.5
    unified_anchor_min_seen_frac: float = 0.70
    unified_anchor_min_room_prob: float = 0.75
    unified_anchor_max_entropy: float = 0.20
    unified_anchor_bonus: float = 2.0
    mip_rel_gap: float = 1e-3
    milp_time_limit_s: float = 10.0
    default_exterior_thickness_m: float = 0.35
    default_interior_thickness_m: float = 0.12
    merge_max_angle_deg: float = 1.2
    merge_max_p95_m: float = 0.020
    merge_max_thickness_diff_m: float = 0.03
    min_spur_length_m: float = 0.80
    join_tol_m: float = 0.02
    wall_room_height_offset_m: float = 0.35
    height_step_median_window_m: float = 1.20
    height_step_split_m: float = 0.15
    min_split_end_margin_m: float = 0.35
    opening_shift_prob_min: float = 0.30
    arc_max_sagitta_proxy_m: float = 0.03
    retain_open_bay_walls: bool = True
    open_span_min_hysac_cov: float = 0.50
    open_span_min_length_m: float = 0.80


@dataclass(frozen=True)
class AtomicEdge:
    """Single undirected atomic edge in the snap-rounded 2D planar arrangement."""

    edge_id: int
    v0: int
    v1: int
    p0_xy: tuple[float, float]
    p1_xy: tuple[float, float]
    length_m: float
    source_segment_ids: frozenset[int]
    arc_group_id: int | None
    cell_left: int
    cell_right: int


@dataclass(frozen=True)
class ArrangementCell:
    """Minimal bounded CCW polygonal cell extracted by the snap-rounded DCEL."""

    cell_id: int
    vertex_ids: tuple[int, ...]
    polygon_xy: np.ndarray
    area_m2: float
    centroid_xy: tuple[float, float]
    edge_ids: tuple[int, ...]
    is_sliver: bool


@dataclass(frozen=True)
class PlanarArrangement:
    """Complete pure-NumPy/SciPy snap-rounded 2D planar subdivision."""

    vertices_xy: np.ndarray
    edges: tuple[AtomicEdge, ...]
    cells: tuple[ArrangementCell, ...]
    sliver_count: int


def _polygon_signed_area(pts: np.ndarray) -> float:
    x = pts[:, 0]
    y = pts[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def _point_in_polygon(px: float, py: float, poly: np.ndarray) -> bool:
    x = poly[:, 0]
    y = poly[:, 1]
    x_next = np.roll(x, -1)
    y_next = np.roll(y, -1)
    cond = (y > py) != (y_next > py)
    if not np.any(cond):
        return False
    denom = np.where(cond, y_next - y, 1.0)
    x_cross = x + (py - y) * (x_next - x) / denom
    return bool(np.sum(cond & (px < x_cross)) % 2 == 1)


def _points_in_polygon_vec(xs: np.ndarray, ys: np.ndarray, poly: np.ndarray) -> np.ndarray:
    inside = np.zeros(len(xs), dtype=bool)
    n_v = len(poly)
    for idx in range(n_v):
        x1, y1 = float(poly[idx, 0]), float(poly[idx, 1])
        x2, y2 = float(poly[(idx + 1) % n_v, 0]), float(poly[(idx + 1) % n_v, 1])
        cond = (y1 > ys) != (y2 > ys)
        if np.any(cond):
            x_int = x1 + (ys[cond] - y1) * (x2 - x1) / (y2 - y1)
            hit = xs[cond] < x_int
            inside[np.flatnonzero(cond)[hit]] ^= True
    return inside


def _extend_segments(
    segments_xy: Sequence[tuple[tuple[float, float], tuple[float, float]]],
    extend_m: float,
    arc_groups: Sequence[int | None] | None,
) -> list[tuple[np.ndarray, np.ndarray]]:
    extended: list[tuple[np.ndarray, np.ndarray]] = []
    for idx, (p1_t, p2_t) in enumerate(segments_xy):
        p1 = np.array(p1_t, dtype=np.float64)
        p2 = np.array(p2_t, dtype=np.float64)
        d = p2 - p1
        seg_len = float(np.hypot(d[0], d[1]))
        if seg_len < 1e-6:
            extended.append((p1, p2))
            continue
        is_arc = arc_groups is not None and arc_groups[idx] is not None
        if extend_m > 0.0 and not is_arc:
            u = d / seg_len
            extended.append((p1 - extend_m * u, p2 + extend_m * u))
        else:
            extended.append((p1, p2))
    return extended


def _level_hull_clip_bbox(
    semantic_bev: SemanticBEVBundle,
    envelope: LevelEnvelope,
    pad_m: float,
) -> tuple[float, float, float, float]:
    rows, cols = np.nonzero(envelope.interior_hull_mask)
    if rows.size > 0:
        hx_lo = envelope.hull_origin_xy[0] + float(cols.min()) * envelope.hull_cell_m - pad_m
        hx_hi = envelope.hull_origin_xy[0] + float(cols.max() + 1) * envelope.hull_cell_m + pad_m
        hy_lo = envelope.hull_origin_xy[1] + float(rows.min()) * envelope.hull_cell_m - pad_m
        hy_hi = envelope.hull_origin_xy[1] + float(rows.max() + 1) * envelope.hull_cell_m + pad_m
        return hx_lo, hx_hi, hy_lo, hy_hi
    h_bev, w_bev = semantic_bev.shape_hw
    ox, oy = semantic_bev.origin_xy
    px = semantic_bev.pixel_m
    return ox - pad_m, ox + w_bev * px + pad_m, oy - pad_m, oy + h_bev * px + pad_m


def _ray_bbox_limit(
    origin: np.ndarray,
    direction: np.ndarray,
    bbox: tuple[float, float, float, float],
    max_cap: float,
) -> float:
    x_lo, x_hi, y_lo, y_hi = bbox
    t_limit = max_cap
    for axis, lo_b, hi_b in ((0, x_lo, x_hi), (1, y_lo, y_hi)):
        d_ax = float(direction[axis])
        pos = float(origin[axis])
        if d_ax > 1e-12:
            if pos < hi_b:
                t_limit = min(t_limit, (hi_b - pos) / d_ax)
            else:
                return 0.0
        elif d_ax < -1e-12:
            if pos > lo_b:
                t_limit = min(t_limit, (lo_b - pos) / d_ax)
            else:
                return 0.0
    return max(0.0, t_limit)


def _perimeter_transition_masks(
    pts: np.ndarray,
    n_vec: np.ndarray,
    thickness_m: float,
    semantic_bev: SemanticBEVBundle,
) -> tuple[np.ndarray, np.ndarray]:
    """Return boolean masks (pos_is_room_neg_is_ext, neg_is_room_pos_is_ext) along pts."""
    n_pts = len(pts)
    if n_pts == 0:
        empty = np.zeros(0, dtype=bool)
        return empty, empty
    n_unit = n_vec / max(float(np.hypot(n_vec[0], n_vec[1])), 1e-12)
    probe_offset = max(0.30, 0.5 * thickness_m + 0.28)
    pos_xy = pts + probe_offset * n_unit[None, :]
    neg_xy = pts - probe_offset * n_unit[None, :]

    pos_i, pos_j, pos_ok = _xy_to_bev_ij(pos_xy, semantic_bev)
    neg_i, neg_j, neg_ok = _xy_to_bev_ij(neg_xy, semantic_bev)
    seen_pos = np.zeros(n_pts, dtype=bool)
    seen_neg = np.zeros(n_pts, dtype=bool)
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
    return (int_pos & ext_neg), (int_neg & ext_pos)


def _is_perimeter_rail_transition(
    pts: np.ndarray,
    n_vec: np.ndarray,
    thickness_m: float,
    semantic_bev: SemanticBEVBundle,
) -> bool:
    """Return True when >=55% of samples separate scanned interior from outside or unseen."""
    if len(pts) == 0:
        return False
    return is_perimeter_rail_transition(pts, n_vec, thickness_m, semantic_bev)


def _extend_segments_to_first_crossing(
    segments_xy: Sequence[tuple[tuple[float, float], tuple[float, float]]],
    seg_thickness_m: Sequence[float],
    arc_groups: Sequence[int | None],
    semantic_bev: SemanticBEVBundle,
    envelope: LevelEnvelope,
    config: CellPlanConfig,
) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    """Extend straight centerlines to first crossing, bridging openings, rails, and small gaps."""
    n_seg = len(segments_xy)
    if n_seg == 0 or config.extend_m <= 0.0:
        return list(segments_xy)

    clip_bbox = _level_hull_clip_bbox(semantic_bev, envelope, config.hull_clip_pad_m)
    p1_arr = np.array([seg[0] for seg in segments_xy], dtype=np.float64)
    p2_arr = np.array([seg[1] for seg in segments_xy], dtype=np.float64)
    delta_arr = p2_arr - p1_arr
    len_arr = np.hypot(delta_arr[:, 0], delta_arr[:, 1])
    u_arr = np.zeros((n_seg, 2), dtype=np.float64)
    valid_seg = len_arr >= 1e-6
    u_arr[valid_seg] = delta_arr[valid_seg] / len_arr[valid_seg, None]
    n_arr = np.column_stack((-u_arr[:, 1], u_arr[:, 0]))

    t_struct_end = np.zeros((n_seg, 2), dtype=np.float64)
    max_ext = np.zeros((n_seg, 2), dtype=np.float64)
    cos_collinear = math.cos(math.radians(2.5))
    step_m = 0.04

    # Pass A: Compute per-endpoint structural + perimeter bridging budgets and open-air caps.
    for i in range(n_seg):
        if not valid_seg[i] or arc_groups[i] is not None:
            continue
        thick_i = (
            seg_thickness_m[i] if i < len(seg_thickness_m) else config.default_edge_thickness_m
        )
        band_half_i = 0.5 * thick_i + config.bridge_band_pad_m
        u_i = u_arr[i]
        n_i = n_arr[i]

        parallel_neighbors: list[int] = []
        for j_par in range(n_seg):
            if j_par == i or not valid_seg[j_par] or arc_groups[j_par] is not None:
                continue
            if abs(float(np.dot(n_i, n_arr[j_par]))) < 0.98:
                continue
            mid_par = 0.5 * (p1_arr[j_par] + p2_arr[j_par])
            min_perp = min(
                abs(float(np.dot(pt_par - p1_arr[i], n_i)))
                for pt_par in (p1_arr[j_par], mid_par, p2_arr[j_par])
            )
            if min_perp <= config.perim_parallel_guard_sep_m:
                parallel_neighbors.append(j_par)

        for end_idx, origin, march_dir in (
            (0, p1_arr[i], -u_i),
            (1, p2_arr[i], u_i),
        ):
            t_bbox = _ray_bbox_limit(origin, march_dir, clip_bbox, config.max_bridge_extend_m)
            t_best = 0.0
            if t_bbox > step_m:
                n_steps = int(math.floor(t_bbox / step_m))
                ts = np.arange(1, n_steps + 1, dtype=np.float64) * step_m
                pts = origin[None, :] + ts[:, None] * march_dir[None, :]
                covered_by_parallel = np.zeros(len(pts), dtype=bool)
                for j_par in parallel_neighbors:
                    rel_par = pts - p1_arr[j_par][None, :]
                    u_proj = rel_par @ u_arr[j_par]
                    perp_pts = np.abs(rel_par @ n_arr[j_par])
                    covered_by_parallel |= (
                        (u_proj >= 0.0)
                        & (u_proj <= float(len_arr[j_par]))
                        & (perp_pts <= config.perim_parallel_guard_sep_m)
                    )
                p_struct = _sample_bev_prob_strip_max(
                    pts, n_i, semantic_bev, (2, 3, 4, 5), band_half_i
                )
                p_struct = np.where(covered_by_parallel, 0.0, p_struct)
                dropout = 0.0
                for step_k, p_step in enumerate(p_struct):
                    if float(p_step) >= config.bridge_struct_prob_min:
                        t_best = float(ts[step_k])
                        dropout = 0.0
                    else:
                        dropout += step_m
                        if dropout > config.bridge_dropout_allow_m:
                            break

                trans_pos, trans_neg = _perimeter_transition_masks(pts, n_i, thick_i, semantic_bev)
                if np.any(covered_by_parallel):
                    trans_pos &= ~covered_by_parallel
                    trans_neg &= ~covered_by_parallel

                t_perim = 0.0
                for trans_mask in (trans_pos, trans_neg):
                    t_side = 0.0
                    drop_side = 0.0
                    for step_k, ok_step in enumerate(trans_mask):
                        if bool(ok_step):
                            t_side = float(ts[step_k])
                            drop_side = 0.0
                        else:
                            drop_side += step_m
                            if drop_side > config.bridge_dropout_allow_m:
                                break
                    t_perim = max(t_perim, t_side)
                t_best = max(t_best, t_perim)

            # Collinear gap bridging toward aligned segment ahead.
            for j in range(n_seg):
                if j == i or not valid_seg[j] or arc_groups[j] is not None:
                    continue
                if abs(float(np.dot(n_i, n_arr[j]))) < cos_collinear:
                    continue
                thick_j = (
                    seg_thickness_m[j]
                    if j < len(seg_thickness_m)
                    else config.default_edge_thickness_m
                )
                perp_tol = max(0.08, 0.25 * (thick_i + thick_j))
                mid_j = 0.5 * (p1_arr[j] + p2_arr[j])
                if abs(float(np.dot(mid_j - origin, n_i))) > perp_tol:
                    continue
                uj_1 = float(np.dot(p1_arr[j] - origin, march_dir))
                uj_2 = float(np.dot(p2_arr[j] - origin, march_dir))
                gap = min(uj_1, uj_2)
                if gap <= 0.0 or gap > min(config.max_bridge_extend_m, t_bbox):
                    continue
                can_bridge = gap <= 2.0 * config.extend_m
                if not can_bridge:
                    n_g = max(3, int(math.ceil(gap / step_m)))
                    pad_g = min(0.04, 0.15 * gap)
                    tg = np.linspace(pad_g, max(pad_g, gap - pad_g), n_g)
                    pts_g = origin[None, :] + tg[:, None] * march_dir[None, :]
                    band_g = 0.5 * max(thick_i, thick_j) + config.bridge_band_pad_m
                    p_struct_g = _sample_bev_prob_strip_max(
                        pts_g, n_i, semantic_bev, (2, 3, 4, 5), band_g
                    )
                    can_bridge = float(
                        np.mean(p_struct_g)
                    ) >= config.bridge_struct_prob_min or _is_perimeter_rail_transition(
                        pts_g,
                        n_i,
                        max(thick_i, thick_j),
                        semantic_bev,
                    )
                if can_bridge:
                    t_best = max(t_best, min(gap + 0.05, t_bbox))

            t_struct_end[i, end_idx] = t_best
            max_ext[i, end_idx] = min(
                t_bbox,
                min(config.max_bridge_extend_m, t_best + config.extend_m),
            )

    # Pass B: Stop rays at first non-parallel crossing after t_struct_end.
    cand_p1 = p1_arr - max_ext[:, 0:1] * u_arr
    cand_len = len_arr + max_ext[:, 0] + max_ext[:, 1]

    out_segments: list[tuple[tuple[float, float], tuple[float, float]]] = []
    for i in range(n_seg):
        if not valid_seg[i] or arc_groups[i] is not None:
            out_segments.append(segments_xy[i])
            continue
        u_i = u_arr[i]
        ext_vals = [0.0, 0.0]

        for end_idx, origin, march_dir in (
            (0, p1_arr[i], -u_i),
            (1, p2_arr[i], u_i),
        ):
            t_cap = float(max_ext[i, end_idx])
            t_struct = float(t_struct_end[i, end_idx])
            crossings: list[float] = []
            for j in range(n_seg):
                if j == i or not valid_seg[j]:
                    continue
                u_j = u_arr[j]
                cross_sin = float(march_dir[0] * u_j[1] - march_dir[1] * u_j[0])
                if abs(cross_sin) < 0.15:
                    continue
                diff = cand_p1[j] - origin
                t_ray = float(diff[0] * u_j[1] - diff[1] * u_j[0]) / cross_sin
                s_j = float(diff[0] * march_dir[1] - diff[1] * march_dir[0]) / cross_sin
                if 0.001 < t_ray <= t_cap and -0.02 <= s_j <= float(cand_len[j]) + 0.02:
                    crossings.append(t_ray)

            after = [t_cross for t_cross in crossings if t_cross >= max(0.0, t_struct - 0.05)]
            if after:
                ext_vals[end_idx] = min(min(after) + 0.02, t_cap)
            else:
                ext_vals[end_idx] = min(t_struct, t_cap)

        q1 = p1_arr[i] - ext_vals[0] * u_i
        q2 = p2_arr[i] + ext_vals[1] * u_i
        out_segments.append(((float(q1[0]), float(q1[1])), (float(q2[0]), float(q2[1]))))

    return out_segments


def _point_to_segment_dist(pt: np.ndarray, seg_a: np.ndarray, seg_b: np.ndarray) -> float:
    """Euclidean distance from 2D point pt to closed segment [seg_a, seg_b]."""
    ab = seg_b - seg_a
    ab2 = float(np.dot(ab, ab))
    if ab2 <= 1e-12:
        return float(np.hypot(pt[0] - seg_a[0], pt[1] - seg_a[1]))
    t = float(np.clip(np.dot(pt - seg_a, ab) / ab2, 0.0, 1.0))
    proj = seg_a + t * ab
    return float(np.hypot(pt[0] - proj[0], pt[1] - proj[1]))


def _append_step_jog_connectors(
    segments_xy: Sequence[tuple[tuple[float, float], tuple[float, float]]],
    seg_thickness_m: Sequence[float],
    arc_groups: Sequence[int | None],
    config: CellPlanConfig,
) -> tuple[list[tuple[tuple[float, float], tuple[float, float]]], list[dict[str, object]]]:
    """Bridge small parallel/stepped corner jogs between unclosed straight segment endpoints."""
    out_segments = list(segments_xy)
    n_seg = len(out_segments)
    if n_seg < 2:
        return out_segments, []

    p1_arr = np.array([s[0] for s in out_segments], dtype=np.float64)
    p2_arr = np.array([s[1] for s in out_segments], dtype=np.float64)
    d_arr = p2_arr - p1_arr
    len_arr = np.hypot(d_arr[:, 0], d_arr[:, 1])
    valid_seg = len_arr >= 1e-6
    u_arr = np.zeros((n_seg, 2), dtype=np.float64)
    u_arr[valid_seg] = d_arr[valid_seg] / len_arr[valid_seg, None]
    n_arr = np.column_stack((-u_arr[:, 1], u_arr[:, 0]))

    # Identify dangling free endpoints not touching any other segment within 0.04 m.
    free_ends: list[tuple[int, int, np.ndarray]] = []
    for i in range(n_seg):
        if not valid_seg[i] or arc_groups[i] is not None:
            continue
        for end_idx, pt in ((0, p1_arr[i]), (1, p2_arr[i])):
            touched = False
            for j in range(n_seg):
                if j == i or not valid_seg[j]:
                    continue
                if _point_to_segment_dist(pt, p1_arr[j], p2_arr[j]) <= 0.04:
                    touched = True
                    break
            if not touched:
                free_ends.append((i, end_idx, pt))

    max_dist = math.hypot(config.step_jog_max_gap_m, config.step_jog_max_perp_m)
    cand_pairs: list[tuple[float, int, int]] = []
    for ia in range(len(free_ends)):
        seg_a, _, pt_a = free_ends[ia]
        for ib in range(ia + 1, len(free_ends)):
            seg_b, _, pt_b = free_ends[ib]
            if seg_a == seg_b:
                continue
            diff = pt_b - pt_a
            dist = float(np.hypot(diff[0], diff[1]))
            if dist <= 0.04 or dist > max_dist:
                continue
            fit_a = (
                abs(float(np.dot(diff, u_arr[seg_a]))) <= config.step_jog_max_gap_m
                and abs(float(np.dot(diff, n_arr[seg_a]))) <= config.step_jog_max_perp_m
            )
            fit_b = (
                abs(float(np.dot(diff, u_arr[seg_b]))) <= config.step_jog_max_gap_m
                and abs(float(np.dot(diff, n_arr[seg_b]))) <= config.step_jog_max_perp_m
            )
            if fit_a or fit_b:
                cand_pairs.append((dist, ia, ib))

    cand_pairs.sort(key=lambda entry: entry[0])
    used_end_idxs: set[int] = set()
    accepted_mids: list[np.ndarray] = []
    accepted_pairs: list[tuple[np.ndarray, np.ndarray]] = []
    connector_records: list[dict[str, object]] = []
    dedup_tol = config.step_jog_dedup_tol_m

    for dist, ia, ib in cand_pairs:
        if ia in used_end_idxs or ib in used_end_idxs:
            continue
        seg_a, _, pt_a = free_ends[ia]
        seg_b, _, pt_b = free_ends[ib]
        mid_cand = 0.5 * (pt_a + pt_b)
        is_dup = False
        for k_idx, (acc_a, acc_b) in enumerate(accepted_pairs):
            if float(np.hypot(*(mid_cand - accepted_mids[k_idx]))) <= dedup_tol:
                is_dup = True
                break
            close_same = (
                float(np.hypot(*(pt_a - acc_a))) <= dedup_tol
                and float(np.hypot(*(pt_b - acc_b))) <= dedup_tol
            )
            close_swap = (
                float(np.hypot(*(pt_a - acc_b))) <= dedup_tol
                and float(np.hypot(*(pt_b - acc_a))) <= dedup_tol
            )
            if close_same or close_swap:
                is_dup = True
                break
        if is_dup:
            continue

        u_conn = (pt_b - pt_a) / max(dist, 1e-6)
        q1 = pt_a - 0.02 * u_conn
        q2 = pt_b + 0.02 * u_conn
        out_segments.append(((float(q1[0]), float(q1[1])), (float(q2[0]), float(q2[1]))))

        thick_a = (
            seg_thickness_m[seg_a]
            if seg_a < len(seg_thickness_m)
            else config.default_edge_thickness_m
        )
        thick_b = (
            seg_thickness_m[seg_b]
            if seg_b < len(seg_thickness_m)
            else config.default_edge_thickness_m
        )
        conn_thick = 0.5 * (thick_a + thick_b)
        connector_records.append(
            {
                "thickness_m": conn_thick,
                "left_face_offset_m": 0.5 * conn_thick,
                "right_face_offset_m": -0.5 * conn_thick,
                "thickness_source": "prior_default",
                "source_face_ids": (),
                "tile_support_frac": 0.0,
                "fit_rmse_m": 0.01,
                "orig_p1": pt_a.copy(),
                "orig_p2": pt_b.copy(),
            }
        )
        used_end_idxs.add(ia)
        used_end_idxs.add(ib)
        accepted_mids.append(mid_cand)
        accepted_pairs.append((pt_a, pt_b))

    return out_segments, connector_records


def build_exact_2d_arrangement(
    segments_xy: Sequence[tuple[tuple[float, float], tuple[float, float]]],
    *,
    extend_m: float = 2.5,
    snap_tol_m: float = 0.01,
    sliver_area_m2: float = 0.04,
    arc_groups: Sequence[int | None] | None = None,
) -> PlanarArrangement:
    """Build a pure-NumPy/SciPy snap-rounded 2D DCEL planar arrangement with edge provenance."""
    if not segments_xy:
        return PlanarArrangement(
            vertices_xy=np.empty((0, 2), dtype=np.float64),
            edges=(),
            cells=(),
            sliver_count=0,
        )

    ext_segs = _extend_segments(segments_xy, extend_m, arc_groups)
    n_seg = len(ext_segs)
    p1_arr = np.array([s[0] for s in ext_segs], dtype=np.float64)
    p2_arr = np.array([s[1] for s in ext_segs], dtype=np.float64)
    d_arr = p2_arr - p1_arr
    x_lo = np.minimum(p1_arr[:, 0], p2_arr[:, 0]) - snap_tol_m
    x_hi = np.maximum(p1_arr[:, 0], p2_arr[:, 0]) + snap_tol_m
    y_lo = np.minimum(p1_arr[:, 1], p2_arr[:, 1]) - snap_tol_m
    y_hi = np.maximum(p1_arr[:, 1], p2_arr[:, 1]) + snap_tol_m

    raw_pts: list[np.ndarray] = [p1_arr, p2_arr]
    inter_pts: list[tuple[float, float]] = []

    for i in range(n_seg):
        j_cand = np.flatnonzero(
            (np.arange(n_seg) > i)
            & (x_lo <= x_hi[i])
            & (x_hi >= x_lo[i])
            & (y_lo <= y_hi[i])
            & (y_hi >= y_lo[i])
        )
        if j_cand.size == 0:
            continue
        di = d_arr[i]
        dj = d_arr[j_cand]
        denom = di[0] * dj[:, 1] - di[1] * dj[:, 0]
        non_par = np.abs(denom) > 1e-9
        if not np.any(non_par):
            continue
        j_ok = j_cand[non_par]
        denom_ok = denom[non_par]
        dj_ok = dj[non_par]
        diff = p1_arr[j_ok] - p1_arr[i]
        t = (diff[:, 0] * dj_ok[:, 1] - diff[:, 1] * dj_ok[:, 0]) / denom_ok
        u = (diff[:, 0] * di[1] - diff[:, 1] * di[0]) / denom_ok
        hit = (t >= -1e-4) & (t <= 1.0 + 1e-4) & (u >= -1e-4) & (u <= 1.0 + 1e-4)
        if np.any(hit):
            t_hit = np.clip(t[hit], 0.0, 1.0)
            pts_hit = p1_arr[i][None, :] + t_hit[:, None] * di[None, :]
            for pt in pts_hit:
                inter_pts.append((float(pt[0]), float(pt[1])))

    if inter_pts:
        raw_pts.append(np.array(inter_pts, dtype=np.float64))
    all_pts = np.vstack(raw_pts)

    # Snap-round near-concurrent vertices via cKDTree union-find.
    tree = cKDTree(all_pts)
    pairs = tree.query_pairs(r=snap_tol_m)
    parent = np.arange(len(all_pts), dtype=np.int32)

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = int(parent[x])
        return x

    for a, b in pairs:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    clusters: dict[int, list[int]] = defaultdict(list)
    for idx in range(len(all_pts)):
        clusters[_find(idx)].append(idx)

    verts_list: list[np.ndarray] = []
    for members in clusters.values():
        verts_list.append(all_pts[members].mean(axis=0))
    vertices_xy = np.vstack(verts_list).astype(np.float64)

    # Split every segment at all snapped vertices lying within 1.5 * snap_tol_m (incl. T-junctions).
    edge_sources: dict[tuple[int, int], set[int]] = defaultdict(set)
    edge_arc_group: dict[tuple[int, int], int | None] = {}
    tol_seg = snap_tol_m * 1.5

    for seg_id in range(n_seg):
        p1 = p1_arr[seg_id]
        d = d_arr[seg_id]
        seg_len = float(np.hypot(d[0], d[1]))
        if seg_len < 1e-5:
            continue
        u_vec = d / seg_len
        n_vec = np.array([-u_vec[1], u_vec[0]], dtype=np.float64)
        rel = vertices_xy - p1[None, :]
        t_proj = rel @ u_vec
        d_perp = np.abs(rel @ n_vec)
        on_seg = np.flatnonzero(
            (d_perp <= tol_seg) & (t_proj >= -tol_seg) & (t_proj <= seg_len + tol_seg)
        )
        if on_seg.size < 2:
            continue
        order = on_seg[np.argsort(t_proj[on_seg])]
        ag = arc_groups[seg_id] if arc_groups is not None else None
        for k in range(len(order) - 1):
            va = int(order[k])
            vb = int(order[k + 1])
            if va == vb:
                continue
            key = (va, vb) if va < vb else (vb, va)
            edge_sources[key].add(seg_id)
            if ag is not None:
                edge_arc_group[key] = ag
            elif key not in edge_arc_group:
                edge_arc_group[key] = None

    undirected_keys = sorted(edge_sources.keys())
    key_to_eid = {key: idx for idx, key in enumerate(undirected_keys)}

    # Iteratively prune degree-1 vertices for clean DCEL face tracing.
    adj: dict[int, set[int]] = defaultdict(set)
    for va, vb in undirected_keys:
        adj[va].add(vb)
        adj[vb].add(va)
    pruned_adj: dict[int, set[int]] = {v: set(nbrs) for v, nbrs in adj.items()}
    queue = [v for v, nbrs in pruned_adj.items() if len(nbrs) <= 1]
    while queue:
        v = queue.pop()
        nbrs = list(pruned_adj.get(v, ()))
        for nb in nbrs:
            pruned_adj[nb].discard(v)
            if len(pruned_adj[nb]) == 1:
                queue.append(nb)
        pruned_adj[v].clear()

    # Sort outgoing half-edges CCW at each remaining vertex.
    sorted_nbrs: dict[int, list[int]] = {}
    nbr_pos: dict[tuple[int, int], int] = {}
    for v, nbrs in pruned_adj.items():
        if len(nbrs) < 2:
            continue
        vx, vy = float(vertices_xy[v, 0]), float(vertices_xy[v, 1])
        ordered = sorted(
            nbrs,
            key=lambda u: math.atan2(float(vertices_xy[u, 1]) - vy, float(vertices_xy[u, 0]) - vx),
        )
        sorted_nbrs[v] = ordered
        for pos_idx, u in enumerate(ordered):
            nbr_pos[(v, u)] = pos_idx

    # Trace minimal bounded CCW faces via next-CW turn at each vertex.
    visited_he: set[tuple[int, int]] = set()
    cells: list[ArrangementCell] = []
    edge_face_map: dict[tuple[int, int], int] = {}

    for u, nbrs in sorted_nbrs.items():
        for v in nbrs:
            if (u, v) in visited_he:
                continue
            cycle_verts: list[int] = []
            cycle_he: list[tuple[int, int]] = []
            cur_u, cur_v = u, v
            valid_cycle = True
            while (cur_u, cur_v) not in visited_he:
                visited_he.add((cur_u, cur_v))
                cycle_verts.append(cur_u)
                cycle_he.append((cur_u, cur_v))
                rev_pos = nbr_pos.get((cur_v, cur_u))
                if rev_pos is None:
                    valid_cycle = False
                    break
                v_nbrs = sorted_nbrs[cur_v]
                nxt = v_nbrs[(rev_pos - 1) % len(v_nbrs)]
                cur_u, cur_v = cur_v, nxt
                if cur_u == u and cur_v == v:
                    break
                if len(cycle_verts) > len(undirected_keys) * 2 + 4:
                    valid_cycle = False
                    break

            if not valid_cycle or len(cycle_verts) < 3 or (cur_u != u or cur_v != v):
                continue

            poly = vertices_xy[cycle_verts]
            signed_area = _polygon_signed_area(poly)
            if signed_area <= 1e-6:
                continue

            cell_id = len(cells)
            c_eids: list[int] = []
            for hu, hv in cycle_he:
                edge_face_map[(hu, hv)] = cell_id
                ekey = (hu, hv) if hu < hv else (hv, hu)
                c_eids.append(key_to_eid[ekey])

            # Shoelace centroid.
            x = poly[:, 0]
            y = poly[:, 1]
            cross = x * np.roll(y, -1) - np.roll(x, -1) * y
            cx = float(np.sum((x + np.roll(x, -1)) * cross) / (6.0 * signed_area))
            cy = float(np.sum((y + np.roll(y, -1)) * cross) / (6.0 * signed_area))

            cells.append(
                ArrangementCell(
                    cell_id=cell_id,
                    vertex_ids=tuple(cycle_verts),
                    polygon_xy=poly.copy(),
                    area_m2=signed_area,
                    centroid_xy=(cx, cy),
                    edge_ids=tuple(c_eids),
                    is_sliver=signed_area < sliver_area_m2,
                )
            )

    atomic_edges: list[AtomicEdge] = []
    for eid, (va, vb) in enumerate(undirected_keys):
        p0 = (float(vertices_xy[va, 0]), float(vertices_xy[va, 1]))
        p1 = (float(vertices_xy[vb, 0]), float(vertices_xy[vb, 1]))
        atomic_edges.append(
            AtomicEdge(
                edge_id=eid,
                v0=va,
                v1=vb,
                p0_xy=p0,
                p1_xy=p1,
                length_m=math.hypot(p1[0] - p0[0], p1[1] - p0[1]),
                source_segment_ids=frozenset(edge_sources[(va, vb)]),
                arc_group_id=edge_arc_group[(va, vb)],
                cell_left=edge_face_map.get((va, vb), -1),
                cell_right=edge_face_map.get((vb, va), -1),
            )
        )

    sliver_count = sum(1 for c in cells if c.is_sliver)
    return PlanarArrangement(
        vertices_xy=vertices_xy,
        edges=tuple(atomic_edges),
        cells=tuple(cells),
        sliver_count=sliver_count,
    )


def _cell_semantic_stats(
    cell: ArrangementCell, semantic_bev: SemanticBEVBundle
) -> tuple[float, float, float, float, float]:
    """Integrate (p_room, p_out, mean_entropy, mean_margin) over seen pixels, plus seen_frac."""
    poly = cell.polygon_xy
    height, width = semantic_bev.shape_hw
    px = semantic_bev.pixel_m
    ox, oy = semantic_bev.origin_xy

    j_lo = max(0, int(math.floor((float(poly[:, 0].min()) - ox) / px)))
    j_hi = min(width - 1, int(math.ceil((float(poly[:, 0].max()) - ox) / px)))
    i_lo = max(0, height - 1 - int(math.ceil((float(poly[:, 1].max()) - oy) / px)))
    i_hi = min(height - 1, height - 1 - int(math.floor((float(poly[:, 1].min()) - oy) / px)))
    if j_hi < j_lo or i_hi < i_lo:
        return 0.0, 1.0, 1.0, 0.0, 0.0

    # Subsample stride for very large cells (>10k px) to stay sub-millisecond.
    n_rows = i_hi - i_lo + 1
    n_cols = j_hi - j_lo + 1
    stride = 2 if (n_rows * n_cols) > 25_000 else 1
    ii = np.arange(i_lo, i_hi + 1, stride, dtype=np.int32)
    jj = np.arange(j_lo, j_hi + 1, stride, dtype=np.int32)
    gi, gj = np.meshgrid(ii, jj, indexing="ij")
    xs = ox + (gj.ravel() + 0.5) * px
    ys = oy + (height - 1 - gi.ravel() + 0.5) * px
    inside = _points_in_polygon_vec(xs, ys, poly)
    if not np.any(inside):
        cx, cy = cell.centroid_xy
        jc = min(max(int(math.floor((cx - ox) / px)), 0), width - 1)
        ic = min(max(height - 1 - int(math.floor((cy - oy) / px)), 0), height - 1)
        if not bool(semantic_bev.seen_mask[ic, jc]):
            return 0.0, 1.0, 1.0, 0.0, 0.0
        p_room = float(
            semantic_bev.prob[1, ic, jc]
            + semantic_bev.prob[6, ic, jc]
            + semantic_bev.prob[7, ic, jc]
        )
        p_out = float(semantic_bev.prob[0, ic, jc] + semantic_bev.prob[2, ic, jc])
        return (
            p_room,
            p_out,
            float(semantic_bev.entropy[ic, jc]),
            float(semantic_bev.margin[ic, jc]),
            1.0,
        )

    i_in = gi.ravel()[inside]
    j_in = gj.ravel()[inside]
    seen_in = np.asarray(semantic_bev.seen_mask[i_in, j_in], dtype=bool)
    seen = float(np.mean(seen_in))
    if not np.any(seen_in):
        return 0.0, 1.0, 1.0, 0.0, seen
    si = i_in[seen_in]
    sj = j_in[seen_in]
    p_room = float(
        np.mean(
            semantic_bev.prob[1, si, sj]
            + semantic_bev.prob[6, si, sj]
            + semantic_bev.prob[7, si, sj]
        )
    )
    p_out = float(np.mean(semantic_bev.prob[0, si, sj] + semantic_bev.prob[2, si, sj]))
    ent = float(np.mean(semantic_bev.entropy[si, sj]))
    margin = float(np.mean(semantic_bev.margin[si, sj]))
    return p_room, p_out, ent, margin, seen


def _edge_per_u_semantic_support(
    p0: tuple[float, float],
    p1: tuple[float, float],
    semantic_bev: SemanticBEVBundle,
    thickness_m: float = 0.15,
    band_pad_m: float = 0.06,
) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    """Sample per-u perpendicular-max wall/opening probs, mean entropy, and u coordinates."""
    a = np.array(p0, dtype=np.float64)
    b = np.array(p1, dtype=np.float64)
    d = b - a
    length = float(np.hypot(d[0], d[1]))
    if length < 1e-4:
        return (
            np.zeros(0, dtype=np.float64),
            np.zeros(0, dtype=np.float64),
            0.5,
            np.zeros(0, dtype=np.float64),
        )
    u = d / length
    n = np.array([-u[1], u[0]], dtype=np.float64)

    height, width = semantic_bev.shape_hw
    px = max(float(semantic_bev.pixel_m), 1e-3)
    ox, oy = semantic_bev.origin_xy

    n_steps = max(3, int(math.ceil(length / px)) + 1)
    ts = np.linspace(0.0, length, n_steps)
    centers = a[None, :] + ts[:, None] * u[None, :]

    half_band = max(0.5 * thickness_m + band_pad_m, px)
    n_half = max(1, int(math.ceil(half_band / px)))
    offsets = np.linspace(-half_band, half_band, 2 * n_half + 1, dtype=np.float64)

    pts = centers[:, None, :] + offsets[None, :, None] * n[None, None, :]
    jj = np.floor((pts[:, :, 0] - ox) / px).astype(np.int32)
    ii = height - 1 - np.floor((pts[:, :, 1] - oy) / px).astype(np.int32)
    ok = (ii >= 0) & (ii < height) & (jj >= 0) & (jj < width)
    if not np.any(ok):
        return (
            np.zeros(n_steps, dtype=np.float64),
            np.zeros(n_steps, dtype=np.float64),
            0.5,
            ts,
        )

    p_wall_grid = np.zeros((n_steps, len(offsets)), dtype=np.float32)
    p_open_grid = np.zeros((n_steps, len(offsets)), dtype=np.float32)
    p_wall_grid[ok] = semantic_bev.prob[2, ii[ok], jj[ok]]
    p_open_grid[ok] = (
        semantic_bev.prob[3, ii[ok], jj[ok]]
        + semantic_bev.prob[4, ii[ok], jj[ok]]
        + semantic_bev.prob[5, ii[ok], jj[ok]]
    )
    p_wall_u = np.max(p_wall_grid, axis=1).astype(np.float64)
    p_open_u = np.max(p_open_grid, axis=1).astype(np.float64)
    mean_ent = float(np.mean(semantic_bev.entropy[ii[ok], jj[ok]]))
    return p_wall_u, p_open_u, mean_ent, ts


def _edge_semantic_support(
    p0: tuple[float, float],
    p1: tuple[float, float],
    semantic_bev: SemanticBEVBundle,
    thickness_m: float = 0.15,
    band_pad_m: float = 0.06,
) -> tuple[float, float, float]:
    """Sample mean perpendicular-max wall/opening probs and mean entropy in +/-(t/2 + pad) strip."""
    p_wall_u, p_open_u, mean_ent, _ = _edge_per_u_semantic_support(
        p0, p1, semantic_bev, thickness_m=thickness_m, band_pad_m=band_pad_m
    )
    if p_wall_u.size == 0:
        return 0.0, 0.0, mean_ent
    return float(np.mean(p_wall_u)), float(np.mean(p_open_u)), mean_ent


def _arc_to_proxy_chords(
    arc: CurvedBayArc, max_sagitta_m: float
) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    cx, cy = arc.center_xy
    t1 = math.atan2(arc.p1_xy[1] - cy, arc.p1_xy[0] - cx)
    t2 = math.atan2(arc.p2_xy[1] - cy, arc.p2_xy[0] - cx)
    sweep = (t2 - t1) % (2.0 * math.pi) if arc.ccw else (t1 - t2) % (2.0 * math.pi)
    if sweep <= 1e-4:
        return [(arc.p1_xy, arc.p2_xy)]
    cos_arg = max(-1.0, min(1.0, 1.0 - max_sagitta_m / max(arc.radius_m, 0.1)))
    max_dtheta = max(2.0 * math.acos(cos_arg), math.radians(5.0))
    k_chords = max(3, int(math.ceil(sweep / max_dtheta)))
    step = sweep / k_chords if arc.ccw else -sweep / k_chords
    pts = [
        (cx + arc.radius_m * math.cos(t1 + i * step), cy + arc.radius_m * math.sin(t1 + i * step))
        for i in range(k_chords + 1)
    ]
    pts[0] = arc.p1_xy
    pts[-1] = arc.p2_xy
    return [(pts[i], pts[i + 1]) for i in range(k_chords)]


def _in_interior_hull(xy: np.ndarray, envelope: LevelEnvelope) -> np.ndarray:
    """Test whether (N, 2) world coords fall inside unflipped interior_hull_mask."""
    n_pts = len(xy)
    if n_pts == 0:
        return np.zeros(0, dtype=bool)
    mask_hw = envelope.interior_hull_mask
    height, width = mask_hw.shape
    cell_m = max(float(envelope.hull_cell_m), 1e-6)
    col = np.floor((xy[:, 0] - envelope.hull_origin_xy[0]) / cell_m).astype(np.int32)
    row = np.floor((xy[:, 1] - envelope.hull_origin_xy[1]) / cell_m).astype(np.int32)
    in_bounds = (row >= 0) & (row < height) & (col >= 0) & (col < width)
    inside = np.zeros(n_pts, dtype=bool)
    if np.any(in_bounds):
        inside[in_bounds] = mask_hw[row[in_bounds], col[in_bounds]]
    return inside


def _query_wall_room_heights(
    xy: np.ndarray,
    normal_xy: np.ndarray,
    thickness_m: float,
    envelope: LevelEnvelope,
    config: CellPlanConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Query floor and ceiling heights on interior room side(s) clear of wall sills and soffits."""
    n_pts = len(xy)
    if n_pts == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)

    n_unit = normal_xy / max(float(np.hypot(normal_xy[0], normal_xy[1])), 1e-12)
    offset_m = 0.5 * thickness_m + max(config.wall_room_height_offset_m, float(envelope.hf_cell_m))
    pos_xy = xy + offset_m * n_unit[None, :]
    neg_xy = xy - offset_m * n_unit[None, :]

    zf_pos, zc_pos, in_pos = query_level_heights(envelope, pos_xy)
    zf_neg, zc_neg, in_neg = query_level_heights(envelope, neg_xy)
    hull_pos = _in_interior_hull(pos_xy, envelope)
    hull_neg = _in_interior_hull(neg_xy, envelope)

    fin_pos = in_pos & np.isfinite(zf_pos) & np.isfinite(zc_pos)
    fin_neg = in_neg & np.isfinite(zf_neg) & np.isfinite(zc_neg)
    ok_pos = hull_pos & fin_pos
    ok_neg = hull_neg & fin_neg

    # Fall back to finite BEV height cells where neither side falls inside interior_hull_mask.
    no_hull = ~(ok_pos | ok_neg)
    if np.any(no_hull):
        ok_pos = np.where(no_hull, fin_pos, ok_pos)
        ok_neg = np.where(no_hull, fin_neg, ok_neg)

    zf_c, zc_c, _ = query_level_heights(envelope, xy)
    zf_room = np.where(np.isfinite(zf_c), zf_c, envelope.z_floor_median_m).astype(np.float64)
    zc_room = np.where(np.isfinite(zc_c), zc_c, envelope.z_ceil_median_m).astype(np.float64)

    both = ok_pos & ok_neg
    only_pos = ok_pos & (~ok_neg)
    only_neg = ok_neg & (~ok_pos)

    zf_room = np.where(both, np.minimum(zf_pos, zf_neg), zf_room)
    zc_room = np.where(both, np.maximum(zc_pos, zc_neg), zc_room)
    zf_room = np.where(only_pos, zf_pos, zf_room)
    zc_room = np.where(only_pos, zc_pos, zc_room)
    zf_room = np.where(only_neg, zf_neg, zf_room)
    zc_room = np.where(only_neg, zc_neg, zc_room)
    return zf_room, zc_room


def _split_wall_at_height_steps(
    wall: WallSegment,
    envelope: LevelEnvelope,
    semantic_bev: SemanticBEVBundle,
    config: CellPlanConfig,
) -> list[WallSegment]:
    """Split straight WallSegment at >0.15 m ceiling/floor steps with endpoint & opening guards."""
    if wall.arc_radius_m is not None:
        return [wall]
    p1 = np.array(wall.p1_xy, dtype=np.float64)
    p2 = np.array(wall.p2_xy, dtype=np.float64)
    delta = p2 - p1
    length = float(np.hypot(delta[0], delta[1]))
    if length < 2.0 * config.min_split_end_margin_m + 0.10:
        return [wall]

    u_vec = delta / length
    n_vec = np.array([-u_vec[1], u_vec[0]], dtype=np.float64)
    n_steps = max(5, int(math.ceil(length / 0.10)) + 1)
    u_grid = np.linspace(0.0, length, n_steps)
    xy_samples = p1[None, :] + u_grid[:, None] * u_vec[None, :]
    zf, zc = _query_wall_room_heights(xy_samples, n_vec, wall.thickness_m, envelope, config)
    band_half = max(0.08, 0.5 * wall.thickness_m + config.edge_band_pad_m)
    p_open = _sample_bev_prob_strip_max(xy_samples, n_vec, semantic_bev, (3, 4, 5), band_half)
    solid_mask = p_open < config.opening_shift_prob_min
    if np.any(solid_mask) and not np.all(solid_mask):
        zf = np.interp(u_grid, u_grid[solid_mask], zf[solid_mask])
        zc = np.interp(u_grid, u_grid[solid_mask], zc[solid_mask])

    du = length / max(n_steps - 1, 1)
    win_k = max(3, int(round(config.height_step_median_window_m / max(du, 1e-3))) | 1)
    zf_smooth = ndimage.median_filter(zf, size=win_k, mode="nearest")
    zc_smooth = ndimage.median_filter(zc, size=win_k, mode="nearest")

    dz_c = np.abs(np.diff(zc_smooth))
    dz_f = np.abs(np.diff(zf_smooth))
    raw_steps = np.flatnonzero(
        (dz_c > config.height_step_split_m) | (dz_f > config.height_step_split_m)
    )
    if raw_steps.size == 0:
        return [wall]

    split_us: list[float] = [0.0]

    for step_idx in raw_steps:
        u_cand = float(0.5 * (u_grid[step_idx] + u_grid[step_idx + 1]))
        # Guard 2: shift any step landing inside a semantic opening to the nearer solid jamb.
        if float(p_open[step_idx]) >= config.opening_shift_prob_min:
            left_solid = [
                k
                for k in range(step_idx, -1, -1)
                if float(p_open[k]) < config.opening_shift_prob_min
            ]
            right_solid = [
                k
                for k in range(step_idx + 1, n_steps)
                if float(p_open[k]) < config.opening_shift_prob_min
            ]
            cands: list[float] = []
            if left_solid:
                cands.append(float(u_grid[left_solid[0]]))
            if right_solid:
                cands.append(float(u_grid[right_solid[0]]))
            if cands:
                u_cand = min(cands, key=lambda u_v: abs(u_v - u_cand))

        # Guard 1: never create split slivers < min_split_end_margin_m from ends/prior split.
        if (
            u_cand - split_us[-1] >= config.min_split_end_margin_m
            and length - u_cand >= config.min_split_end_margin_m
        ):
            split_us.append(u_cand)

    split_us.append(length)
    if len(split_us) <= 2:
        return [wall]

    def _span_heights(ua: float, ub: float) -> tuple[float, float]:
        in_piece = (u_grid >= ua) & (u_grid <= ub)
        z_bot = float(np.median(zf_smooth[in_piece])) if np.any(in_piece) else wall.z_bottom_m
        z_top = float(np.median(zc_smooth[in_piece])) if np.any(in_piece) else wall.z_top_m
        if z_top <= z_bot + 0.20:
            return wall.z_bottom_m, wall.z_top_m
        return z_bot, z_top

    raw_spans: list[tuple[float, float, float, float]] = []
    for k in range(len(split_us) - 1):
        ua, ub = split_us[k], split_us[k + 1]
        z_bot, z_top = _span_heights(ua, ub)
        raw_spans.append((ua, ub, z_bot, z_top))

    merged_spans: list[tuple[float, float, float, float]] = [raw_spans[0]]
    for ua, ub, z_bot, z_top in raw_spans[1:]:
        prev_ua, prev_ub, prev_bot, prev_top = merged_spans[-1]
        if (
            abs(z_bot - prev_bot) <= config.height_step_split_m
            and abs(z_top - prev_top) <= config.height_step_split_m
        ):
            comb_bot, comb_top = _span_heights(prev_ua, ub)
            merged_spans[-1] = (prev_ua, ub, comb_bot, comb_top)
        else:
            merged_spans.append((ua, ub, z_bot, z_top))

    blip_merged = True
    while blip_merged and len(merged_spans) >= 3:
        blip_merged = False
        for k_s in range(1, len(merged_spans) - 1):
            ua, ub, _, _ = merged_spans[k_s]
            if (ub - ua) < 2.0 * config.min_split_end_margin_m:
                prev_ua, _, prev_bot, prev_top = merged_spans[k_s - 1]
                _, next_ub, next_bot, next_top = merged_spans[k_s + 1]
                if (
                    abs(prev_bot - next_bot) <= config.height_step_split_m
                    and abs(prev_top - next_top) <= config.height_step_split_m
                ):
                    comb_bot, comb_top = _span_heights(prev_ua, next_ub)
                    merged_spans[k_s - 1 : k_s + 2] = [(prev_ua, next_ub, comb_bot, comb_top)]
                    blip_merged = True
                    break

    if len(merged_spans) <= 1:
        z_bot, z_top = merged_spans[0][2], merged_spans[0][3]
        return [
            WallSegment(
                wall_id=-1,
                p1_xy=wall.p1_xy,
                p2_xy=wall.p2_xy,
                thickness_m=wall.thickness_m,
                thickness_source=wall.thickness_source,
                z_bottom_m=z_bot,
                z_top_m=z_top,
                is_external=wall.is_external,
                left_face_offset_m=wall.left_face_offset_m,
                right_face_offset_m=wall.right_face_offset_m,
                arc_center_xy=None,
                arc_radius_m=None,
                arc_ccw=None,
                source_face_ids=wall.source_face_ids,
                tile_support_frac=wall.tile_support_frac,
                fit_rmse_m=wall.fit_rmse_m,
                mean_entropy=wall.mean_entropy,
            )
        ]

    pieces: list[WallSegment] = []
    for ua, ub, z_bot, z_top in merged_spans:
        pa = p1 + ua * u_vec
        pb = p1 + ub * u_vec
        pieces.append(
            WallSegment(
                wall_id=-1,
                p1_xy=(float(pa[0]), float(pa[1])),
                p2_xy=(float(pb[0]), float(pb[1])),
                thickness_m=wall.thickness_m,
                thickness_source=wall.thickness_source,
                z_bottom_m=z_bot,
                z_top_m=z_top,
                is_external=wall.is_external,
                left_face_offset_m=wall.left_face_offset_m,
                right_face_offset_m=wall.right_face_offset_m,
                arc_center_xy=None,
                arc_radius_m=None,
                arc_ccw=None,
                source_face_ids=wall.source_face_ids,
                tile_support_frac=wall.tile_support_frac,
                fit_rmse_m=wall.fit_rmse_m,
                mean_entropy=wall.mean_entropy,
            )
        )
    return pieces


def _classify_wall_junctions(
    walls: Sequence[WallSegment], join_tol_m: float = 0.02
) -> tuple[WallJunction, ...]:
    """Classify pairwise wall meetings into IFC4 L/T/X ATSTART/ATEND/ATPATH WallJunctions."""
    junctions: list[WallJunction] = []
    n_w = len(walls)

    def _priority(w: WallSegment) -> int:
        return (100 if w.is_external else 0) + int(round(w.thickness_m * 100.0))

    for i in range(n_w):
        wi = walls[i]
        a1 = np.array(wi.p1_xy, dtype=np.float64)
        a2 = np.array(wi.p2_xy, dtype=np.float64)
        da = a2 - a1
        la = float(np.hypot(da[0], da[1]))
        if la < 1e-4:
            continue
        ua = da / la

        for j in range(i + 1, n_w):
            wj = walls[j]
            b1 = np.array(wj.p1_xy, dtype=np.float64)
            b2 = np.array(wj.p2_xy, dtype=np.float64)
            db = b2 - b1
            lb = float(np.hypot(db[0], db[1]))
            if lb < 1e-4:
                continue
            ub = db / lb

            cos_ang = max(-1.0, min(1.0, abs(float(np.dot(ua, ub)))))
            ang_deg = math.degrees(math.acos(cos_ang))

            # Check endpoint-to-endpoint meetings (L-join or collinear height-step split).
            end_pairs: tuple[tuple[ConnectionEnd, np.ndarray, ConnectionEnd, np.ndarray], ...] = (
                ("ATSTART", a1, "ATSTART", b1),
                ("ATSTART", a1, "ATEND", b2),
                ("ATEND", a2, "ATSTART", b1),
                ("ATEND", a2, "ATEND", b2),
            )
            matched_ep = False
            for ea, pa, eb, pb in end_pairs:
                if float(np.hypot(*(pa - pb))) <= join_tol_m:
                    mid = 0.5 * (pa + pb)
                    junctions.append(
                        WallJunction(
                            junction_id=len(junctions),
                            wall_a_id=wi.wall_id,
                            end_a=ea,
                            wall_b_id=wj.wall_id,
                            end_b=eb,
                            kind="L",
                            xy_m=(float(mid[0]), float(mid[1])),
                            angle_deg=ang_deg if ang_deg > 1e-3 else 180.0,
                            priority_a=_priority(wi),
                            priority_b=_priority(wj),
                        )
                    )
                    matched_ep = True
                    break
            if matched_ep:
                continue

            if ang_deg < 3.0:
                continue

            # Compute exact line-line intersection for T and X junctions.
            denom = da[0] * db[1] - da[1] * db[0]
            if abs(denom) < 1e-9:
                continue
            diff = b1 - a1
            t = float((diff[0] * db[1] - diff[1] * db[0]) / denom)
            u = float((diff[0] * da[1] - diff[1] * da[0]) / denom)
            t_tol_a = (join_tol_m + wj.thickness_m * 0.5) / la
            t_tol_b = (join_tol_m + wi.thickness_m * 0.5) / lb

            if -t_tol_a <= t <= 1.0 + t_tol_a and -t_tol_b <= u <= 1.0 + t_tol_b:
                ix = a1 + np.clip(t, 0.0, 1.0) * da
                end_a: ConnectionEnd = (
                    "ATSTART" if t <= t_tol_a else ("ATEND" if t >= 1.0 - t_tol_a else "ATPATH")
                )
                end_b: ConnectionEnd = (
                    "ATSTART" if u <= t_tol_b else ("ATEND" if u >= 1.0 - t_tol_b else "ATPATH")
                )
                kind: JunctionKind
                if end_a == "ATPATH" and end_b == "ATPATH":
                    kind = "X"
                elif end_a == "ATPATH" or end_b == "ATPATH":
                    kind = "T"
                else:
                    kind = "L"
                junctions.append(
                    WallJunction(
                        junction_id=len(junctions),
                        wall_a_id=wi.wall_id,
                        end_a=end_a,
                        wall_b_id=wj.wall_id,
                        end_b=end_b,
                        kind=kind,
                        xy_m=(float(ix[0]), float(ix[1])),
                        angle_deg=ang_deg,
                        priority_a=_priority(wi),
                        priority_b=_priority(wj),
                    )
                )

    return tuple(junctions)


def _cleanup_sliver_components(
    arrangement: PlanarArrangement,
    active_cells: np.ndarray,
    active_edges: np.ndarray,
    edge_hysac_cov: np.ndarray,
    envelope: LevelEnvelope,
    config: CellPlanConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Merge open <min_room_area_m2 slivers into larger rooms and drop closed wall-core pockets."""
    cells_on = active_cells.copy()
    edges_on = active_edges.copy()
    n_c = len(arrangement.cells)
    if n_c == 0 or not np.any(cells_on):
        return cells_on, edges_on

    cam_xy = envelope.camera_origins_xy
    for _ in range(8):
        adj: dict[int, list[int]] = defaultdict(list)
        for edge in arrangement.edges:
            if edges_on[edge.edge_id]:
                continue
            cl, cr = edge.cell_left, edge.cell_right
            if cl >= 0 and cr >= 0 and cells_on[cl] and cells_on[cr]:
                adj[cl].append(cr)
                adj[cr].append(cl)

        comp_of = np.full(n_c, -1, dtype=np.int32)
        comps: list[list[int]] = []
        comp_areas: list[float] = []
        comp_diams: list[float] = []
        for cid in range(n_c):
            if not cells_on[cid] or comp_of[cid] >= 0:
                continue
            comp_id = len(comps)
            stack = [cid]
            comp_of[cid] = comp_id
            members: list[int] = []
            while stack:
                cur = stack.pop()
                members.append(cur)
                for nb in adj[cur]:
                    if comp_of[nb] < 0:
                        comp_of[nb] = comp_id
                        stack.append(nb)
            comps.append(members)
            comp_areas.append(float(sum(arrangement.cells[m].area_m2 for m in members)))
            comp_diams.append(_component_inscribed_diam_m(members, arrangement))

        comp_valid = [
            (
                comp_areas[i] >= config.min_room_area_m2
                and comp_diams[i] >= config.min_room_inscribed_diam_m
            )
            for i in range(len(comps))
        ]

        changed = False
        for comp_id, members in enumerate(comps):
            if comp_valid[comp_id]:
                continue
            has_cam = any(
                _point_in_polygon(float(cam[0]), float(cam[1]), arrangement.cells[m].polygon_xy)
                for m in members
                for cam in cam_xy
            )
            if (
                has_cam
                and comp_areas[comp_id] >= config.min_camera_cell_area_m2
                and comp_diams[comp_id] >= config.min_room_inscribed_diam_m
            ):
                continue

            shared_by_nb: dict[int, list[tuple[int, float]]] = defaultdict(list)
            for edge in arrangement.edges:
                if not edges_on[edge.edge_id] or edge.arc_group_id is not None:
                    continue
                c_l = int(comp_of[edge.cell_left]) if edge.cell_left >= 0 else -1
                c_r = int(comp_of[edge.cell_right]) if edge.cell_right >= 0 else -1
                if c_l == comp_id and c_r >= 0 and c_r != comp_id:
                    nb_id = c_r
                elif c_r == comp_id and c_l >= 0 and c_l != comp_id:
                    nb_id = c_l
                else:
                    continue
                if comp_valid[nb_id]:
                    shared_by_nb[nb_id].append((edge.edge_id, edge.length_m))

            merge_cands: list[tuple[float, float, int]] = []
            for nb_id, elist in shared_by_nb.items():
                max_cov = max(float(edge_hysac_cov[eid]) for eid, _ in elist)
                if max_cov < config.sliver_merge_max_hysac_cov:
                    tot_len = sum(elen for _, elen in elist)
                    merge_cands.append((max_cov, -tot_len, nb_id))

            if merge_cands:
                merge_cands.sort()
                best_nb = merge_cands[0][2]
                for eid, _ in shared_by_nb[best_nb]:
                    edges_on[eid] = False
                changed = True
                break

            comp_set = set(members)
            for m in members:
                cells_on[m] = False
            for edge in arrangement.edges:
                if edge.cell_left in comp_set or edge.cell_right in comp_set:
                    in_l = edge.cell_left >= 0 and bool(cells_on[edge.cell_left])
                    in_r = edge.cell_right >= 0 and bool(cells_on[edge.cell_right])
                    edges_on[edge.edge_id] = in_l != in_r
            changed = True
            break

        if not changed:
            break

    return cells_on, edges_on


def _component_inscribed_diam_m(
    members: Sequence[int],
    arrangement: PlanarArrangement,
) -> float:
    """Compute maximum inscribed circle diameter (m) of a connected component of cells."""
    try:
        from shapely import maximum_inscribed_circle
        from shapely.geometry import Polygon as ShapelyPolygon
        from shapely.ops import unary_union

        polys = []
        for m in members:
            pts = arrangement.cells[m].polygon_xy
            if len(pts) >= 3:
                poly = ShapelyPolygon(pts)
                if not poly.is_valid:
                    poly = poly.buffer(0.0)
                if not poly.is_empty and poly.area > 1e-6:
                    polys.append(poly)
        if not polys:
            return 0.0
        merged = unary_union(polys)
        if merged.is_empty:
            return 0.0
        parts = list(merged.geoms) if hasattr(merged, "geoms") else [merged]
        best_r = 0.0
        for part in parts:
            if getattr(part, "geom_type", "") == "Polygon" and part.area > 1e-6:
                line = maximum_inscribed_circle(part, tolerance=0.01)
                if line is not None and not line.is_empty:
                    best_r = max(best_r, float(line.length))
        return 2.0 * best_r
    except Exception:
        tot_area = sum(float(arrangement.cells[m].area_m2) for m in members)
        tot_perim = 0.0
        for m in members:
            pts = arrangement.cells[m].polygon_xy
            if len(pts) >= 3:
                diffs = np.roll(pts, -1, axis=0) - pts
                tot_perim += float(np.sum(np.hypot(diffs[:, 0], diffs[:, 1])))
        return (2.0 * tot_area / tot_perim) if tot_perim > 1e-9 else 0.0


def _map_edges_to_split_walls(
    arrangement: PlanarArrangement,
    active_edges: np.ndarray,
    split_walls: Sequence[WallSegment],
    join_tol_m: float,
) -> dict[int, tuple[int, ...]]:
    """Map active arrangement edges onto post-merge/split WallSegment IDs."""
    mapped: dict[int, tuple[int, ...]] = {}
    perp_tol = join_tol_m + 0.02
    for edge in arrangement.edges:
        if not active_edges[edge.edge_id]:
            continue
        e0 = np.array(edge.p0_xy, dtype=np.float64)
        e1 = np.array(edge.p1_xy, dtype=np.float64)
        e_mid = 0.5 * (e0 + e1)
        matched: list[int] = []
        if edge.arc_group_id is not None:
            for w in split_walls:
                if w.arc_radius_m is None or w.arc_center_xy is None:
                    continue
                cx, cy = w.arc_center_xy
                r_err = abs(math.hypot(float(e_mid[0]) - cx, float(e_mid[1]) - cy) - w.arc_radius_m)
                if r_err > 0.05:
                    continue
                t1 = math.atan2(w.p1_xy[1] - cy, w.p1_xy[0] - cx)
                t2 = math.atan2(w.p2_xy[1] - cy, w.p2_xy[0] - cx)
                tm = math.atan2(float(e_mid[1]) - cy, float(e_mid[0]) - cx)
                sweep = (t2 - t1) % (2.0 * math.pi) if w.arc_ccw else (t1 - t2) % (2.0 * math.pi)
                ang_off = (tm - t1) % (2.0 * math.pi) if w.arc_ccw else (t1 - tm) % (2.0 * math.pi)
                if ang_off <= sweep + 0.05 or ang_off >= 2.0 * math.pi - 0.05:
                    matched.append(w.wall_id)
        else:
            for w in split_walls:
                if w.arc_radius_m is not None:
                    continue
                w0 = np.array(w.p1_xy, dtype=np.float64)
                w1 = np.array(w.p2_xy, dtype=np.float64)
                wd = w1 - w0
                wl = float(np.hypot(wd[0], wd[1]))
                if wl < 1e-4:
                    continue
                wu = wd / wl
                wn = np.array([-wu[1], wu[0]], dtype=np.float64)
                d0 = abs(float(np.dot(e0 - w0, wn)))
                d1 = abs(float(np.dot(e1 - w0, wn)))
                if d0 <= perp_tol and d1 <= perp_tol:
                    u0 = float(np.dot(e0 - w0, wu))
                    u1 = float(np.dot(e1 - w0, wu))
                    if min(wl, max(u0, u1)) - max(0.0, min(u0, u1)) > 0.01:
                        matched.append(w.wall_id)
        if matched:
            mapped[edge.edge_id] = tuple(matched)
    return mapped


def _trace_room_polygons(
    arrangement: PlanarArrangement,
    active_cells: np.ndarray,
    active_edges: np.ndarray,
    cell_room_probs: Sequence[float],
    envelope: LevelEnvelope,
    wall_id_by_edge: dict[int, tuple[int, ...]] | dict[int, int],
) -> tuple[RoomPolygon, ...]:
    """Group active cells connected across inactive edges and trace watertight CCW RoomPolygons."""
    n_c = len(arrangement.cells)
    if n_c == 0 or not np.any(active_cells):
        return ()

    # Build room adjacency across inactive edges (y_e == 0).
    cell_adj: dict[int, list[int]] = defaultdict(list)
    for edge in arrangement.edges:
        if active_edges[edge.edge_id]:
            continue
        cl, cr = edge.cell_left, edge.cell_right
        if cl >= 0 and cr >= 0 and active_cells[cl] and active_cells[cr]:
            cell_adj[cl].append(cr)
            cell_adj[cr].append(cl)

    visited = np.zeros(n_c, dtype=bool)
    rooms: list[RoomPolygon] = []
    cam_xy = envelope.camera_origins_xy

    for cid in range(n_c):
        if not active_cells[cid] or visited[cid]:
            continue
        comp: list[int] = []
        stack = [cid]
        visited[cid] = True
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for nb in cell_adj[cur]:
                if not visited[nb]:
                    visited[nb] = True
                    stack.append(nb)

        comp_set = set(comp)
        # Directed boundary half-edges of this room component (interior on left).
        boundary_next: dict[int, list[int]] = defaultdict(list)
        bound_wall_ids: set[int] = set()
        for edge in arrangement.edges:
            in_l = edge.cell_left in comp_set
            in_r = edge.cell_right in comp_set
            if in_l and not in_r:
                boundary_next[edge.v0].append(edge.v1)
                if edge.edge_id in wall_id_by_edge:
                    mapped_wids = wall_id_by_edge[edge.edge_id]
                    if isinstance(mapped_wids, tuple):
                        bound_wall_ids.update(mapped_wids)
                    else:
                        bound_wall_ids.add(mapped_wids)
            elif in_r and not in_l:
                boundary_next[edge.v1].append(edge.v0)
                if edge.edge_id in wall_id_by_edge:
                    mapped_wids = wall_id_by_edge[edge.edge_id]
                    if isinstance(mapped_wids, tuple):
                        bound_wall_ids.update(mapped_wids)
                    else:
                        bound_wall_ids.add(mapped_wids)

        # Trace simple boundary loops using leftmost-turn selection at pinch vertices.
        used_he: set[tuple[int, int]] = set()
        loops: list[tuple[float, np.ndarray]] = []
        verts_xy = arrangement.vertices_xy

        def _pick_leftmost_next(
            prev_v: int, cur_v: int, candidates: list[int], verts: np.ndarray = verts_xy
        ) -> int:
            if len(candidates) == 1:
                return candidates[0]
            in_vec = verts[prev_v] - verts[cur_v]
            in_ang = math.atan2(float(in_vec[1]), float(in_vec[0]))
            best_t = candidates[0]
            best_turn = 1e9
            for cand_v in candidates:
                out_vec = verts[cand_v] - verts[cur_v]
                out_ang = math.atan2(float(out_vec[1]), float(out_vec[0]))
                # Smallest positive CW angle from incoming reverse vector keeps interior on left.
                turn = (in_ang - out_ang) % (2.0 * math.pi)
                if turn < 1e-9:
                    turn = 2.0 * math.pi
                if turn < best_turn:
                    best_turn = turn
                    best_t = cand_v
            return best_t

        for start_v, targets in boundary_next.items():
            for nxt_v in targets:
                if (start_v, nxt_v) in used_he:
                    continue
                loop_vs = [start_v]
                pos_in_loop: dict[int, int] = {start_v: 0}
                used_he.add((start_v, nxt_v))
                prev_v = start_v
                cur = nxt_v
                while cur != start_v and len(loop_vs) <= len(arrangement.edges) * 2 + 4:
                    if cur in pos_in_loop:
                        split_idx = pos_in_loop[cur]
                        sub_vs = loop_vs[split_idx:]
                        if len(sub_vs) >= 3:
                            sub_poly = verts_xy[sub_vs]
                            loops.append((_polygon_signed_area(sub_poly), sub_poly.copy()))
                        for drop_v in loop_vs[split_idx + 1 :]:
                            pos_in_loop.pop(drop_v, None)
                        loop_vs = loop_vs[: split_idx + 1]
                    else:
                        pos_in_loop[cur] = len(loop_vs)
                        loop_vs.append(cur)
                    cands = [t for t in boundary_next.get(cur, ()) if (cur, t) not in used_he]
                    if not cands:
                        break
                    nxt = _pick_leftmost_next(prev_v, cur, cands)
                    used_he.add((cur, nxt))
                    prev_v = cur
                    cur = nxt
                if cur == start_v and len(loop_vs) >= 3:
                    poly = verts_xy[loop_vs]
                    loops.append((_polygon_signed_area(poly), poly.copy()))

        if not loops:
            continue
        pos_loops = [(a, p) for a, p in loops if a > 1e-4]
        if not pos_loops:
            continue
        ext_area, ext_poly = max(pos_loops, key=lambda loop_pair: loop_pair[0])
        holes = tuple(p for a, p in loops if a < -1e-4)
        total_area = float(sum(arrangement.cells[c].area_m2 for c in comp))
        if total_area < 0.25:
            continue

        diffs = np.roll(ext_poly, -1, axis=0) - ext_poly
        perim = float(np.sum(np.hypot(diffs[:, 0], diffs[:, 1])))

        # Per-room z_floor / z_ceil from LevelEnvelope at cell centroids.
        centroids = np.array([arrangement.cells[c].centroid_xy for c in comp], dtype=np.float64)
        zf_c, zc_c, _ = query_level_heights(envelope, centroids)
        zf_val = (
            float(np.median(zf_c[np.isfinite(zf_c)]))
            if np.any(np.isfinite(zf_c))
            else envelope.z_floor_median_m
        )
        zc_val = (
            float(np.median(zc_c[np.isfinite(zc_c)]))
            if np.any(np.isfinite(zc_c))
            else envelope.z_ceil_median_m
        )

        cam_count = 0
        for cam in cam_xy:
            if _point_in_polygon(float(cam[0]), float(cam[1]), ext_poly):
                cam_count += 1

        mean_rp = float(
            sum(cell_room_probs[c] * arrangement.cells[c].area_m2 for c in comp)
            / max(total_area, 1e-6)
        )
        room_id = len(rooms)
        rooms.append(
            RoomPolygon(
                room_id=room_id,
                name=f"Room_{room_id + 1:02d}",
                exterior_xy=ext_poly,
                holes_xy=holes,
                area_m2=total_area,
                perimeter_m=perim,
                z_floor_m=zf_val,
                z_ceil_m=zc_val,
                bounding_wall_ids=tuple(sorted(bound_wall_ids)),
                seeded_by_cameras=cam_count > 0,
                camera_count=cam_count,
                mean_room_prob=mean_rp,
            )
        )

    return tuple(rooms)


def solve_cellplan_milp(
    faces: Sequence[WallFaceCandidate],
    arcs: Sequence[CurvedBayArc],
    semantic_bev: SemanticBEVBundle,
    envelope: LevelEnvelope,
    *,
    voxel_field: object | None = None,
    config: CellPlanConfig | None = None,
    panorama_priors: Sequence[PanoramaOpeningPrior] = (),
    edge_diagnostics: list[tuple[tuple[float, float], tuple[float, float], float]] | None = None,
    edge_decisions_out: list[dict[str, object]] | None = None,
) -> WallTopologyGraph:
    """Build 2D vector arrangement, solve HiGHS MILP, and emit watertight WallTopologyGraph."""
    cfg = config if config is not None else CellPlanConfig()
    if semantic_bev.level_id != envelope.level_id:
        raise ValueError(
            f"Level mismatch: semantic_bev.level_id={semantic_bev.level_id} "
            f"!= envelope.level_id={envelope.level_id}"
        )

    # 1. Consolidate paired/unpaired HYSAC faces into single centerlines + K-chord arc proxies.
    segments_xy: list[tuple[tuple[float, float], tuple[float, float]]] = []
    seg_thickness_m: list[float] = []
    arc_groups: list[int | None] = []
    seg_meta: list[dict[str, object]] = []

    centerlines = consolidate_wall_centerlines(
        faces,
        voxel_field,  # type: ignore[arg-type]
        semantic_bev,
        config=HysacConfig(),
        default_exterior_thickness_m=cfg.default_exterior_thickness_m,
        default_interior_thickness_m=cfg.default_interior_thickness_m,
    )
    for cl in centerlines:
        segments_xy.append((cl.p1_xy, cl.p2_xy))
        seg_thickness_m.append(cl.thickness_m)
        arc_groups.append(None)
        seg_meta.append(
            {
                "thickness_m": cl.thickness_m,
                "left_face_offset_m": cl.left_face_offset_m,
                "right_face_offset_m": cl.right_face_offset_m,
                "thickness_source": cl.thickness_source,
                "source_face_ids": cl.source_face_ids,
                "tile_support_frac": cl.tile_support_frac,
                "fit_rmse_m": cl.fit_rmse_m,
                "orig_p1": np.array(cl.p1_xy, dtype=np.float64),
                "orig_p2": np.array(cl.p2_xy, dtype=np.float64),
            }
        )

    arc_by_group: dict[int, CurvedBayArc] = {}
    for arc in arcs:
        ag_id = arc.arc_id
        arc_by_group[ag_id] = arc
        chords = _arc_to_proxy_chords(arc, cfg.arc_max_sagitta_proxy_m)
        for cp1, cp2 in chords:
            segments_xy.append((cp1, cp2))
            seg_thickness_m.append(arc.thickness_m)
            arc_groups.append(ag_id)
            seg_meta.append(
                {
                    "thickness_m": arc.thickness_m,
                    "left_face_offset_m": 0.5 * arc.thickness_m,
                    "right_face_offset_m": -0.5 * arc.thickness_m,
                    "thickness_source": arc.thickness_source,
                    "source_face_ids": (),
                    "tile_support_frac": 0.90,
                    "fit_rmse_m": arc.fit_rmse_m,
                    "orig_p1": np.array(cp1, dtype=np.float64),
                    "orig_p2": np.array(cp2, dtype=np.float64),
                }
            )

    ext_segments_xy = _extend_segments_to_first_crossing(
        segments_xy,
        seg_thickness_m,
        arc_groups,
        semantic_bev,
        envelope,
        cfg,
    )
    ext_segments_xy, connector_records = _append_step_jog_connectors(
        ext_segments_xy,
        seg_thickness_m,
        arc_groups,
        cfg,
    )
    for conn_meta in connector_records:
        seg_meta.append(conn_meta)
        arc_groups.append(None)
    arrangement = build_exact_2d_arrangement(
        ext_segments_xy,
        extend_m=0.0,
        snap_tol_m=cfg.snap_tol_m,
        sliver_area_m2=cfg.sliver_area_m2,
        arc_groups=arc_groups,
    )
    n_cells = len(arrangement.cells)
    n_edges = len(arrangement.edges)

    if n_cells == 0 or n_edges == 0:
        partial_walls: list[WallSegment] = []
        if cfg.retain_open_bay_walls:
            for cl in centerlines:
                cl_len = float(math.hypot(cl.p2_xy[0] - cl.p1_xy[0], cl.p2_xy[1] - cl.p1_xy[1]))
                if (
                    len(cl.source_face_ids) == 0
                    or cl_len < cfg.open_span_min_length_m
                    or cl.tile_support_frac < cfg.open_span_min_hysac_cov
                ):
                    continue
                p0_arr = np.asarray(cl.p1_xy, dtype=np.float64)
                p1_arr = np.asarray(cl.p2_xy, dtype=np.float64)
                e_vec = p1_arr - p0_arr
                e_norm = np.array([-e_vec[1] / cl_len, e_vec[0] / cl_len], dtype=np.float64)
                pts_edge = np.vstack(
                    (p0_arr + 0.25 * e_vec, p0_arr + 0.50 * e_vec, p0_arr + 0.75 * e_vec)
                )
                zf_m, zc_m = _query_wall_room_heights(
                    pts_edge, e_norm, cl.thickness_m, envelope, cfg
                )
                z_bot = (
                    float(np.median(zf_m))
                    if np.any(np.isfinite(zf_m))
                    else envelope.z_floor_median_m
                )
                z_top = (
                    float(np.median(zc_m))
                    if np.any(np.isfinite(zc_m))
                    else envelope.z_ceil_median_m
                )
                if z_top <= z_bot + 0.20:
                    z_bot, z_top = envelope.z_floor_median_m, envelope.z_ceil_median_m
                _, _, e_ent, _ = _edge_per_u_semantic_support(
                    cl.p1_xy,
                    cl.p2_xy,
                    semantic_bev,
                    thickness_m=cl.thickness_m,
                    band_pad_m=cfg.edge_band_pad_m,
                )
                partial_walls.append(
                    WallSegment(
                        wall_id=len(partial_walls),
                        p1_xy=cl.p1_xy,
                        p2_xy=cl.p2_xy,
                        thickness_m=cl.thickness_m,
                        thickness_source=cl.thickness_source,
                        z_bottom_m=z_bot,
                        z_top_m=z_top,
                        is_external=True,
                        left_face_offset_m=cl.left_face_offset_m,
                        right_face_offset_m=cl.right_face_offset_m,
                        arc_center_xy=None,
                        arc_radius_m=None,
                        arc_ccw=None,
                        source_face_ids=cl.source_face_ids,
                        tile_support_frac=cl.tile_support_frac,
                        fit_rmse_m=cl.fit_rmse_m,
                        mean_entropy=float(e_ent),
                    )
                )
        partial_juncs = (
            _classify_wall_junctions(partial_walls, join_tol_m=cfg.join_tol_m)
            if partial_walls
            else ()
        )
        med_p_rmse = (
            float(np.median([w.fit_rmse_m for w in partial_walls])) if partial_walls else 0.0
        )
        return WallTopologyGraph(
            schema_version="1.0",
            level_id=envelope.level_id,
            label=envelope.label,
            local_origin_shift=semantic_bev.local_origin_shift,
            walls=tuple(partial_walls),
            junctions=partial_juncs,
            openings=(),
            rooms=(),
            face_candidates=tuple(faces),
            milp_status=0,
            milp_mip_gap=0.0,
            milp_cell_count=0,
            milp_solve_s=0.0,
            median_wall_rmse_m=med_p_rmse,
            warnings=("EMPTY_ARRANGEMENT",),
            z_floor_median_m=float(envelope.z_floor_median_m),
            z_ceil_median_m=float(envelope.z_ceil_median_m),
        )

    # 2. Build uncertainty-weighted cell data terms, outer-margin clamp, and room anchors.
    n_vars = n_cells + n_edges
    cost_vec = np.zeros(n_vars, dtype=np.float64)
    lb = np.zeros(n_vars, dtype=np.float64)
    ub = np.ones(n_vars, dtype=np.float64)
    cell_room_probs: list[float] = []
    cell_ents: list[float] = []
    cell_seen_fracs: list[float] = []

    for cell in arrangement.cells:
        p_room, p_out, ent, margin, seen = _cell_semantic_stats(cell, semantic_bev)
        cell_room_probs.append(p_room)
        cell_ents.append(ent)
        cell_seen_fracs.append(seen)
        if seen > 0.0:
            conf = (1.0 - ent) * (0.5 + 0.5 * margin) * seen
            cost_vec[cell.cell_id] = -cell.area_m2 * conf * (p_room - p_out)
        else:
            cost_vec[cell.cell_id] = 0.1 * cell.area_m2

    # Hard camera-origin room seeding on HYBRID_PANORAMAS / structured stations.
    for cam in envelope.camera_origins_xy:
        cx, cy = float(cam[0]), float(cam[1])
        for cell in arrangement.cells:
            if _point_in_polygon(cx, cy, cell.polygon_xy):
                if cell.area_m2 >= cfg.min_camera_cell_area_m2:
                    lb[cell.cell_id] = 1.0
                else:
                    cost_vec[cell.cell_id] -= 5.0 * max(cell.area_m2, 1.0)
                break

    # Hard-clamp unseeded outer-margin, unscanned, or sparsely-seen small sliver cells to OUTSIDE.
    for cell in arrangement.cells:
        cid = cell.cell_id
        if lb[cid] < 0.5 and (
            cell_seen_fracs[cid] < cfg.outer_unseen_frac_max
            or (
                cell.area_m2 < cfg.small_cell_area_m2
                and cell_seen_fracs[cid] < cfg.small_cell_min_seen_frac
            )
        ):
            ub[cid] = 0.0

    # Soft interior room anchors for unified scans without camera origins.
    if len(envelope.camera_origins_xy) == 0:
        for cell in arrangement.cells:
            cid = cell.cell_id
            if (
                ub[cid] > 0.5
                and cell.area_m2 >= cfg.unified_anchor_min_area_m2
                and cell_seen_fracs[cid] >= cfg.unified_anchor_min_seen_frac
                and cell_room_probs[cid] >= cfg.unified_anchor_min_room_prob
                and cell_ents[cid] <= cfg.unified_anchor_max_entropy
            ):
                cost_vec[cid] -= cfg.unified_anchor_bonus * cell.area_m2

    # 3. Thickness-band perpendicular-max semantic + HYSAC edge wall costs.
    edge_entropies = np.zeros(n_edges, dtype=np.float64)
    edge_hysac_cov = np.zeros(n_edges, dtype=np.float64)
    edge_best_sid: dict[int, int] = {}

    for edge in arrangement.edges:
        best_cov = 0.0
        best_ov = -1.0
        best_sid = -1
        max_thick = cfg.default_edge_thickness_m
        ep0 = np.array(edge.p0_xy, dtype=np.float64)
        ep1 = np.array(edge.p1_xy, dtype=np.float64)
        ed = ep1 - ep0
        e_len = max(edge.length_m, 1e-6)
        eu = ed / e_len
        sid_spans: list[tuple[float, float, float]] = []
        for sid in edge.source_segment_ids:
            max_thick = max(max_thick, float(seg_meta[sid]["thickness_m"]))
            op1 = seg_meta[sid]["orig_p1"]
            op2 = seg_meta[sid]["orig_p2"]
            u1 = float(np.dot(op1 - ep0, eu))  # type: ignore[operator]
            u2 = float(np.dot(op2 - ep0, eu))  # type: ignore[operator]
            sup_s = float(seg_meta[sid]["tile_support_frac"])
            sid_spans.append((min(u1, u2), max(u1, u2), sup_s))
            ov = max(0.0, min(e_len, max(u1, u2)) - max(0.0, min(u1, u2))) / e_len
            if ov > best_ov or best_sid < 0:
                best_ov = ov
                best_sid = sid
            best_cov = max(best_cov, ov * sup_s)
        edge_hysac_cov[edge.edge_id] = best_cov
        if best_sid >= 0:
            edge_best_sid[edge.edge_id] = best_sid
        edge_thick = (
            float(seg_meta[best_sid]["thickness_m"])
            if best_sid >= 0 and best_ov > 0.0
            else max_thick
        )

        p_wall_u, p_open_u, e_ent, ts = _edge_per_u_semantic_support(
            edge.p0_xy,
            edge.p1_xy,
            semantic_bev,
            thickness_m=edge_thick,
            band_pad_m=cfg.edge_band_pad_m,
        )
        edge_entropies[edge.edge_id] = e_ent

        if ts.size > 0:
            hysac_u = np.zeros(len(ts), dtype=np.float64)
            for u_lo_s, u_hi_s, sup_s in sid_spans:
                in_s = (ts >= u_lo_s - 0.02) & (ts <= u_hi_s + 0.02)
                if np.any(in_s):
                    hysac_u[in_s] = np.maximum(hysac_u[in_s], sup_s)

            i_pano_u = np.zeros(len(ts), dtype=np.float64)
            for prior in panorama_priors:
                pr1 = np.array(prior.p1_xy, dtype=np.float64)
                pr2 = np.array(prior.p2_xy, dtype=np.float64)
                mid_pr = 0.5 * (pr1 + pr2)
                t_pr = float(np.dot(mid_pr - ep0, eu))
                if 0.0 <= t_pr <= e_len:
                    d_pr = float(np.hypot(*(mid_pr - (ep0 + t_pr * eu))))
                    if d_pr <= 0.20:
                        pu1 = float(np.dot(pr1 - ep0, eu))
                        pu2 = float(np.dot(pr2 - ep0, eu))
                        if abs(pu2 - pu1) < 0.05:
                            i_pano_u[:] = 1.0
                        else:
                            in_p = (ts >= min(pu1, pu2) - 0.02) & (ts <= max(pu1, pu2) + 0.02)
                            i_pano_u[in_p] = 1.0

            s_solid_u = cfg.solid_sem_weight * p_wall_u + cfg.solid_hysac_weight * hysac_u
            s_open_u = cfg.open_sem_weight * p_open_u + cfg.pano_open_weight * i_pano_u
            s_wall = float(np.mean(np.clip(np.maximum(s_solid_u, s_open_u), 0.0, 1.0)))
        else:
            s_wall = 0.0

        cost_vec[n_cells + edge.edge_id] = (
            cfg.edge_cost_scale * edge.length_m * (cfg.tau_edge - s_wall)
        )
        if edge_diagnostics is not None:
            edge_diagnostics.append(
                (edge.p0_xy, edge.p1_xy, float(cost_vec[n_cells + edge.edge_id]))
            )

    strong_open_edges: set[int] = set()
    if cfg.retain_open_bay_walls:
        vert_deg: dict[int, int] = defaultdict(int)
        for edge in arrangement.edges:
            vert_deg[edge.v0] += 1
            vert_deg[edge.v1] += 1
        h_bev, w_bev = semantic_bev.shape_hw
        ox_b, oy_b = semantic_bev.origin_xy
        px_b = semantic_bev.pixel_m
        for edge in arrangement.edges:
            if edge.arc_group_id is not None:
                continue
            eid = edge.edge_id
            bsid = edge_best_sid.get(eid, -1)
            has_src_face = bsid >= 0 and bool(seg_meta[bsid]["source_face_ids"])
            if not (
                has_src_face
                and edge.length_m >= cfg.open_span_min_length_m
                and edge_hysac_cov[eid] >= cfg.open_span_min_hysac_cov
                and cost_vec[n_cells + eid] < 0.0
                and (vert_deg[edge.v0] >= 2 or vert_deg[edge.v1] >= 2)
            ):
                continue
            # Require interior room evidence on at least one side (drops detached outdoor faces).
            ep0 = np.array(edge.p0_xy, dtype=np.float64)
            ep1 = np.array(edge.p1_xy, dtype=np.float64)
            ed = ep1 - ep0
            en = np.array([-ed[1], ed[0]], dtype=np.float64) / max(edge.length_m, 1e-6)
            probe_off = 0.5 * float(seg_meta[bsid]["thickness_m"]) + 0.25
            t_samples = np.linspace(0.15, 0.85, 7)
            base_pts = ep0[None, :] + t_samples[:, None] * ed[None, :]
            has_room_side = False
            for sign in (-1.0, 1.0):
                q_pts = base_pts + (sign * probe_off) * en[None, :]
                jj = np.floor((q_pts[:, 0] - ox_b) / px_b).astype(np.int64)
                ii = h_bev - 1 - np.floor((q_pts[:, 1] - oy_b) / px_b).astype(np.int64)
                ok = (ii >= 0) & (ii < h_bev) & (jj >= 0) & (jj < w_bev)
                if np.any(ok):
                    p_rm = float(np.mean(semantic_bev.prob[1, ii[ok], jj[ok]]))
                    p_ot = float(np.mean(semantic_bev.prob[0, ii[ok], jj[ok]]))
                    if p_rm >= 0.35 and p_rm > p_ot:
                        has_room_side = True
                        break
            if has_room_side:
                strong_open_edges.add(eid)

    # 4. Sparse HiGHS constraints: watertight boundary coupling + curved arc equality.
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    c_lb: list[float] = []
    c_ub: list[float] = []
    row_id = 0

    for edge in arrangement.edges:
        y_col = n_cells + edge.edge_id
        cl, cr = edge.cell_left, edge.cell_right
        allow_open = (edge.arc_group_id is not None) or (edge.edge_id in strong_open_edges)
        if cl >= 0 and cr >= 0:
            # x_cl - x_cr - y_e <= 0
            rows.extend((row_id, row_id, row_id))
            cols.extend((cl, cr, y_col))
            vals.extend((1.0, -1.0, -1.0))
            c_lb.append(-np.inf)
            c_ub.append(0.0)
            row_id += 1
            # x_cr - x_cl - y_e <= 0
            rows.extend((row_id, row_id, row_id))
            cols.extend((cr, cl, y_col))
            vals.extend((1.0, -1.0, -1.0))
            c_lb.append(-np.inf)
            c_ub.append(0.0)
            row_id += 1
            if not allow_open:
                # y_e - x_cl - x_cr <= 0 -> outside-outside edges stay OFF
                rows.extend((row_id, row_id, row_id))
                cols.extend((y_col, cl, cr))
                vals.extend((1.0, -1.0, -1.0))
                c_lb.append(-np.inf)
                c_ub.append(0.0)
                row_id += 1
        elif cl >= 0:
            rows.extend((row_id, row_id))
            cols.extend((cl, y_col))
            vals.extend((1.0, -1.0))
            c_lb.append(-np.inf)
            c_ub.append(0.0)
            row_id += 1
            if not allow_open:
                # y_e - x_cl <= 0
                rows.extend((row_id, row_id))
                cols.extend((y_col, cl))
                vals.extend((1.0, -1.0))
                c_lb.append(-np.inf)
                c_ub.append(0.0)
                row_id += 1
        elif cr >= 0:
            rows.extend((row_id, row_id))
            cols.extend((cr, y_col))
            vals.extend((1.0, -1.0))
            c_lb.append(-np.inf)
            c_ub.append(0.0)
            row_id += 1
            if not allow_open:
                # y_e - x_cr <= 0
                rows.extend((row_id, row_id))
                cols.extend((y_col, cr))
                vals.extend((1.0, -1.0))
                c_lb.append(-np.inf)
                c_ub.append(0.0)
                row_id += 1
        elif not allow_open:
            ub[y_col] = 0.0

    # Equality tie for K-chord proxy edges sharing an arc_group_id.
    edges_by_arc: dict[int, list[int]] = defaultdict(list)
    for edge in arrangement.edges:
        if edge.arc_group_id is not None:
            edges_by_arc[edge.arc_group_id].append(edge.edge_id)
    for eids in edges_by_arc.values():
        if len(eids) < 2:
            continue
        base_col = n_cells + eids[0]
        for other_eid in eids[1:]:
            rows.extend((row_id, row_id))
            cols.extend((n_cells + other_eid, base_col))
            vals.extend((1.0, -1.0))
            c_lb.append(0.0)
            c_ub.append(0.0)
            row_id += 1

    a_mat = sparse.csc_matrix((vals, (rows, cols)), shape=(row_id, n_vars))
    t_solve0 = time.perf_counter()
    milp_res = optimize.milp(
        c=cost_vec,
        integrality=np.ones(n_vars, dtype=np.int8),
        bounds=optimize.Bounds(lb, ub),
        constraints=optimize.LinearConstraint(a_mat, np.array(c_lb), np.array(c_ub)),
        options={
            "presolve": True,
            "mip_rel_gap": cfg.mip_rel_gap,
            "time_limit": cfg.milp_time_limit_s,
        },
    )
    solve_s = time.perf_counter() - t_solve0
    if milp_res.status in (2, 3, 4) or milp_res.x is None:
        raise RuntimeError(f"HiGHS MILP failed with status={milp_res.status} ({milp_res.message})")

    sol = milp_res.x
    active_cells = sol[:n_cells] > 0.5
    active_edges = sol[n_cells:] > 0.5
    active_cells, active_edges = _cleanup_sliver_components(
        arrangement, active_cells, active_edges, edge_hysac_cov, envelope, cfg
    )

    # 5. Build initial WallSegments (collapsing active K-chord arcs to single curved WallSegments).
    raw_walls: list[WallSegment] = []
    emitted_arcs: set[int] = set()

    for edge in arrangement.edges:
        if not active_edges[edge.edge_id]:
            continue
        if edge.arc_group_id is not None:
            if edge.arc_group_id in emitted_arcs:
                continue
            emitted_arcs.add(edge.arc_group_id)
            arc = arc_by_group[edge.arc_group_id]
            in_l = edge.cell_left >= 0 and bool(active_cells[edge.cell_left])
            in_r = edge.cell_right >= 0 and bool(active_cells[edge.cell_right])
            is_ext = in_l != in_r
            wid = len(raw_walls)
            raw_walls.append(
                WallSegment(
                    wall_id=wid,
                    p1_xy=arc.p1_xy,
                    p2_xy=arc.p2_xy,
                    thickness_m=arc.thickness_m,
                    thickness_source=arc.thickness_source,
                    z_bottom_m=envelope.z_floor_median_m,
                    z_top_m=envelope.z_ceil_median_m,
                    is_external=is_ext,
                    left_face_offset_m=0.5 * arc.thickness_m,
                    right_face_offset_m=-0.5 * arc.thickness_m,
                    arc_center_xy=arc.center_xy,
                    arc_radius_m=arc.radius_m,
                    arc_ccw=arc.ccw,
                    source_face_ids=(),
                    tile_support_frac=0.90,
                    fit_rmse_m=arc.fit_rmse_m,
                    mean_entropy=float(edge_entropies[edge.edge_id]),
                )
            )
            continue

        in_l = edge.cell_left >= 0 and bool(active_cells[edge.cell_left])
        in_r = edge.cell_right >= 0 and bool(active_cells[edge.cell_right])
        is_ext = (in_l != in_r) or (not in_l and not in_r)

        # Pick best overlapping source segment metadata.
        best_sid = edge_best_sid.get(
            edge.edge_id, min(edge.source_segment_ids) if edge.source_segment_ids else -1
        )
        if best_sid >= 0:
            meta_s = seg_meta[best_sid]
            thickness = float(meta_s["thickness_m"])
            left_off = float(meta_s["left_face_offset_m"])
            right_off = float(meta_s["right_face_offset_m"])
            t_src: ThicknessSource = meta_s["thickness_source"]  # type: ignore[assignment]
            if not is_ext and t_src in ("prior_default", "perimeter_consensus"):
                thickness = cfg.default_interior_thickness_m
                left_off = 0.5 * thickness
                right_off = -0.5 * thickness
                t_src = "prior_default"
            src_fids: tuple[int, ...] = meta_s["source_face_ids"]  # type: ignore[assignment]
            rmse = float(meta_s["fit_rmse_m"])
            tsup = float(edge_hysac_cov[edge.edge_id])
        else:
            thickness = (
                cfg.default_exterior_thickness_m if is_ext else cfg.default_interior_thickness_m
            )
            left_off = 0.5 * thickness
            right_off = -0.5 * thickness
            t_src = "prior_default"
            src_fids = ()
            rmse = 0.0
            tsup = 0.0

        e_p0 = np.array(edge.p0_xy, dtype=np.float64)
        e_p1 = np.array(edge.p1_xy, dtype=np.float64)
        e_vec = e_p1 - e_p0
        e_len = max(float(np.hypot(e_vec[0], e_vec[1])), 1e-6)
        e_norm = np.array([-e_vec[1] / e_len, e_vec[0] / e_len], dtype=np.float64)
        pts_edge = np.vstack(
            (
                e_p0 + 0.25 * e_vec,
                e_p0 + 0.50 * e_vec,
                e_p0 + 0.75 * e_vec,
            )
        )
        zf_m, zc_m = _query_wall_room_heights(pts_edge, e_norm, thickness, envelope, cfg)
        z_bot = float(np.median(zf_m)) if np.any(np.isfinite(zf_m)) else envelope.z_floor_median_m
        z_top = float(np.median(zc_m)) if np.any(np.isfinite(zc_m)) else envelope.z_ceil_median_m
        if z_top <= z_bot + 0.20:
            z_bot, z_top = envelope.z_floor_median_m, envelope.z_ceil_median_m

        wid = len(raw_walls)
        raw_walls.append(
            WallSegment(
                wall_id=wid,
                p1_xy=edge.p0_xy,
                p2_xy=edge.p1_xy,
                thickness_m=thickness,
                thickness_source=t_src,
                z_bottom_m=z_bot,
                z_top_m=z_top,
                is_external=is_ext,
                left_face_offset_m=left_off,
                right_face_offset_m=right_off,
                arc_center_xy=None,
                arc_radius_m=None,
                arc_ccw=None,
                source_face_ids=src_fids,
                tile_support_frac=tsup,
                fit_rmse_m=rmse,
                mean_entropy=float(edge_entropies[edge.edge_id]),
            )
        )

    # 6. Post-MILP cleanup: collinear merging -> spur pruning -> height-step splitting.
    walls_merged = _merge_collinear_walls(raw_walls, cfg)
    walls_pruned = _merge_collinear_walls(_prune_dangling_spurs(walls_merged, cfg), cfg)

    split_walls: list[WallSegment] = []
    for w in walls_pruned:
        for piece in _split_wall_at_height_steps(w, envelope, semantic_bev, cfg):
            split_walls.append(
                WallSegment(
                    wall_id=len(split_walls),
                    p1_xy=piece.p1_xy,
                    p2_xy=piece.p2_xy,
                    thickness_m=piece.thickness_m,
                    thickness_source=piece.thickness_source,
                    z_bottom_m=piece.z_bottom_m,
                    z_top_m=piece.z_top_m,
                    is_external=piece.is_external,
                    left_face_offset_m=piece.left_face_offset_m,
                    right_face_offset_m=piece.right_face_offset_m,
                    arc_center_xy=piece.arc_center_xy,
                    arc_radius_m=piece.arc_radius_m,
                    arc_ccw=piece.arc_ccw,
                    source_face_ids=piece.source_face_ids,
                    tile_support_frac=piece.tile_support_frac,
                    fit_rmse_m=piece.fit_rmse_m,
                    mean_entropy=piece.mean_entropy,
                )
            )

    junctions = _classify_wall_junctions(split_walls, join_tol_m=cfg.join_tol_m)
    mapped_wall_ids_by_edge = _map_edges_to_split_walls(
        arrangement, active_edges, split_walls, cfg.join_tol_m
    )
    if edge_decisions_out is not None:
        for edge in arrangement.edges:
            eid = edge.edge_id
            bsid = edge_best_sid.get(eid, -1)
            has_src_face = bsid >= 0 and bool(seg_meta[bsid]["source_face_ids"])
            edge_decisions_out.append(
                {
                    "edge_id": int(eid),
                    "p0_xy": [round(float(edge.p0_xy[0]), 4), round(float(edge.p0_xy[1]), 4)],
                    "p1_xy": [round(float(edge.p1_xy[0]), 4), round(float(edge.p1_xy[1]), 4)],
                    "length_m": round(float(edge.length_m), 4),
                    "cost": round(float(cost_vec[n_cells + eid]), 4),
                    "hysac_cov": round(float(edge_hysac_cov[eid]), 4),
                    "has_source_face": bool(has_src_face),
                    "strong_open_span": bool(eid in strong_open_edges),
                    "milp_selected": bool(active_edges[eid]),
                    "final_wall_id": (
                        int(mapped_wall_ids_by_edge[eid][0])
                        if mapped_wall_ids_by_edge.get(eid)
                        else None
                    ),
                    "final_wall_ids": [int(w) for w in mapped_wall_ids_by_edge.get(eid, ())],
                }
            )

    rooms = _trace_room_polygons(
        arrangement, active_cells, active_edges, cell_room_probs, envelope, mapped_wall_ids_by_edge
    )
    measured_rmses = [
        w.fit_rmse_m
        for w in split_walls
        if (w.arc_radius_m is not None or len(w.source_face_ids) > 0)
    ]
    med_rmse = float(np.median(measured_rmses)) if measured_rmses else 0.0
    mip_gap = (
        float(milp_res.mip_gap)
        if hasattr(milp_res, "mip_gap") and milp_res.mip_gap is not None
        else 0.0
    )
    solve_warnings: list[str] = []
    if len(rooms) == 0 and len(split_walls) > 0:
        solve_warnings.append("INCOMPLETE_ROOM_CLOSURE")

    return WallTopologyGraph(
        schema_version="1.0",
        level_id=envelope.level_id,
        label=envelope.label,
        local_origin_shift=semantic_bev.local_origin_shift,
        walls=tuple(split_walls),
        junctions=junctions,
        openings=(),
        rooms=rooms,
        face_candidates=tuple(faces),
        milp_status=int(milp_res.status),
        milp_mip_gap=mip_gap,
        milp_cell_count=n_cells,
        milp_solve_s=solve_s,
        median_wall_rmse_m=med_rmse,
        warnings=tuple(solve_warnings),
        z_floor_median_m=float(envelope.z_floor_median_m),
        z_ceil_median_m=float(envelope.z_ceil_median_m),
    )


def _merge_collinear_walls(walls: list[WallSegment], config: CellPlanConfig) -> list[WallSegment]:
    """Merge contiguous straight walls at degree-2 vertices when dual-gate snap passes."""
    current = list(walls)
    changed = True
    while changed:
        changed = False
        # Build endpoint clusters within join_tol_m.
        ep_map: dict[tuple[int, int], list[tuple[int, int]]] = defaultdict(list)
        for idx, w in enumerate(current):
            if w.arc_radius_m is not None:
                continue
            k1 = (
                int(round(w.p1_xy[0] / config.join_tol_m)),
                int(round(w.p1_xy[1] / config.join_tol_m)),
            )
            k2 = (
                int(round(w.p2_xy[0] / config.join_tol_m)),
                int(round(w.p2_xy[1] / config.join_tol_m)),
            )
            ep_map[k1].append((idx, 0))
            ep_map[k2].append((idx, 1))

        for incident in ep_map.values():
            if len(incident) < 2:
                continue
            merged_pair = False
            for a_pos in range(len(incident)):
                for b_pos in range(a_pos + 1, len(incident)):
                    i, end_i = incident[a_pos]
                    j, end_j = incident[b_pos]
                    if i == j:
                        continue
                    wi, wj = current[i], current[j]
                    if wi.is_external != wj.is_external:
                        continue
                    if abs(wi.thickness_m - wj.thickness_m) > config.merge_max_thickness_diff_m:
                        continue

                    pi_far = np.array(wi.p2_xy if end_i == 0 else wi.p1_xy, dtype=np.float64)
                    pj_far = np.array(wj.p2_xy if end_j == 0 else wj.p1_xy, dtype=np.float64)
                    p_shared = np.array(wi.p1_xy if end_i == 0 else wi.p2_xy, dtype=np.float64)

                    v1 = p_shared - pi_far
                    v2 = pj_far - p_shared
                    l1 = float(np.hypot(v1[0], v1[1]))
                    l2 = float(np.hypot(v2[0], v2[1]))
                    if l1 < 1e-4 or l2 < 1e-4:
                        continue
                    cos_a = max(-1.0, min(1.0, float(np.dot(v1, v2) / (l1 * l2))))
                    ang_deg = math.degrees(math.acos(cos_a))

                    chord = pj_far - pi_far
                    l_chord = max(float(np.hypot(chord[0], chord[1])), 1e-6)
                    defl = (
                        abs(
                            float(
                                (p_shared[0] - pi_far[0]) * chord[1]
                                - (p_shared[1] - pi_far[1]) * chord[0]
                            )
                        )
                        / l_chord
                    )
                    if not should_snap_faces(
                        ang_deg,
                        defl,
                        max_angle_deg=config.merge_max_angle_deg,
                        max_p95_m=config.merge_max_p95_m,
                    ):
                        continue

                    avg_t = (wi.thickness_m * l1 + wj.thickness_m * l2) / (l1 + l2)
                    merged = WallSegment(
                        wall_id=wi.wall_id,
                        p1_xy=(float(pi_far[0]), float(pi_far[1])),
                        p2_xy=(float(pj_far[0]), float(pj_far[1])),
                        thickness_m=avg_t,
                        thickness_source=wi.thickness_source,
                        z_bottom_m=min(wi.z_bottom_m, wj.z_bottom_m),
                        z_top_m=max(wi.z_top_m, wj.z_top_m),
                        is_external=wi.is_external,
                        left_face_offset_m=0.5 * avg_t,
                        right_face_offset_m=-0.5 * avg_t,
                        arc_center_xy=None,
                        arc_radius_m=None,
                        arc_ccw=None,
                        source_face_ids=tuple(
                            sorted(set(wi.source_face_ids) | set(wj.source_face_ids))
                        ),
                        tile_support_frac=(wi.tile_support_frac * l1 + wj.tile_support_frac * l2)
                        / (l1 + l2),
                        fit_rmse_m=(wi.fit_rmse_m * l1 + wj.fit_rmse_m * l2) / (l1 + l2),
                        mean_entropy=(wi.mean_entropy * l1 + wj.mean_entropy * l2) / (l1 + l2),
                    )
                    hi, lo = max(i, j), min(i, j)
                    current.pop(hi)
                    current[lo] = merged
                    changed = True
                    merged_pair = True
                    break
                if merged_pair:
                    break
            if merged_pair:
                break
    return current


def _prune_dangling_spurs(walls: list[WallSegment], config: CellPlanConfig) -> list[WallSegment]:
    """Iteratively prune free-endpoint spurs < min_spur_length_m unless verified pilaster."""
    current = list(walls)
    changed = True
    while changed:
        changed = False
        tol = config.join_tol_m
        for idx, w in enumerate(current):
            if w.arc_radius_m is not None:
                continue
            length = math.hypot(w.p2_xy[0] - w.p1_xy[0], w.p2_xy[1] - w.p1_xy[1])
            if length >= config.min_spur_length_m:
                continue
            if w.thickness_m >= 0.20 and w.tile_support_frac >= 0.70:
                continue

            p1_arr = np.asarray(w.p1_xy, dtype=np.float64)
            p2_arr = np.asarray(w.p2_xy, dtype=np.float64)
            deg_p1 = 0
            deg_p2 = 0
            for j, other in enumerate(current):
                if j == idx:
                    continue
                if other.arc_radius_m is None:
                    oa = np.asarray(other.p1_xy, dtype=np.float64)
                    ob = np.asarray(other.p2_xy, dtype=np.float64)
                    if _point_to_segment_dist(p1_arr, oa, ob) <= tol:
                        deg_p1 += 1
                    if _point_to_segment_dist(p2_arr, oa, ob) <= tol:
                        deg_p2 += 1
                else:
                    for pt in (other.p1_xy, other.p2_xy):
                        if math.hypot(w.p1_xy[0] - pt[0], w.p1_xy[1] - pt[1]) <= tol:
                            deg_p1 += 1
                        if math.hypot(w.p2_xy[0] - pt[0], w.p2_xy[1] - pt[1]) <= tol:
                            deg_p2 += 1
            if deg_p1 == 0 or deg_p2 == 0:
                current.pop(idx)
                changed = True
                break
    return current


def align_duplex_perimeter_walls(
    graph_l1: WallTopologyGraph,
    graph_l2: WallTopologyGraph,
    *,
    max_angle_deg: float = 1.5,
    max_offset_m: float = 0.06,
    min_longitudinal_overlap_m: float = 0.30,
    join_tol_m: float = 0.02,
) -> WallTopologyGraph:
    """Snap overlapping L2 exterior axes onto L1 datum, re-trim corners, and rebuild rooms."""
    ext_l1 = [w for w in graph_l1.walls if w.is_external and w.arc_radius_m is None]
    if not ext_l1:
        return graph_l2

    cos_min = math.cos(math.radians(max_angle_deg))
    orig_walls = list(graph_l2.walls)
    shifts: list[np.ndarray] = [np.zeros(2, dtype=np.float64) for _ in orig_walls]
    moved_any = False

    for idx, w2 in enumerate(orig_walls):
        if not w2.is_external or w2.arc_radius_m is not None:
            continue
        p1 = np.array(w2.p1_xy, dtype=np.float64)
        p2 = np.array(w2.p2_xy, dtype=np.float64)
        d2 = p2 - p1
        l2 = float(np.hypot(d2[0], d2[1]))
        if l2 < 1e-4:
            continue
        u2 = d2 / l2

        best_shift: np.ndarray | None = None
        best_dist = max_offset_m + 1.0
        for w1 in ext_l1:
            q1 = np.array(w1.p1_xy, dtype=np.float64)
            q2 = np.array(w1.p2_xy, dtype=np.float64)
            d1 = q2 - q1
            l1 = float(np.hypot(d1[0], d1[1]))
            if l1 < 1e-4:
                continue
            u1 = d1 / l1
            if abs(float(np.dot(u1, u2))) < cos_min:
                continue
            t1 = float(np.dot(p1 - q1, u1))
            t2 = float(np.dot(p2 - q1, u1))
            ov = min(l1, max(t1, t2)) - max(0.0, min(t1, t2))
            if ov < min_longitudinal_overlap_m:
                continue
            n1 = np.array([-u1[1], u1[0]], dtype=np.float64)
            mid2 = 0.5 * (p1 + p2)
            signed_off = float(np.dot(mid2 - q1, n1))
            if abs(signed_off) <= max_offset_m and abs(signed_off) < best_dist:
                best_dist = abs(signed_off)
                best_shift = -signed_off * n1

        if best_shift is not None and float(np.hypot(best_shift[0], best_shift[1])) > 1e-6:
            shifts[idx] = best_shift
            moved_any = True

    if not moved_any:
        return graph_l2

    # Translate matched walls and re-intersect shared endpoints so corners stay watertight.
    new_pts: list[list[np.ndarray]] = [
        [
            np.array(w.p1_xy, dtype=np.float64) + shifts[i],
            np.array(w.p2_xy, dtype=np.float64) + shifts[i],
        ]
        for i, w in enumerate(orig_walls)
    ]
    endpoint_moves: list[tuple[np.ndarray, np.ndarray]] = []
    max_corner_move = max_offset_m + join_tol_m + 0.05

    for i, wi in enumerate(orig_walls):
        if wi.arc_radius_m is not None:
            continue
        for ei in (0, 1):
            pi_orig = np.array(wi.p1_xy if ei == 0 else wi.p2_xy, dtype=np.float64)
            for j in range(i + 1, len(orig_walls)):
                wj = orig_walls[j]
                if wj.arc_radius_m is not None:
                    continue
                if np.allclose(shifts[i], 0.0) and np.allclose(shifts[j], 0.0):
                    continue
                for ej in (0, 1):
                    pj_orig = np.array(wj.p1_xy if ej == 0 else wj.p2_xy, dtype=np.float64)
                    if float(np.hypot(*(pi_orig - pj_orig))) > join_tol_m:
                        continue
                    a0, a1 = new_pts[i][0], new_pts[i][1]
                    b0, b1 = new_pts[j][0], new_pts[j][1]
                    da = a1 - a0
                    db = b1 - b0
                    denom = float(da[0] * db[1] - da[1] * db[0])
                    if abs(denom) > 1e-6:
                        diff = b0 - a0
                        t_a = float(diff[0] * db[1] - diff[1] * db[0]) / denom
                        corner = a0 + t_a * da
                        if float(np.hypot(*(corner - pi_orig))) <= max_corner_move:
                            new_pts[i][ei] = corner
                            new_pts[j][ej] = corner
                            endpoint_moves.append((pi_orig, corner))
                    else:
                        mid_c = 0.5 * (new_pts[i][ei] + new_pts[j][ej])
                        new_pts[i][ei] = mid_c
                        new_pts[j][ej] = mid_c
                        endpoint_moves.append((pi_orig, mid_c))

    aligned_walls: list[WallSegment] = []
    for i, w2 in enumerate(orig_walls):
        if w2.arc_radius_m is not None:
            aligned_walls.append(w2)
            continue
        np1, np2 = new_pts[i][0], new_pts[i][1]
        if float(np.hypot(*(np2 - np1))) < 1e-4:
            aligned_walls.append(w2)
            continue
        aligned_walls.append(
            WallSegment(
                wall_id=w2.wall_id,
                p1_xy=(float(np1[0]), float(np1[1])),
                p2_xy=(float(np2[0]), float(np2[1])),
                thickness_m=w2.thickness_m,
                thickness_source=w2.thickness_source,
                z_bottom_m=w2.z_bottom_m,
                z_top_m=w2.z_top_m,
                is_external=w2.is_external,
                left_face_offset_m=w2.left_face_offset_m,
                right_face_offset_m=w2.right_face_offset_m,
                arc_center_xy=w2.arc_center_xy,
                arc_radius_m=w2.arc_radius_m,
                arc_ccw=w2.arc_ccw,
                source_face_ids=w2.source_face_ids,
                tile_support_frac=w2.tile_support_frac,
                fit_rmse_m=w2.fit_rmse_m,
                mean_entropy=w2.mean_entropy,
            )
        )

    def _remap_ring(ring: np.ndarray) -> np.ndarray:
        out = ring.copy()
        for k in range(len(out)):
            pt = out[k]
            best_d = join_tol_m
            best_new: np.ndarray | None = None
            for old_p, new_p in endpoint_moves:
                d = float(np.hypot(*(pt - old_p)))
                if d <= best_d:
                    best_d = d
                    best_new = new_p
            if best_new is not None:
                out[k] = best_new
        return out

    rebuilt_rooms: list[RoomPolygon] = []
    for room in graph_l2.rooms:
        new_ext = _remap_ring(room.exterior_xy)
        new_holes = tuple(_remap_ring(h) for h in room.holes_xy)
        area = abs(_polygon_signed_area(new_ext)) - sum(
            abs(_polygon_signed_area(h)) for h in new_holes
        )
        perim = float(
            np.sum(
                np.hypot(
                    np.diff(new_ext[:, 0], append=new_ext[0, 0]),
                    np.diff(new_ext[:, 1], append=new_ext[0, 1]),
                )
            )
        )
        rebuilt_rooms.append(
            RoomPolygon(
                room_id=room.room_id,
                name=room.name,
                exterior_xy=new_ext,
                holes_xy=new_holes,
                area_m2=max(area, 1e-4),
                perimeter_m=perim,
                z_floor_m=room.z_floor_m,
                z_ceil_m=room.z_ceil_m,
                bounding_wall_ids=room.bounding_wall_ids,
                seeded_by_cameras=room.seeded_by_cameras,
                camera_count=room.camera_count,
                mean_room_prob=room.mean_room_prob,
                net_area_m2=None,
            )
        )

    junctions = _classify_wall_junctions(aligned_walls, join_tol_m=join_tol_m)
    return WallTopologyGraph(
        schema_version=graph_l2.schema_version,
        level_id=graph_l2.level_id,
        label=graph_l2.label,
        local_origin_shift=graph_l2.local_origin_shift,
        walls=tuple(aligned_walls),
        junctions=junctions,
        openings=graph_l2.openings,
        rooms=tuple(rebuilt_rooms),
        face_candidates=graph_l2.face_candidates,
        milp_status=graph_l2.milp_status,
        milp_mip_gap=graph_l2.milp_mip_gap,
        milp_cell_count=graph_l2.milp_cell_count,
        milp_solve_s=graph_l2.milp_solve_s,
        median_wall_rmse_m=graph_l2.median_wall_rmse_m,
        warnings=graph_l2.warnings,
        z_floor_median_m=graph_l2.z_floor_median_m,
        z_ceil_median_m=graph_l2.z_ceil_median_m,
    )


def _segments_2d_exact_intersect(
    a0: np.ndarray, a1: np.ndarray, b0: np.ndarray, b1: np.ndarray
) -> bool:
    """Exact 2D closed-segment intersection test."""
    d1 = a1 - a0
    d2 = b1 - b0
    denom = float(d1[0] * d2[1] - d1[1] * d2[0])
    diff = b0 - a0
    if abs(denom) > 1e-12:
        t = float(diff[0] * d2[1] - diff[1] * d2[0]) / denom
        u = float(diff[0] * d1[1] - diff[1] * d1[0]) / denom
        return -1e-9 <= t <= 1.0 + 1e-9 and -1e-9 <= u <= 1.0 + 1e-9
    return (
        _point_to_segment_dist(a0, b0, b1) <= 1e-9
        or _point_to_segment_dist(a1, b0, b1) <= 1e-9
        or _point_to_segment_dist(b0, a0, a1) <= 1e-9
        or _point_to_segment_dist(b1, a0, a1) <= 1e-9
    )


def _segments_2d_footprint_overlap(w_a: WallSegment, w_b: WallSegment, pad_m: float = 0.02) -> bool:
    """Return True if two straight wall 2D footprints intersect."""
    a0 = np.asarray(w_a.p1_xy, dtype=np.float64)
    a1 = np.asarray(w_a.p2_xy, dtype=np.float64)
    b0 = np.asarray(w_b.p1_xy, dtype=np.float64)
    b1 = np.asarray(w_b.p2_xy, dtype=np.float64)
    tol = 0.5 * (float(w_a.thickness_m) + float(w_b.thickness_m)) + pad_m
    if (
        max(a0[0], a1[0]) + tol < min(b0[0], b1[0])
        or max(b0[0], b1[0]) + tol < min(a0[0], a1[0])
        or max(a0[1], a1[1]) + tol < min(b0[1], b1[1])
        or max(b0[1], b1[1]) + tol < min(a0[1], a1[1])
    ):
        return False
    try:
        from shapely.geometry import LineString

        pa = LineString([tuple(a0), tuple(a1)]).buffer(
            0.5 * float(w_a.thickness_m) + 0.5 * pad_m, cap_style="square", join_style="mitre"
        )
        pb = LineString([tuple(b0), tuple(b1)]).buffer(
            0.5 * float(w_b.thickness_m) + 0.5 * pad_m, cap_style="square", join_style="mitre"
        )
        return bool(pa.intersects(pb))
    except ImportError:
        pass
    if _segments_2d_exact_intersect(a0, a1, b0, b1):
        return True
    return (
        _point_to_segment_dist(a0, b0, b1) <= tol
        or _point_to_segment_dist(a1, b0, b1) <= tol
        or _point_to_segment_dist(b0, a0, a1) <= tol
        or _point_to_segment_dist(b1, a0, a1) <= tol
    )


def _geom_u_interval(
    geom: object, origin: np.ndarray, t_vec: np.ndarray, wall_len: float
) -> tuple[float, float] | None:
    """Project all coordinates of a Shapely intersection geometry onto a wall axis [0, wall_len]."""
    pts: list[tuple[float, float]] = []

    def _collect(g: object) -> None:
        gtype = getattr(g, "geom_type", "")
        if gtype == "Point":
            pts.append((float(g.x), float(g.y)))  # type: ignore[attr-defined]
        elif gtype in ("LineString", "LinearRing"):
            pts.extend((float(c[0]), float(c[1])) for c in g.coords)  # type: ignore[attr-defined]
        elif gtype == "Polygon":
            pts.extend((float(c[0]), float(c[1])) for c in g.exterior.coords)  # type: ignore[attr-defined]
        elif hasattr(g, "geoms"):
            for sub in g.geoms:  # type: ignore[attr-defined]
                _collect(sub)

    _collect(geom)
    if not pts:
        return None
    arr = np.asarray(pts, dtype=np.float64)
    u_vals = (arr - origin[None, :]) @ t_vec
    u0 = float(np.clip(np.min(u_vals), 0.0, wall_len))
    u1 = float(np.clip(np.max(u_vals), 0.0, wall_len))
    if u1 - u0 <= 1e-4:
        return None
    return u0, u1


def _wall_span_copy(
    w_lo: WallSegment,
    *,
    wall_id: int,
    p1_xy: tuple[float, float],
    p2_xy: tuple[float, float],
    z_top_m: float,
) -> WallSegment:
    return WallSegment(
        wall_id=wall_id,
        p1_xy=p1_xy,
        p2_xy=p2_xy,
        thickness_m=w_lo.thickness_m,
        thickness_source=w_lo.thickness_source,
        z_bottom_m=w_lo.z_bottom_m,
        z_top_m=z_top_m,
        is_external=w_lo.is_external,
        left_face_offset_m=w_lo.left_face_offset_m,
        right_face_offset_m=w_lo.right_face_offset_m,
        arc_center_xy=w_lo.arc_center_xy,
        arc_radius_m=w_lo.arc_radius_m,
        arc_ccw=w_lo.arc_ccw,
        source_face_ids=w_lo.source_face_ids,
        tile_support_frac=w_lo.tile_support_frac,
        fit_rmse_m=w_lo.fit_rmse_m,
        mean_entropy=w_lo.mean_entropy,
    )


def resolve_cross_storey_wall_conflicts(
    graph_lower: WallTopologyGraph,
    graph_upper: WallTopologyGraph,
    *,
    z_overlap_tol_m: float = 0.05,
    min_split_span_m: float = 0.15,
) -> WallTopologyGraph:
    """Clamp or split lower-storey walls where an upper wall or hole-aware room overlaps them."""
    if not graph_lower.walls or (not graph_upper.walls and not graph_upper.rooms):
        return graph_lower

    upper_floor_ref = graph_upper.z_floor_median_m
    if upper_floor_ref is None:
        if graph_upper.rooms:
            upper_floor_ref = float(np.median([r.z_floor_m for r in graph_upper.rooms]))
        elif graph_upper.walls:
            upper_floor_ref = float(np.median([w.z_bottom_m for w in graph_upper.walls]))
        else:
            return graph_lower

    upper_z_candidates = [float(upper_floor_ref)]
    upper_z_candidates.extend(float(w.z_bottom_m) for w in graph_upper.walls)
    upper_z_candidates.extend(float(r.z_floor_m) for r in graph_upper.rooms)
    upper_z_min = min(upper_z_candidates)

    try:
        from shapely.geometry import LineString, Polygon

        has_shapely = True
    except ImportError:
        has_shapely = False

    upper_wall_polys: list[tuple[WallSegment, object]] = []
    upper_room_polys: list[tuple[RoomPolygon, object]] = []
    if has_shapely:
        for w_hi in graph_upper.walls:
            if w_hi.arc_radius_m is not None:
                continue
            b0 = np.asarray(w_hi.p1_xy, dtype=np.float64)
            b1 = np.asarray(w_hi.p2_xy, dtype=np.float64)
            if float(np.hypot(*(b1 - b0))) < 1e-4:
                continue
            wp = LineString([tuple(b0), tuple(b1)]).buffer(
                0.5 * float(w_hi.thickness_m) + 0.01, cap_style="square", join_style="mitre"
            )
            if not wp.is_empty:
                upper_wall_polys.append((w_hi, wp))
        for r_hi in graph_upper.rooms:
            if len(r_hi.exterior_xy) < 3:
                continue
            rp = Polygon(
                r_hi.exterior_xy.tolist(),
                [h.tolist() for h in r_hi.holes_xy if len(h) >= 3],
            )
            if not rp.is_valid:
                rp = rp.buffer(0.0)
            if not rp.is_empty and rp.area > 1e-4:
                upper_room_polys.append((r_hi, rp))

    next_wall_id = max((int(w.wall_id) for w in graph_lower.walls), default=-1) + 1
    updated_walls: list[WallSegment] = []
    changed = False
    did_split = False

    for w_lo in graph_lower.walls:
        if w_lo.arc_radius_m is not None or w_lo.z_top_m <= upper_z_min + z_overlap_tol_m:
            updated_walls.append(w_lo)
            continue

        a0 = np.asarray(w_lo.p1_xy, dtype=np.float64)
        a1 = np.asarray(w_lo.p2_xy, dtype=np.float64)
        axis = a1 - a0
        wall_len = float(np.hypot(axis[0], axis[1]))
        if wall_len < 1e-4:
            updated_walls.append(w_lo)
            continue
        t_vec = axis / wall_len

        intervals: list[tuple[float, float, float]] = []
        if has_shapely:
            w_lo_poly = LineString([tuple(a0), tuple(a1)]).buffer(
                0.5 * float(w_lo.thickness_m) + 0.01, cap_style="square", join_style="mitre"
            )
            for w_hi, w_hi_poly in upper_wall_polys:
                if w_hi.z_bottom_m >= w_lo.z_top_m - z_overlap_tol_m:
                    continue
                if w_lo_poly.intersects(w_hi_poly):
                    inter = w_lo_poly.intersection(w_hi_poly)
                    span = _geom_u_interval(inter, a0, t_vec, wall_len)
                    if span is not None:
                        intervals.append((span[0], span[1], float(w_hi.z_bottom_m)))
            for r_hi, r_hi_poly in upper_room_polys:
                if r_hi.z_floor_m >= w_lo.z_top_m - z_overlap_tol_m:
                    continue
                if w_lo_poly.intersects(r_hi_poly):
                    inter = w_lo_poly.intersection(r_hi_poly)
                    if getattr(inter, "area", 0.0) <= 1e-5:
                        continue
                    span = _geom_u_interval(inter, a0, t_vec, wall_len)
                    if span is not None:
                        intervals.append((span[0], span[1], float(r_hi.z_floor_m)))
        else:
            clash_z: float | None = None
            for w_hi in graph_upper.walls:
                if (
                    w_hi.arc_radius_m is not None
                    or w_hi.z_bottom_m >= w_lo.z_top_m - z_overlap_tol_m
                ):
                    continue
                if _segments_2d_footprint_overlap(w_lo, w_hi):
                    z_cap = float(w_hi.z_bottom_m)
                    clash_z = z_cap if clash_z is None else min(clash_z, z_cap)
            if clash_z is not None:
                intervals.append((0.0, wall_len, clash_z))

        if not intervals:
            updated_walls.append(w_lo)
            continue

        cuts = sorted({0.0, wall_len} | {u for u0, u1, _ in intervals for u in (u0, u1)})
        raw_spans: list[tuple[float, float, float]] = []
        for c0, c1 in zip(cuts[:-1], cuts[1:], strict=False):
            if c1 - c0 <= 1e-4:
                continue
            mid = 0.5 * (c0 + c1)
            z_lim = float(w_lo.z_top_m)
            for u0, u1, z_cap in intervals:
                if u0 - 1e-6 <= mid <= u1 + 1e-6:
                    z_lim = min(z_lim, max(float(w_lo.z_bottom_m) + 0.25, z_cap))
            if raw_spans and abs(raw_spans[-1][2] - z_lim) <= 1e-4:
                raw_spans[-1] = (raw_spans[-1][0], c1, raw_spans[-1][2])
            else:
                raw_spans.append((c0, c1, z_lim))

        merged_spans = list(raw_spans)
        idx_s = 0
        while len(merged_spans) > 1 and idx_s < len(merged_spans):
            s0, s1, sz = merged_spans[idx_s]
            if (s1 - s0) < min_split_span_m:
                if idx_s > 0:
                    p0, _, pz = merged_spans[idx_s - 1]
                    merged_spans[idx_s - 1] = (p0, s1, min(pz, sz))
                    merged_spans.pop(idx_s)
                    continue
                _, n1, nz = merged_spans[idx_s + 1]
                merged_spans[idx_s + 1] = (s0, n1, min(nz, sz))
                merged_spans.pop(idx_s)
                continue
            idx_s += 1

        if len(merged_spans) == 1:
            new_top = merged_spans[0][2]
            if new_top < w_lo.z_top_m - 1e-4:
                changed = True
                updated_walls.append(
                    _wall_span_copy(
                        w_lo,
                        wall_id=w_lo.wall_id,
                        p1_xy=w_lo.p1_xy,
                        p2_xy=w_lo.p2_xy,
                        z_top_m=new_top,
                    )
                )
            else:
                updated_walls.append(w_lo)
        else:
            changed = True
            did_split = True
            longest_idx = max(
                range(len(merged_spans)), key=lambda i: merged_spans[i][1] - merged_spans[i][0]
            )
            for sp_i, (s0, s1, sz) in enumerate(merged_spans):
                q1 = a0 + s0 * t_vec
                q2 = a0 + s1 * t_vec
                wid = w_lo.wall_id if sp_i == longest_idx else next_wall_id
                if sp_i != longest_idx:
                    next_wall_id += 1
                updated_walls.append(
                    _wall_span_copy(
                        w_lo,
                        wall_id=wid,
                        p1_xy=(float(q1[0]), float(q1[1])),
                        p2_xy=(float(q2[0]), float(q2[1])),
                        z_top_m=sz,
                    )
                )

    if not changed:
        return graph_lower

    new_junctions = (
        _classify_wall_junctions(updated_walls, join_tol_m=0.05)
        if did_split
        else graph_lower.junctions
    )
    return WallTopologyGraph(
        schema_version=graph_lower.schema_version,
        level_id=graph_lower.level_id,
        label=graph_lower.label,
        local_origin_shift=graph_lower.local_origin_shift,
        walls=tuple(updated_walls),
        junctions=new_junctions,
        openings=graph_lower.openings,
        rooms=graph_lower.rooms,
        face_candidates=graph_lower.face_candidates,
        milp_status=graph_lower.milp_status,
        milp_mip_gap=graph_lower.milp_mip_gap,
        milp_cell_count=graph_lower.milp_cell_count,
        milp_solve_s=graph_lower.milp_solve_s,
        median_wall_rmse_m=graph_lower.median_wall_rmse_m,
        warnings=graph_lower.warnings,
        z_floor_median_m=graph_lower.z_floor_median_m,
        z_ceil_median_m=graph_lower.z_ceil_median_m,
    )
