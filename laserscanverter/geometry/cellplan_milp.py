from __future__ import annotations

import math
import time
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy import optimize, sparse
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
    estimate_exterior_reveal_thickness,
    should_snap_faces,
)
from laserscanverter.preprocess.level_isolation import query_level_heights


@dataclass(frozen=True)
class CellPlanConfig:
    """Configuration for exact 2D vector arrangement, HiGHS MILP, and topology cleanup."""

    extend_m: float = 2.5
    snap_tol_m: float = 0.01
    sliver_area_m2: float = 0.04
    min_camera_cell_area_m2: float = 0.25
    edge_wall_neutral_support: float = 0.45
    sem_edge_weight: float = 0.55
    hysac_edge_weight: float = 0.45
    pano_edge_boost: float = 0.25
    mip_rel_gap: float = 1e-3
    milp_time_limit_s: float = 10.0
    default_exterior_thickness_m: float = 0.35
    default_interior_thickness_m: float = 0.12
    merge_max_angle_deg: float = 1.2
    merge_max_p95_m: float = 0.020
    merge_max_thickness_diff_m: float = 0.03
    min_spur_length_m: float = 0.35
    join_tol_m: float = 0.02
    height_step_split_m: float = 0.15
    min_split_end_margin_m: float = 0.35
    opening_shift_prob_min: float = 0.30
    arc_max_sagitta_proxy_m: float = 0.03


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
    """Integrate (p_room, p_out, mean_entropy, mean_margin, seen_frac) over 2 cm pixels in cell."""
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
        p_room = float(semantic_bev.prob[1, ic, jc] + semantic_bev.prob[6, ic, jc])
        p_out = float(semantic_bev.prob[0, ic, jc])
        return (
            p_room,
            p_out,
            float(semantic_bev.entropy[ic, jc]),
            float(semantic_bev.margin[ic, jc]),
            float(semantic_bev.seen_mask[ic, jc]),
        )

    i_in = gi.ravel()[inside]
    j_in = gj.ravel()[inside]
    p_room = float(np.mean(semantic_bev.prob[1, i_in, j_in] + semantic_bev.prob[6, i_in, j_in]))
    p_out = float(np.mean(semantic_bev.prob[0, i_in, j_in]))
    ent = float(np.mean(semantic_bev.entropy[i_in, j_in]))
    margin = float(np.mean(semantic_bev.margin[i_in, j_in]))
    seen = float(np.mean(semantic_bev.seen_mask[i_in, j_in]))
    return p_room, p_out, ent, margin, seen


def _edge_semantic_support(
    p0: tuple[float, float], p1: tuple[float, float], semantic_bev: SemanticBEVBundle
) -> tuple[float, float]:
    """Sample mean Tier 3 prob[2..5] and entropy in a +/- 6 cm strip along edge (p0, p1)."""
    a = np.array(p0, dtype=np.float64)
    b = np.array(p1, dtype=np.float64)
    d = b - a
    length = float(np.hypot(d[0], d[1]))
    if length < 1e-4:
        return 0.0, 0.5
    u = d / length
    n = np.array([-u[1], u[0]], dtype=np.float64)
    n_steps = max(3, int(math.ceil(length / 0.04)) + 1)
    ts = np.linspace(0.0, length, n_steps)
    centers = a[None, :] + ts[:, None] * u[None, :]
    offsets = (-0.06, -0.03, 0.0, 0.03, 0.06)
    max_probs = np.zeros(n_steps, dtype=np.float32)
    ent_acc = np.zeros(n_steps, dtype=np.float32)

    height, width = semantic_bev.shape_hw
    px = semantic_bev.pixel_m
    ox, oy = semantic_bev.origin_xy
    for off in offsets:
        pts = centers + off * n[None, :]
        jj = np.floor((pts[:, 0] - ox) / px).astype(np.int32)
        ii = height - 1 - np.floor((pts[:, 1] - oy) / px).astype(np.int32)
        ok = (ii >= 0) & (ii < height) & (jj >= 0) & (jj < width)
        if np.any(ok):
            p_w = (
                semantic_bev.prob[2, ii[ok], jj[ok]]
                + semantic_bev.prob[3, ii[ok], jj[ok]]
                + semantic_bev.prob[4, ii[ok], jj[ok]]
                + semantic_bev.prob[5, ii[ok], jj[ok]]
            )
            max_probs[ok] = np.maximum(max_probs[ok], p_w)
            ent_acc[ok] += semantic_bev.entropy[ii[ok], jj[ok]]

    return float(np.mean(max_probs)), float(np.mean(ent_acc) / len(offsets))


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
    n_steps = max(5, int(math.ceil(length / 0.10)) + 1)
    u_grid = np.linspace(0.0, length, n_steps)
    xy_samples = p1[None, :] + u_grid[:, None] * u_vec[None, :]
    zf, zc, _ = query_level_heights(envelope, xy_samples)
    zf = np.where(np.isfinite(zf), zf, envelope.z_floor_median_m)
    zc = np.where(np.isfinite(zc), zc, envelope.z_ceil_median_m)

    dz_c = np.abs(np.diff(zc))
    dz_f = np.abs(np.diff(zf))
    raw_steps = np.flatnonzero(
        (dz_c > config.height_step_split_m) | (dz_f > config.height_step_split_m)
    )
    if raw_steps.size == 0:
        return [wall]

    p_open = _sample_bev_prob(xy_samples, semantic_bev, (3, 4, 5))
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

    pieces: list[WallSegment] = []
    for k in range(len(split_us) - 1):
        ua, ub = split_us[k], split_us[k + 1]
        pa = p1 + ua * u_vec
        pb = p1 + ub * u_vec
        in_piece = (u_grid >= ua) & (u_grid <= ub)
        z_bot = float(np.median(zf[in_piece])) if np.any(in_piece) else wall.z_bottom_m
        z_top = float(np.median(zc[in_piece])) if np.any(in_piece) else wall.z_top_m
        if z_top <= z_bot + 0.20:
            z_bot, z_top = wall.z_bottom_m, wall.z_top_m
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


def _trace_room_polygons(
    arrangement: PlanarArrangement,
    active_cells: np.ndarray,
    active_edges: np.ndarray,
    cell_room_probs: Sequence[float],
    envelope: LevelEnvelope,
    wall_id_by_edge: dict[int, int],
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
                    bound_wall_ids.add(wall_id_by_edge[edge.edge_id])
            elif in_r and not in_l:
                boundary_next[edge.v1].append(edge.v0)
                if edge.edge_id in wall_id_by_edge:
                    bound_wall_ids.add(wall_id_by_edge[edge.edge_id])

        # Trace all boundary loops (positive area = CCW exterior, negative = CW interior hole).
        used_he: set[tuple[int, int]] = set()
        loops: list[tuple[float, np.ndarray]] = []
        for start_v, targets in boundary_next.items():
            for nxt_v in targets:
                if (start_v, nxt_v) in used_he:
                    continue
                loop_vs = [start_v]
                used_he.add((start_v, nxt_v))
                cur = nxt_v
                while cur != start_v and len(loop_vs) <= len(arrangement.edges) * 2 + 4:
                    loop_vs.append(cur)
                    cands = [t for t in boundary_next.get(cur, ()) if (cur, t) not in used_he]
                    if not cands:
                        break
                    nxt = cands[0]
                    used_he.add((cur, nxt))
                    cur = nxt
                if cur == start_v and len(loop_vs) >= 3:
                    poly = arrangement.vertices_xy[loop_vs]
                    loops.append((_polygon_signed_area(poly), poly.copy()))

        if not loops:
            continue
        pos_loops = [(a, p) for a, p in loops if a > 0.0]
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
) -> WallTopologyGraph:
    """Build 2D vector arrangement, solve HiGHS MILP, and emit watertight WallTopologyGraph."""
    cfg = config if config is not None else CellPlanConfig()
    if semantic_bev.level_id != envelope.level_id:
        raise ValueError(
            f"Level mismatch: semantic_bev.level_id={semantic_bev.level_id} "
            f"!= envelope.level_id={envelope.level_id}"
        )

    # 1. Consolidate paired/unpaired HYSAC faces into candidate centerlines + K-chord arc proxies.
    face_by_id = {f.face_id: f for f in faces}
    used_face_ids: set[int] = set()
    segments_xy: list[tuple[tuple[float, float], tuple[float, float]]] = []
    arc_groups: list[int | None] = []
    seg_meta: list[dict[str, object]] = []

    reveal_thicknesses: list[float] = []
    unpaired_indices: list[int] = []

    for face in faces:
        if face.face_id in used_face_ids:
            continue
        p1 = np.array(face.p1_xy, dtype=np.float64)
        p2 = np.array(face.p2_xy, dtype=np.float64)
        n = np.array(face.normal_xy, dtype=np.float64)

        if face.paired_face_id is not None and face.paired_face_id in face_by_id:
            partner = face_by_id[face.paired_face_id]
            used_face_ids.add(face.face_id)
            used_face_ids.add(partner.face_id)
            q1 = np.array(partner.p1_xy, dtype=np.float64)
            q2 = np.array(partner.p2_xy, dtype=np.float64)
            mid_q = 0.5 * (q1 + q2)
            signed_sep = float(np.dot(mid_q - p1, n))
            thickness = max(abs(signed_sep), 0.06)
            shift = 0.5 * signed_sep * n
            # Union tangent span of both faces projected onto face centerline.
            d = p2 - p1
            seg_len = max(float(np.hypot(d[0], d[1])), 1e-6)
            u_vec = d / seg_len
            u_all = (
                0.0,
                seg_len,
                float(np.dot(q1 - p1, u_vec)),
                float(np.dot(q2 - p1, u_vec)),
            )
            c1 = p1 + min(u_all) * u_vec + shift
            c2 = p1 + max(u_all) * u_vec + shift
            segments_xy.append(((float(c1[0]), float(c1[1])), (float(c2[0]), float(c2[1]))))
            arc_groups.append(None)
            seg_meta.append(
                {
                    "thickness_m": thickness,
                    "thickness_source": "twin_face_measured",
                    "source_face_ids": (face.face_id, partner.face_id),
                    "tile_support_frac": max(face.tile_support_frac, partner.tile_support_frac),
                    "fit_rmse_m": 0.5 * (face.fit_rmse_m + partner.fit_rmse_m),
                    "orig_p1": c1,
                    "orig_p2": c2,
                }
            )
        else:
            used_face_ids.add(face.face_id)
            est = None
            if voxel_field is not None:
                est = estimate_exterior_reveal_thickness(
                    face,
                    voxel_field,  # type: ignore[arg-type]
                    semantic_bev,
                    config=HysacConfig(),
                )
            if est is not None:
                thickness, t_src = est
                reveal_thicknesses.append(thickness)
            else:
                thickness = cfg.default_exterior_thickness_m
                t_src = "prior_default"
                unpaired_indices.append(len(segments_xy))

            # Centerline sits behind the scanned inner face by -thickness / 2 along inward normal.
            shift = -0.5 * thickness * n
            c1 = p1 + shift
            c2 = p2 + shift
            segments_xy.append(((float(c1[0]), float(c1[1])), (float(c2[0]), float(c2[1]))))
            arc_groups.append(None)
            seg_meta.append(
                {
                    "thickness_m": thickness,
                    "thickness_source": t_src,
                    "source_face_ids": (face.face_id,),
                    "tile_support_frac": face.tile_support_frac,
                    "fit_rmse_m": face.fit_rmse_m,
                    "orig_p1": c1,
                    "orig_p2": c2,
                }
            )

    # Tier B: Perimeter consensus propagation for unpaired walls lacking reveals.
    if reveal_thicknesses and unpaired_indices:
        consensus_t = float(np.median(reveal_thicknesses))
        for s_idx in unpaired_indices:
            seg_meta[s_idx]["thickness_m"] = consensus_t
            seg_meta[s_idx]["thickness_source"] = "perimeter_consensus"

    arc_by_group: dict[int, CurvedBayArc] = {}
    for arc in arcs:
        ag_id = arc.arc_id
        arc_by_group[ag_id] = arc
        chords = _arc_to_proxy_chords(arc, cfg.arc_max_sagitta_proxy_m)
        for cp1, cp2 in chords:
            segments_xy.append((cp1, cp2))
            arc_groups.append(ag_id)
            seg_meta.append(
                {
                    "thickness_m": arc.thickness_m,
                    "thickness_source": arc.thickness_source,
                    "source_face_ids": (),
                    "tile_support_frac": 0.90,
                    "fit_rmse_m": arc.fit_rmse_m,
                    "orig_p1": np.array(cp1, dtype=np.float64),
                    "orig_p2": np.array(cp2, dtype=np.float64),
                }
            )

    arrangement = build_exact_2d_arrangement(
        segments_xy,
        extend_m=cfg.extend_m,
        snap_tol_m=cfg.snap_tol_m,
        sliver_area_m2=cfg.sliver_area_m2,
        arc_groups=arc_groups,
    )
    n_cells = len(arrangement.cells)
    n_edges = len(arrangement.edges)

    if n_cells == 0 or n_edges == 0:
        return WallTopologyGraph(
            schema_version="1.0",
            level_id=envelope.level_id,
            label=envelope.label,
            local_origin_shift=semantic_bev.local_origin_shift,
            walls=(),
            junctions=(),
            openings=(),
            rooms=(),
            face_candidates=tuple(faces),
            milp_status=0,
            milp_mip_gap=0.0,
            milp_cell_count=0,
            milp_solve_s=0.0,
            median_wall_rmse_m=0.0,
            warnings=("EMPTY_ARRANGEMENT",),
        )

    # 2. Build uncertainty-weighted cell data terms + camera-origin seeds.
    n_vars = n_cells + n_edges
    cost_vec = np.zeros(n_vars, dtype=np.float64)
    lb = np.zeros(n_vars, dtype=np.float64)
    ub = np.ones(n_vars, dtype=np.float64)
    cell_room_probs: list[float] = []

    for cell in arrangement.cells:
        p_room, p_out, ent, margin, seen = _cell_semantic_stats(cell, semantic_bev)
        cell_room_probs.append(p_room)
        conf = (1.0 - ent) * (0.5 + 0.5 * margin) * max(seen, 0.1)
        cost_vec[cell.cell_id] = -cell.area_m2 * conf * (p_room - p_out)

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

    # 3. Semantic + HYSAC edge wall costs.
    edge_entropies = np.zeros(n_edges, dtype=np.float64)
    edge_hysac_cov = np.zeros(n_edges, dtype=np.float64)

    for edge in arrangement.edges:
        s_sem, e_ent = _edge_semantic_support(edge.p0_xy, edge.p1_xy, semantic_bev)
        edge_entropies[edge.edge_id] = e_ent

        # HYSAC overlap fraction along atomic edge from source segments.
        best_cov = 0.0
        ep0 = np.array(edge.p0_xy, dtype=np.float64)
        ep1 = np.array(edge.p1_xy, dtype=np.float64)
        ed = ep1 - ep0
        e_len = max(edge.length_m, 1e-6)
        eu = ed / e_len
        for sid in edge.source_segment_ids:
            op1 = seg_meta[sid]["orig_p1"]
            op2 = seg_meta[sid]["orig_p2"]
            u1 = float(np.dot(op1 - ep0, eu))  # type: ignore[operator]
            u2 = float(np.dot(op2 - ep0, eu))  # type: ignore[operator]
            ov = max(0.0, min(e_len, max(u1, u2)) - max(0.0, min(u1, u2))) / e_len
            best_cov = max(best_cov, ov * float(seg_meta[sid]["tile_support_frac"]))
        edge_hysac_cov[edge.edge_id] = best_cov

        pano_boost = 0.0
        for prior in panorama_priors:
            mid_pr = 0.5 * (np.array(prior.p1_xy) + np.array(prior.p2_xy))
            t_pr = float(np.dot(mid_pr - ep0, eu))
            if 0.0 <= t_pr <= e_len:
                d_pr = float(np.hypot(*(mid_pr - (ep0 + t_pr * eu))))
                if d_pr <= 0.20:
                    pano_boost = cfg.pano_edge_boost
                    break

        s_wall = min(
            1.0,
            cfg.sem_edge_weight * s_sem + cfg.hysac_edge_weight * best_cov + pano_boost,
        )
        cost_vec[n_cells + edge.edge_id] = edge.length_m * (cfg.edge_wall_neutral_support - s_wall)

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
        elif cl >= 0:
            rows.extend((row_id, row_id))
            cols.extend((cl, y_col))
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

    # 5. Build initial WallSegments (collapsing active K-chord arcs to single curved WallSegments).
    raw_walls: list[WallSegment] = []
    wall_id_by_edge: dict[int, int] = {}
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
            for eid_a in edges_by_arc[edge.arc_group_id]:
                wall_id_by_edge[eid_a] = wid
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
        is_ext = in_l != in_r

        # Pick strongest source segment metadata.
        best_sid = min(edge.source_segment_ids) if edge.source_segment_ids else -1
        if best_sid >= 0:
            meta_s = seg_meta[best_sid]
            thickness = float(meta_s["thickness_m"])
            t_src: ThicknessSource = meta_s["thickness_source"]  # type: ignore[assignment]
            if not is_ext and t_src == "prior_default":
                thickness = cfg.default_interior_thickness_m
            src_fids: tuple[int, ...] = meta_s["source_face_ids"]  # type: ignore[assignment]
            rmse = float(meta_s["fit_rmse_m"])
            tsup = float(edge_hysac_cov[edge.edge_id])
        else:
            thickness = (
                cfg.default_exterior_thickness_m if is_ext else cfg.default_interior_thickness_m
            )
            t_src = "prior_default"
            src_fids = ()
            rmse = 0.01
            tsup = 0.0

        mid_xy = np.array(
            [[0.5 * (edge.p0_xy[0] + edge.p1_xy[0]), 0.5 * (edge.p0_xy[1] + edge.p1_xy[1])]],
            dtype=np.float64,
        )
        zf_m, zc_m, _ = query_level_heights(envelope, mid_xy)
        z_bot = float(zf_m[0]) if np.isfinite(zf_m[0]) else envelope.z_floor_median_m
        z_top = float(zc_m[0]) if np.isfinite(zc_m[0]) else envelope.z_ceil_median_m
        if z_top <= z_bot + 0.20:
            z_bot, z_top = envelope.z_floor_median_m, envelope.z_ceil_median_m

        wid = len(raw_walls)
        wall_id_by_edge[edge.edge_id] = wid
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
                left_face_offset_m=0.5 * thickness,
                right_face_offset_m=-0.5 * thickness,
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
    walls_pruned = _prune_dangling_spurs(walls_merged, cfg)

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
    rooms = _trace_room_polygons(
        arrangement, active_cells, active_edges, cell_room_probs, envelope, wall_id_by_edge
    )
    med_rmse = float(np.median([w.fit_rmse_m for w in split_walls])) if split_walls else 0.0
    mip_gap = (
        float(milp_res.mip_gap)
        if hasattr(milp_res, "mip_gap") and milp_res.mip_gap is not None
        else 0.0
    )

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
        warnings=(),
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

            deg_p1 = 0
            deg_p2 = 0
            for j, other in enumerate(current):
                if j == idx:
                    continue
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
) -> WallTopologyGraph:
    """Snap L2 exterior axes within <= 1.5 deg and <= 0.06 m onto L1 exterior datum."""
    ext_l1 = [w for w in graph_l1.walls if w.is_external and w.arc_radius_m is None]
    if not ext_l1:
        return graph_l2

    cos_min = math.cos(math.radians(max_angle_deg))
    aligned_walls: list[WallSegment] = []
    for w2 in graph_l2.walls:
        if not w2.is_external or w2.arc_radius_m is not None:
            aligned_walls.append(w2)
            continue
        p1 = np.array(w2.p1_xy, dtype=np.float64)
        p2 = np.array(w2.p2_xy, dtype=np.float64)
        d2 = p2 - p1
        l2 = float(np.hypot(d2[0], d2[1]))
        if l2 < 1e-4:
            aligned_walls.append(w2)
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
            n1 = np.array([-u1[1], u1[0]], dtype=np.float64)
            mid2 = 0.5 * (p1 + p2)
            signed_off = float(np.dot(mid2 - q1, n1))
            if abs(signed_off) <= max_offset_m and abs(signed_off) < best_dist:
                best_dist = abs(signed_off)
                best_shift = -signed_off * n1

        if best_shift is not None:
            np1 = p1 + best_shift
            np2 = p2 + best_shift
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
        else:
            aligned_walls.append(w2)

    junctions = _classify_wall_junctions(aligned_walls)
    return WallTopologyGraph(
        schema_version=graph_l2.schema_version,
        level_id=graph_l2.level_id,
        label=graph_l2.label,
        local_origin_shift=graph_l2.local_origin_shift,
        walls=tuple(aligned_walls),
        junctions=junctions,
        openings=graph_l2.openings,
        rooms=graph_l2.rooms,
        face_candidates=graph_l2.face_candidates,
        milp_status=graph_l2.milp_status,
        milp_mip_gap=graph_l2.milp_mip_gap,
        milp_cell_count=graph_l2.milp_cell_count,
        milp_solve_s=graph_l2.milp_solve_s,
        median_wall_rmse_m=graph_l2.median_wall_rmse_m,
        warnings=graph_l2.warnings,
    )
