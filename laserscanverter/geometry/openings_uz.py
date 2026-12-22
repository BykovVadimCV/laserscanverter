from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from laserscanverter.contracts import (
    LevelEnvelope,
    OpeningElement,
    OpeningKind,
    OpeningSource,
    PanoramaOpeningPrior,
    PointChunk,
    SemanticBEVBundle,
    WallSegment,
)
from laserscanverter.geometry.hysac_fit import _sample_bev_prob, _sample_bev_prob_strip_max
from laserscanverter.preprocess.level_isolation import query_level_heights


@dataclass(frozen=True)
class OpeningConfig:
    """Configuration for two-scale 2 cm (u, z) opening extraction and occlusion guards."""

    pixel_m: float = 0.02
    lut_cell_m: float = 0.25
    wall_band_pad_m: float = 0.06
    wall_room_height_offset_m: float = 0.35
    fg_band_depth_m: float = 0.55
    smooth_kernel_px: int = 3
    void_rel_thresh: float = 0.22
    min_open_width_m: float = 0.45
    min_open_height_m: float = 0.40
    min_door_height_m: float = 1.70
    min_void_area_m2: float = 0.25
    jamb_recess_min_m: float = 0.020
    fg_dilate_px: int = 2
    sem_open_min: float = 0.30
    sem_solid_max: float = 0.20
    floor_snap_tol_m: float = 0.12
    ceil_snap_tol_m: float = 0.12
    end_margin_m: float = 0.02
    ext_window_sill_min_m: float = 0.25
    ext_window_head_clearance_m: float = 0.05
    ext_window_min_void_height_m: float = 0.65
    ext_window_min_width_m: float = 0.55
    ext_window_recess_min_m: float = 0.08
    ext_window_phys_conf: float = 0.60
    min_host_tile_support_frac: float = 0.05
    max_opening_obstruction_frac: float = 0.05
    opening_clearance_z_fractions: tuple[float, ...] = (0.20, 0.50, 0.80)


def _in_interior_hull(xy: np.ndarray, envelope: LevelEnvelope) -> np.ndarray:
    """Test whether (N, 2) coordinates fall inside the unflipped interior_hull_mask."""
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


def _query_column_room_heights(
    col_xy: np.ndarray,
    col_normals: np.ndarray,
    thickness_m: float,
    wall_z_bot: float,
    wall_z_top: float,
    envelope: LevelEnvelope,
    offset_m: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample room-side floor and ceiling elevations per column clear of wall sills."""
    n_u = len(col_xy)
    if n_u == 0:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)

    n_norms = np.maximum(np.hypot(col_normals[:, 0], col_normals[:, 1]), 1e-12)
    u_norms = col_normals / n_norms[:, None]
    probe_dist = 0.5 * thickness_m + max(offset_m, float(envelope.hf_cell_m))
    pos_xy = col_xy + probe_dist * u_norms
    neg_xy = col_xy - probe_dist * u_norms

    zf_pos, zc_pos, in_pos = query_level_heights(envelope, pos_xy)
    zf_neg, zc_neg, in_neg = query_level_heights(envelope, neg_xy)
    hull_pos = _in_interior_hull(pos_xy, envelope)
    hull_neg = _in_interior_hull(neg_xy, envelope)

    fin_pos = in_pos & np.isfinite(zf_pos) & np.isfinite(zc_pos)
    fin_neg = in_neg & np.isfinite(zf_neg) & np.isfinite(zc_neg)
    ok_pos = hull_pos & fin_pos
    ok_neg = hull_neg & fin_neg

    no_hull = ~(ok_pos | ok_neg)
    if np.any(no_hull):
        ok_pos = np.where(no_hull, fin_pos, ok_pos)
        ok_neg = np.where(no_hull, fin_neg, ok_neg)

    zf_center, zc_center, _ = query_level_heights(envelope, col_xy)
    zf_cols = np.where(np.isfinite(zf_center), zf_center, wall_z_bot).astype(np.float64)
    zc_cols = np.where(np.isfinite(zc_center), zc_center, wall_z_top).astype(np.float64)

    both = ok_pos & ok_neg
    only_pos = ok_pos & (~ok_neg)
    only_neg = ok_neg & (~ok_pos)

    zf_cols = np.where(both, np.minimum(zf_pos, zf_neg), zf_cols)
    zc_cols = np.where(both, np.maximum(zc_pos, zc_neg), zc_cols)
    zf_cols = np.where(only_pos, zf_pos, zf_cols)
    zc_cols = np.where(only_pos, zc_pos, zc_cols)
    zf_cols = np.where(only_neg, zf_neg, zf_cols)
    zc_cols = np.where(only_neg, zc_neg, zc_cols)
    return zf_cols.astype(np.float32), zc_cols.astype(np.float32)


@dataclass
class _CompiledProfileWall:
    wall: WallSegment
    p1: np.ndarray
    u_vec: np.ndarray
    n_vec: np.ndarray
    length_m: float
    wall_half_m: float
    fg_outer_m: float
    x_min: float
    x_max: float
    y_min: float
    y_max: float
    n_u: int
    n_z: int
    z_origin_m: float
    z_floor_col: np.ndarray
    z_ceil_col: np.ndarray
    arc_t1: float = 0.0
    arc_sweep: float = 0.0
    interior_sign: float = 0.0


def _wall_length(wall: WallSegment) -> float:
    if wall.arc_radius_m is not None and wall.arc_center_xy is not None:
        cx, cy = wall.arc_center_xy
        t1 = math.atan2(wall.p1_xy[1] - cy, wall.p1_xy[0] - cx)
        t2 = math.atan2(wall.p2_xy[1] - cy, wall.p2_xy[0] - cx)
        sweep = (t2 - t1) % (2.0 * math.pi) if wall.arc_ccw else (t1 - t2) % (2.0 * math.pi)
        return wall.arc_radius_m * sweep
    return math.hypot(wall.p2_xy[0] - wall.p1_xy[0], wall.p2_xy[1] - wall.p1_xy[1])


class StreamingOpeningProfiler:
    """Single-pass 2 cm (u, z) wall-band and foreground-occlusion profiler across WallSegments."""

    def __init__(
        self,
        walls: Sequence[WallSegment],
        envelope: LevelEnvelope,
        *,
        config: OpeningConfig | None = None,
    ) -> None:
        cfg = config if config is not None else OpeningConfig()
        if cfg.pixel_m <= 0.0:
            raise ValueError(f"pixel_m must be positive, got {cfg.pixel_m}")
        self.config = cfg
        self.envelope = envelope
        self.z_min_m = float(envelope.z_bounds_m[0])
        self.z_max_m = float(envelope.z_bounds_m[1])

        self._compiled: list[_CompiledProfileWall] = []
        self._wall_counts: list[np.ndarray] = []
        self._wall_depth_sum: list[np.ndarray] = []
        self._fg_occ: list[np.ndarray] = []

        px = cfg.pixel_m
        for wall in walls:
            length_m = _wall_length(wall)
            if length_m < 0.10:
                continue
            p1 = np.array(wall.p1_xy, dtype=np.float64)
            p2 = np.array(wall.p2_xy, dtype=np.float64)
            wall_half = 0.5 * wall.thickness_m + cfg.wall_band_pad_m
            fg_outer = wall_half + cfg.fg_band_depth_m
            n_u = max(1, int(math.ceil(length_m / px)))
            z_lo = min(wall.z_bottom_m, envelope.z_floor_median_m) - 0.15
            z_hi = max(wall.z_top_m, envelope.z_ceil_median_m) + 0.15
            n_z = max(1, int(math.ceil((z_hi - z_lo) / px)))

            u_centers = (np.arange(n_u, dtype=np.float64) + 0.5) * px
            if wall.arc_radius_m is not None and wall.arc_center_xy is not None:
                cx, cy = wall.arc_center_xy
                t1 = math.atan2(wall.p1_xy[1] - cy, wall.p1_xy[0] - cx)
                t2 = math.atan2(wall.p2_xy[1] - cy, wall.p2_xy[0] - cx)
                sweep = (t2 - t1) % (2.0 * math.pi) if wall.arc_ccw else (t1 - t2) % (2.0 * math.pi)
                sgn = 1.0 if wall.arc_ccw else -1.0
                angles = t1 + sgn * (u_centers / wall.arc_radius_m)
                col_xy = np.column_stack(
                    (
                        cx + wall.arc_radius_m * np.cos(angles),
                        cy + wall.arc_radius_m * np.sin(angles),
                    )
                )
                col_normals = np.column_stack((np.cos(angles), np.sin(angles)))
                u_vec = np.array([1.0, 0.0], dtype=np.float64)
                n_vec = np.array([0.0, 1.0], dtype=np.float64)
                pad = fg_outer + 0.05
                x_min = float(col_xy[:, 0].min()) - pad
                x_max = float(col_xy[:, 0].max()) + pad
                y_min = float(col_xy[:, 1].min()) - pad
                y_max = float(col_xy[:, 1].max()) + pad
                arc_t1 = t1
                arc_sweep = sweep
            else:
                delta = p2 - p1
                u_vec = delta / length_m
                n_vec = np.array([-u_vec[1], u_vec[0]], dtype=np.float64)
                col_xy = p1[None, :] + u_centers[:, None] * u_vec[None, :]
                col_normals = np.broadcast_to(n_vec, (n_u, 2)).copy()
                pad = fg_outer + 0.05
                x_min = min(wall.p1_xy[0], wall.p2_xy[0]) - pad
                x_max = max(wall.p1_xy[0], wall.p2_xy[0]) + pad
                y_min = min(wall.p1_xy[1], wall.p2_xy[1]) - pad
                y_max = max(wall.p1_xy[1], wall.p2_xy[1]) + pad
                arc_t1 = 0.0
                arc_sweep = 0.0

            zf_c, zc_c = _query_column_room_heights(
                col_xy,
                col_normals,
                wall.thickness_m,
                wall.z_bottom_m,
                wall.z_top_m,
                envelope,
                cfg.wall_room_height_offset_m,
            )
            zf_c = np.maximum(zf_c, np.float32(self.z_min_m))
            zc_c = np.minimum(zc_c, np.float32(self.z_max_m))

            interior_sign = 0.0
            if wall.is_external:
                n_norms = np.maximum(np.hypot(col_normals[:, 0], col_normals[:, 1]), 1e-12)
                u_norms = col_normals / n_norms[:, None]
                probe_d = 0.5 * wall.thickness_m + max(
                    cfg.wall_room_height_offset_m, float(envelope.hf_cell_m)
                )
                pos_cnt = int(_in_interior_hull(col_xy + probe_d * u_norms, envelope).sum())
                neg_cnt = int(_in_interior_hull(col_xy - probe_d * u_norms, envelope).sum())
                if pos_cnt > neg_cnt:
                    interior_sign = 1.0
                elif neg_cnt > pos_cnt:
                    interior_sign = -1.0

            self._compiled.append(
                _CompiledProfileWall(
                    wall=wall,
                    p1=p1,
                    u_vec=u_vec,
                    n_vec=n_vec,
                    length_m=length_m,
                    wall_half_m=wall_half,
                    fg_outer_m=fg_outer,
                    x_min=x_min,
                    x_max=x_max,
                    y_min=y_min,
                    y_max=y_max,
                    n_u=n_u,
                    n_z=n_z,
                    z_origin_m=z_lo,
                    z_floor_col=zf_c,
                    z_ceil_col=zc_c,
                    arc_t1=arc_t1,
                    arc_sweep=arc_sweep,
                    interior_sign=interior_sign,
                )
            )
            self._wall_counts.append(np.zeros((n_u, n_z), dtype=np.uint32))
            self._wall_depth_sum.append(np.zeros((n_u, n_z), dtype=np.float32))
            self._fg_occ.append(np.zeros((n_u, n_z), dtype=bool))

        self._lut_origin_xy = (0.0, 0.0)
        self._lut_mask = np.zeros((1, 1), dtype=bool)
        if self._compiled:
            self._build_lut()

    def _build_lut(self) -> None:
        cell_m = self.config.lut_cell_m
        x0 = min(cw.x_min for cw in self._compiled) - cell_m
        y0 = min(cw.y_min for cw in self._compiled) - cell_m
        x1 = max(cw.x_max for cw in self._compiled) + cell_m
        y1 = max(cw.y_max for cw in self._compiled) + cell_m
        width = max(1, int(math.ceil((x1 - x0) / cell_m)))
        height = max(1, int(math.ceil((y1 - y0) / cell_m)))
        mask = np.zeros((height, width), dtype=bool)

        for cw in self._compiled:
            n_steps = max(2, int(math.ceil(cw.length_m / (cell_m * 0.5))) + 1)
            ts = np.linspace(0.0, cw.length_m, n_steps)
            if cw.wall.arc_radius_m is not None and cw.wall.arc_center_xy is not None:
                cx, cy = cw.wall.arc_center_xy
                sgn = 1.0 if cw.wall.arc_ccw else -1.0
                ang = cw.arc_t1 + sgn * (ts / cw.wall.arc_radius_m)
                xs = cx + cw.wall.arc_radius_m * np.cos(ang)
                ys = cy + cw.wall.arc_radius_m * np.sin(ang)
            else:
                xs = cw.p1[0] + ts * cw.u_vec[0]
                ys = cw.p1[1] + ts * cw.u_vec[1]
            cx_i = np.clip(np.floor((xs - x0) / cell_m).astype(np.int32), 0, width - 1)
            cy_i = np.clip(np.floor((ys - y0) / cell_m).astype(np.int32), 0, height - 1)
            mask[cy_i, cx_i] = True

        self._lut_origin_xy = (x0, y0)
        # Dilate by 3 cells (0.75 m) to cover wall band + 0.55 m foreground occlusion band.
        self._lut_mask = ndimage.binary_dilation(
            mask, structure=np.ones((3, 3), dtype=bool), iterations=3
        )

    def accumulate_chunk(self, chunk: PointChunk, virtual_mask: np.ndarray | None = None) -> None:
        """Stream one non-virtual PointChunk into per-wall 2 cm (u, z) and foreground grids."""
        if len(chunk.xyz) == 0 or not self._compiled:
            return
        if virtual_mask is not None:
            if len(virtual_mask) != len(chunk.xyz):
                raise ValueError(
                    f"virtual_mask length {len(virtual_mask)} != chunk length {len(chunk.xyz)}"
                )
            pts = chunk.xyz[~np.asarray(virtual_mask, dtype=bool)]
        else:
            pts = chunk.xyz

        z_ok = (pts[:, 2] >= self.z_min_m - 0.20) & (pts[:, 2] <= self.z_max_m + 0.20)
        if not np.any(z_ok):
            return
        pts = pts[z_ok]

        cell_m = self.config.lut_cell_m
        x0, y0 = self._lut_origin_xy
        lut_h, lut_w = self._lut_mask.shape
        cx = np.floor((pts[:, 0] - x0) / cell_m).astype(np.int32)
        cy = np.floor((pts[:, 1] - y0) / cell_m).astype(np.int32)
        in_b = (cx >= 0) & (cx < lut_w) & (cy >= 0) & (cy < lut_h)
        if not np.any(in_b):
            return
        keep = np.zeros(len(pts), dtype=bool)
        keep[in_b] = self._lut_mask[cy[in_b], cx[in_b]]
        if not np.any(keep):
            return
        pts = pts[keep]

        x_order = np.argsort(pts[:, 0], kind="quicksort")
        pts_s = pts[x_order]
        xs_s = pts_s[:, 0]
        px = self.config.pixel_m

        for w_idx, cw in enumerate(self._compiled):
            lo = int(np.searchsorted(xs_s, cw.x_min, side="left"))
            hi = int(np.searchsorted(xs_s, cw.x_max, side="right"))
            if hi <= lo:
                continue
            cand = pts_s[lo:hi]
            y_ok = (cand[:, 1] >= cw.y_min) & (cand[:, 1] <= cw.y_max)
            if not np.any(y_ok):
                continue
            cand = cand[y_ok]

            if cw.wall.arc_radius_m is not None and cw.wall.arc_center_xy is not None:
                cx_a, cy_a = cw.wall.arc_center_xy
                rx = cand[:, 0] - cx_a
                ry = cand[:, 1] - cy_a
                r_dist = np.hypot(rx, ry)
                d_perp = r_dist - cw.wall.arc_radius_m
                ang = np.arctan2(ry, rx)
                d_ang = (
                    (ang - cw.arc_t1) % (2.0 * math.pi)
                    if cw.wall.arc_ccw
                    else (cw.arc_t1 - ang) % (2.0 * math.pi)
                )
                u_coord = d_ang * cw.wall.arc_radius_m
            else:
                dx = cand[:, 0] - cw.p1[0]
                dy = cand[:, 1] - cw.p1[1]
                d_perp = dx * cw.n_vec[0] + dy * cw.n_vec[1]
                u_coord = dx * cw.u_vec[0] + dy * cw.u_vec[1]

            abs_d = np.abs(d_perp)
            in_fg_or_wall = (abs_d <= cw.fg_outer_m) & (u_coord >= 0.0) & (u_coord < cw.length_m)
            if not np.any(in_fg_or_wall):
                continue

            u_sel = u_coord[in_fg_or_wall]
            d_sel = d_perp[in_fg_or_wall]
            abs_sel = abs_d[in_fg_or_wall]
            z_sel = cand[in_fg_or_wall, 2]

            iu = np.clip(np.floor(u_sel / px).astype(np.int32), 0, cw.n_u - 1)
            iz = np.floor((z_sel - cw.z_origin_m) / px).astype(np.int32)
            iz_ok = (iz >= 0) & (iz < cw.n_z)
            if not np.any(iz_ok):
                continue
            iu = iu[iz_ok]
            iz = iz[iz_ok]
            d_sel = d_sel[iz_ok]
            abs_sel = abs_sel[iz_ok]

            in_wall = abs_sel <= cw.wall_half_m
            if np.any(in_wall):
                np.add.at(self._wall_counts[w_idx], (iu[in_wall], iz[in_wall]), 1)
                np.add.at(
                    self._wall_depth_sum[w_idx],
                    (iu[in_wall], iz[in_wall]),
                    d_sel[in_wall].astype(np.float32),
                )
            if cw.interior_sign > 0.0:
                in_fg = d_sel > cw.wall_half_m
            elif cw.interior_sign < 0.0:
                in_fg = d_sel < -cw.wall_half_m
            else:
                in_fg = abs_sel > cw.wall_half_m
            if np.any(in_fg):
                self._fg_occ[w_idx][iu[in_fg], iz[in_fg]] = True


def _wall_column_xy(cw: _CompiledProfileWall, px: float) -> np.ndarray:
    u_centers = (np.arange(cw.n_u, dtype=np.float64) + 0.5) * px
    if cw.wall.arc_radius_m is not None and cw.wall.arc_center_xy is not None:
        cx, cy = cw.wall.arc_center_xy
        sgn = 1.0 if cw.wall.arc_ccw else -1.0
        ang = cw.arc_t1 + sgn * (u_centers / cw.wall.arc_radius_m)
        return np.column_stack(
            (cx + cw.wall.arc_radius_m * np.cos(ang), cy + cw.wall.arc_radius_m * np.sin(ang))
        )
    return cw.p1[None, :] + u_centers[:, None] * cw.u_vec[None, :]


def _project_prior_to_wall(
    prior: PanoramaOpeningPrior, cw: _CompiledProfileWall
) -> tuple[float, float] | None:
    if cw.wall.arc_radius_m is not None:
        return None
    q1 = np.array(prior.p1_xy, dtype=np.float64)
    q2 = np.array(prior.p2_xy, dtype=np.float64)
    mid = 0.5 * (q1 + q2)
    rel_mid = mid - cw.p1
    d_perp = abs(float(np.dot(rel_mid, cw.n_vec)))
    if d_perp > cw.wall_half_m + 0.25:
        return None
    u1 = float(np.dot(q1 - cw.p1, cw.u_vec))
    u2 = float(np.dot(q2 - cw.p1, cw.u_vec))
    u_lo = max(0.0, min(u1, u2))
    u_hi = min(cw.length_m, max(u1, u2))
    if u_hi - u_lo < 0.30:
        return None
    return u_lo, u_hi


def extract_wall_openings(
    profiler: StreamingOpeningProfiler,
    semantic_bev: SemanticBEVBundle,
    panorama_priors: Sequence[PanoramaOpeningPrior] = (),
    *,
    config: OpeningConfig | None = None,
    rejected_out: list[dict[str, object]] | None = None,
) -> tuple[OpeningElement, ...]:
    """Extract millimeter-anchored hosted OpeningElements via two-scale (u, z) profiling."""
    cfg = config if config is not None else profiler.config
    px = cfg.pixel_m
    openings: list[OpeningElement] = []
    struct_8 = np.ones((3, 3), dtype=int)

    for w_idx, cw in enumerate(profiler._compiled):
        counts = profiler._wall_counts[w_idx]
        depth_sum = profiler._wall_depth_sum[w_idx]
        fg_occ = profiler._fg_occ[w_idx]
        n_u, n_z = counts.shape
        if n_u < 3 or n_z < 3:
            continue

        col_xy = _wall_column_xy(cw, px)
        if cw.wall.arc_radius_m is None or cw.wall.arc_center_xy is None:
            p_door = _sample_bev_prob_strip_max(
                col_xy, cw.n_vec, semantic_bev, (3,), cw.wall_half_m
            )
            p_win = _sample_bev_prob_strip_max(col_xy, cw.n_vec, semantic_bev, (4,), cw.wall_half_m)
            p_full = _sample_bev_prob_strip_max(
                col_xy, cw.n_vec, semantic_bev, (5,), cw.wall_half_m
            )
        else:
            acx, acy = cw.wall.arc_center_xy
            radial_raw = col_xy - np.array([[acx, acy]], dtype=np.float64)
            r_norms = np.maximum(np.hypot(radial_raw[:, 0], radial_raw[:, 1]), 1e-12)
            radial_n = radial_raw / r_norms[:, None]
            px_bev = max(float(semantic_bev.pixel_m), 1e-3)
            n_half = max(1, int(math.ceil(cw.wall_half_m / px_bev)))
            offsets = np.linspace(-cw.wall_half_m, cw.wall_half_m, 2 * n_half + 1, dtype=np.float64)
            band_xy = (col_xy[:, None, :] + offsets[None, :, None] * radial_n[:, None, :]).reshape(
                -1, 2
            )
            p_door = np.max(
                _sample_bev_prob(band_xy, semantic_bev, (3,)).reshape(n_u, len(offsets)),
                axis=1,
            )
            p_win = np.max(
                _sample_bev_prob(band_xy, semantic_bev, (4,)).reshape(n_u, len(offsets)),
                axis=1,
            )
            p_full = np.max(
                _sample_bev_prob(band_xy, semantic_bev, (5,)).reshape(n_u, len(offsets)),
                axis=1,
            )
        p_open = np.maximum.reduce((p_door, p_win, p_full))

        # Match any PanoramaOpeningPrior onto this host wall.
        wall_priors: list[tuple[float, float, PanoramaOpeningPrior]] = []
        prior_col_mask = np.zeros(n_u, dtype=bool)
        for prior in panorama_priors:
            if prior.label not in ("closed_door", "window", "glass_partition"):
                continue
            span = _project_prior_to_wall(prior, cw)
            if span is not None:
                wall_priors.append((span[0], span[1], prior))
                c_lo = max(0, int(math.floor(span[0] / px)))
                c_hi = min(n_u, int(math.ceil(span[1] / px)))
                prior_col_mask[c_lo:c_hi] = True

        # Two-scale 6x6 cm uniform sum convolution (suppresses 2 cm Poisson shot noise).
        k_area = float(cfg.smooth_kernel_px * cfg.smooth_kernel_px)
        c_6cm = (
            ndimage.uniform_filter(
                counts.astype(np.float32), size=cfg.smooth_kernel_px, mode="nearest"
            )
            * k_area
        )
        d_6cm_sum = (
            ndimage.uniform_filter(depth_sum, size=cfg.smooth_kernel_px, mode="nearest") * k_area
        )
        d_mean_6cm = np.where(c_6cm > 1e-3, d_6cm_sum / np.maximum(c_6cm, 1e-3), 0.0)

        z_centers = cw.z_origin_m + (np.arange(n_z, dtype=np.float32) + 0.5) * px
        story_valid = (z_centers[None, :] >= cw.z_floor_col[:, None] + 0.02) & (
            z_centers[None, :] <= cw.z_ceil_col[:, None] - 0.02
        )

        # Solid-wall reference density and nominal wall-face depth outside semantic openings.
        solid_cols = (p_open < cfg.sem_solid_max) & (~prior_col_mask)
        solid_cells = story_valid & solid_cols[:, None] & (c_6cm > 0.5)
        if not np.any(solid_cells):
            solid_cells = story_valid & (c_6cm > 0.5)
        if not np.any(solid_cells):
            continue
        solid_med = float(np.median(c_6cm[solid_cells]))
        d_face = float(np.median(d_mean_6cm[solid_cells]))
        if solid_med <= 0.0:
            continue

        # Foreground occlusion guard (4 cm dilated radiator/cabinet mask).
        fg_dilated = (
            ndimage.binary_dilation(fg_occ, iterations=cfg.fg_dilate_px)
            if np.any(fg_occ)
            else fg_occ
        )
        raw_void = story_valid & (c_6cm < cfg.void_rel_thresh * solid_med) & (~fg_dilated)
        # 1-iteration closing then opening bridges thin venetian-blind slats / mullions.
        clean_void = ndimage.binary_closing(raw_void, iterations=1)
        clean_void = ndimage.binary_opening(clean_void, iterations=1)

        phys_win_cols = np.zeros(n_u, dtype=bool)
        ext_open_2d: np.ndarray | None = None
        if cw.wall.is_external:
            elev_recess_raw = (
                story_valid
                & (c_6cm >= cfg.void_rel_thresh * solid_med)
                & (~fg_dilated)
                & (np.abs(d_mean_6cm - d_face) >= cfg.ext_window_recess_min_m)
            )
            elev_recess = ndimage.binary_closing(elev_recess_raw, iterations=1)
            elev_recess = ndimage.binary_opening(elev_recess, iterations=1)
            ext_open_2d = clean_void | elev_recess

            elev_mask = (
                z_centers[None, :] >= cw.z_floor_col[:, None] + cfg.ext_window_sill_min_m
            ) & (z_centers[None, :] <= cw.z_ceil_col[:, None] - cfg.ext_window_head_clearance_m)
            lower_band = (z_centers[None, :] >= cw.z_floor_col[:, None] + 0.05) & (
                z_centers[None, :] < cw.z_floor_col[:, None] + cfg.ext_window_sill_min_m
            )
            elev_void_h = np.sum(ext_open_2d & elev_mask, axis=1).astype(np.float64) * px
            lower_count = np.maximum(np.sum(lower_band, axis=1), 1)
            floor_void_frac = (
                np.sum(ext_open_2d & lower_band, axis=1).astype(np.float64) / lower_count
            )
            phys_raw = (elev_void_h >= cfg.ext_window_min_void_height_m) & (floor_void_frac < 0.50)
            phys_lbl, n_phys = ndimage.label(phys_raw)
            for p_id in range(1, n_phys + 1):
                p_mask = phys_lbl == p_id
                if float(p_mask.sum()) * px >= cfg.ext_window_min_width_m:
                    phys_win_cols |= p_mask

        # Physical interior-door candidate path: recovers open or flush-recessed interior
        # doors when PlanNet p_door is muted (0.12..0.29) in cluttered/commercial scans.
        phys_door_cols = np.zeros(n_u, dtype=bool)
        if not cw.wall.is_external:
            door_band = (z_centers[None, :] >= cw.z_floor_col[:, None] + 0.05) & (
                z_centers[None, :] <= cw.z_floor_col[:, None] + 1.95
            )
            int_recess_raw = (
                story_valid
                & (c_6cm >= cfg.void_rel_thresh * solid_med)
                & (~fg_dilated)
                & (np.abs(d_mean_6cm - d_face) >= cfg.jamb_recess_min_m)
            )
            int_recess = ndimage.binary_opening(
                ndimage.binary_closing(int_recess_raw, iterations=1), iterations=1
            )
            void_h = np.sum(clean_void & door_band, axis=1).astype(np.float64) * px
            recess_h = np.sum((clean_void | int_recess) & door_band, axis=1).astype(np.float64) * px
            # Strong floor-grounded void OR muted p_door (>=0.12) backed by >=2 cm recess
            door_col_raw = (void_h >= 1.65) | ((p_door >= 0.12) & (recess_h >= 1.65))
            d_lbl, n_d = ndimage.label(door_col_raw)
            for d_id in range(1, n_d + 1):
                d_mask = d_lbl == d_id
                if float(d_mask.sum()) * px >= 0.60:
                    phys_door_cols |= d_mask

        # Candidate opening u-intervals gated by semantic p_open, prior, or physical void/recess.
        cand_cols = (p_open >= cfg.sem_open_min) | prior_col_mask | phys_win_cols | phys_door_cols
        cand_cols = ndimage.binary_closing(cand_cols, iterations=3)
        col_lbl, n_intervals = ndimage.label(cand_cols)

        wall_emitted: list[OpeningElement] = []
        for int_id in range(1, n_intervals + 1):
            c_idx = np.flatnonzero(col_lbl == int_id)
            if c_idx.size == 0:
                continue
            u_c_lo = max(0, int(c_idx[0]) - 2)
            u_c_hi = min(n_u, int(c_idx[-1]) + 3)
            if (u_c_hi - u_c_lo) * px < cfg.min_open_width_m:
                continue

            sub_void = clean_void[u_c_lo:u_c_hi, :]
            v_lbl, n_vcomp = ndimage.label(sub_void, structure=struct_8)
            qualifying_void_boxes: list[tuple[float, tuple[int, int, int, int]]] = []
            for vc in range(1, n_vcomp + 1):
                m_vc = v_lbl == vc
                area = float(m_vc.sum()) * (px * px)
                if area < cfg.min_void_area_m2:
                    continue
                us_v, zs_v = np.nonzero(m_vc)
                h_m = (int(zs_v.max()) - int(zs_v.min()) + 1) * px
                w_m = (int(us_v.max()) - int(us_v.min()) + 1) * px
                if w_m >= cfg.min_open_width_m and h_m >= cfg.min_open_height_m:
                    qualifying_void_boxes.append(
                        (
                            area,
                            (
                                u_c_lo + int(us_v.min()),
                                u_c_lo + int(us_v.max()) + 1,
                                int(zs_v.min()),
                                int(zs_v.max()) + 1,
                            ),
                        )
                    )
            qualifying_void_boxes.sort(key=lambda item: item[1][0])
            best_area = max((a for a, _ in qualifying_void_boxes), default=0.0)
            best_box = (
                max(qualifying_void_boxes, key=lambda item: item[0])[1]
                if qualifying_void_boxes
                else None
            )

            use_ext_box = False
            ext_box: tuple[int, int, int, int] | None = None
            ext_area = 0.0
            ext_void_frac = 0.0
            if cw.wall.is_external and ext_open_2d is not None:
                sub_ext = ext_open_2d[u_c_lo:u_c_hi, :]
                e_lbl, n_ecomp = ndimage.label(sub_ext, structure=struct_8)
                for ec in range(1, n_ecomp + 1):
                    m_ec = e_lbl == ec
                    area = float(m_ec.sum()) * (px * px)
                    if area > ext_area:
                        us_e, zs_e = np.nonzero(m_ec)
                        h_m = (int(zs_e.max()) - int(zs_e.min()) + 1) * px
                        w_m = (int(us_e.max()) - int(us_e.min()) + 1) * px
                        if w_m >= cfg.min_open_width_m and h_m >= cfg.min_open_height_m:
                            ext_area = area
                            ext_box = (
                                u_c_lo + int(us_e.min()),
                                u_c_lo + int(us_e.max()) + 1,
                                int(zs_e.min()),
                                int(zs_e.max()) + 1,
                            )
                            ext_void_frac = float(np.sum(sub_void & m_ec)) / max(int(m_ec.sum()), 1)
                if (
                    ext_box is not None
                    and ext_area >= cfg.min_void_area_m2
                    and (best_box is None or ext_area > 1.25 * best_area)
                ):
                    use_ext_box = True

            matching_priors = [
                pr
                for (pu0, pu1, pr) in wall_priors
                if min(pu1, u_c_hi * px) - max(pu0, u_c_lo * px) > 0.20
            ]
            pano_ids = tuple(
                sorted({img_id for pr in matching_priors for img_id in pr.supporting_image_ids})
            )

            candidate_spans: list[tuple[float, float, float, float, OpeningSource]] = []
            if use_ext_box and ext_box is not None:
                u0_i, u1_i, z0_i, z1_i = ext_box
                ext_src: OpeningSource = (
                    "density_drop"
                    if ext_void_frac >= 0.40
                    else ("jamb_recess+pano" if matching_priors else "jamb_recess")
                )
                candidate_spans.append(
                    (
                        u0_i * px,
                        u1_i * px,
                        cw.z_origin_m + z0_i * px,
                        cw.z_origin_m + z1_i * px,
                        ext_src,
                    )
                )
            elif qualifying_void_boxes:
                for _, (u0_i, u1_i, z0_i, z1_i) in qualifying_void_boxes:
                    candidate_spans.append(
                        (
                            u0_i * px,
                            u1_i * px,
                            cw.z_origin_m + z0_i * px,
                            cw.z_origin_m + z1_i * px,
                            "density_drop",
                        )
                    )
            else:
                # Jamb-recess path for flush closed doors & frameless glazing.
                sub_dense = story_valid[u_c_lo:u_c_hi, :] & (
                    c_6cm[u_c_lo:u_c_hi, :] >= cfg.void_rel_thresh * solid_med
                )
                recess_mask = sub_dense & (
                    np.abs(d_mean_6cm[u_c_lo:u_c_hi, :] - d_face) >= cfg.jamb_recess_min_m
                )
                recess_mask = ndimage.binary_closing(recess_mask, iterations=1)
                recess_mask = ndimage.binary_opening(recess_mask, iterations=1)
                r_lbl, n_rcomp = ndimage.label(recess_mask, structure=struct_8)
                best_r_area = 0.0
                best_r_box: tuple[int, int, int, int] | None = None
                for rc in range(1, n_rcomp + 1):
                    m_rc = r_lbl == rc
                    area = float(m_rc.sum()) * (px * px)
                    if area > best_r_area:
                        us_r, zs_r = np.nonzero(m_rc)
                        h_m = (int(zs_r.max()) - int(zs_r.min()) + 1) * px
                        w_m = (int(us_r.max()) - int(us_r.min()) + 1) * px
                        if w_m >= cfg.min_open_width_m and h_m >= cfg.min_open_height_m:
                            best_r_area = area
                            best_r_box = (
                                u_c_lo + int(us_r.min()),
                                u_c_lo + int(us_r.max()) + 1,
                                int(zs_r.min()),
                                int(zs_r.max()) + 1,
                            )

                if best_r_box is not None and best_r_area >= cfg.min_void_area_m2:
                    u0_i, u1_i, z0_i, z1_i = best_r_box
                    candidate_spans.append(
                        (
                            u0_i * px,
                            u1_i * px,
                            cw.z_origin_m + z0_i * px,
                            cw.z_origin_m + z1_i * px,
                            "jamb_recess+pano" if matching_priors else "jamb_recess",
                        )
                    )
                elif matching_priors:
                    best_pr = max(matching_priors, key=lambda pr: pr.confidence)
                    span_pr = _project_prior_to_wall(best_pr, cw)
                    if span_pr is None:
                        continue
                    candidate_spans.append(
                        (
                            span_pr[0],
                            span_pr[1],
                            best_pr.z_sill_m,
                            best_pr.z_head_m,
                            "pano_prior_only",
                        )
                    )
                else:
                    continue

            for u_start, u_end, z_sill, z_head, source in candidate_spans:
                # Clamp u to [end_margin_m, length_m - end_margin_m].
                u_start = max(cfg.end_margin_m, float(u_start))
                u_end = min(cw.length_m - cfg.end_margin_m, float(u_end))
                if u_end - u_start < cfg.min_open_width_m:
                    if rejected_out is not None:
                        rejected_out.append(
                            {
                                "host_wall_id": int(cw.wall.wall_id),
                                "reason": "below_min_open_width",
                                "u_start_m": round(float(u_start), 3),
                                "u_end_m": round(float(u_end), 3),
                                "width_m": round(float(u_end - u_start), 3),
                                "height_m": round(float(z_head - z_sill), 3),
                            }
                        )
                    continue

                # Snap sill/head to local z_floor/z_ceil within tolerances.
                c_slice = slice(
                    max(0, int(math.floor(u_start / px))),
                    min(n_u, max(1, int(math.ceil(u_end / px)))),
                )
                local_floor = float(np.median(cw.z_floor_col[c_slice]))
                local_ceil = float(np.median(cw.z_ceil_col[c_slice]))

                if abs(z_sill - local_floor) <= cfg.floor_snap_tol_m or z_sill < local_floor:
                    z_sill = local_floor
                if abs(z_head - local_ceil) <= cfg.ceil_snap_tol_m or z_head > local_ceil:
                    z_head = local_ceil

                z_sill = max(cw.wall.z_bottom_m, float(z_sill))
                z_head = min(cw.wall.z_top_m, float(z_head))
                open_h = float(z_head - z_sill)
                if open_h < cfg.min_open_height_m:
                    if rejected_out is not None:
                        rejected_out.append(
                            {
                                "host_wall_id": int(cw.wall.wall_id),
                                "reason": "below_min_open_height",
                                "u_start_m": round(float(u_start), 3),
                                "u_end_m": round(float(u_end), 3),
                                "width_m": round(float(u_end - u_start), 3),
                                "height_m": round(open_h, 3),
                            }
                        )
                    continue

                # Classify opening archetype from geometry + semantic probabilities.
                touches_floor = (z_sill - local_floor) <= cfg.floor_snap_tol_m
                touches_ceil = (local_ceil - z_head) <= cfg.ceil_snap_tol_m
                has_sem_or_prior = bool(float(np.max(p_open[c_slice])) >= cfg.sem_open_min) or bool(
                    matching_priors
                )
                has_phys_door = (not cw.wall.is_external) and bool(np.any(phys_door_cols[c_slice]))
                if (not has_sem_or_prior) and (not has_phys_door) and touches_floor:
                    if rejected_out is not None:
                        rejected_out.append(
                            {
                                "host_wall_id": int(cw.wall.wall_id),
                                "reason": "floor_void_without_sem_or_phys_door",
                                "u_start_m": round(float(u_start), 3),
                                "u_end_m": round(float(u_end), 3),
                                "width_m": round(float(u_end - u_start), 3),
                                "height_m": round(open_h, 3),
                            }
                        )
                    continue

                mean_pd = float(np.mean(p_door[c_slice]))
                mean_pw = float(np.mean(p_win[c_slice]))
                mean_pf = float(np.mean(p_full[c_slice]))

                kind: OpeningKind
                if touches_floor and touches_ceil:
                    kind = "full_opening"
                elif touches_floor:
                    if open_h < cfg.min_door_height_m:
                        if rejected_out is not None:
                            rejected_out.append(
                                {
                                    "host_wall_id": int(cw.wall.wall_id),
                                    "reason": "below_min_door_height",
                                    "u_start_m": round(float(u_start), 3),
                                    "u_end_m": round(float(u_end), 3),
                                    "width_m": round(float(u_end - u_start), 3),
                                    "height_m": round(open_h, 3),
                                    "z_sill_m": round(float(z_sill), 3),
                                    "z_head_m": round(float(z_head), 3),
                                }
                            )
                        continue
                    kind = (
                        "full_opening" if (mean_pf > mean_pd + 0.25 and mean_pf > 0.50) else "door"
                    )
                else:
                    kind = "window"

                sem_conf = max(mean_pd, mean_pw, mean_pf)
                if matching_priors:
                    sem_conf = max(sem_conf, max(pr.confidence for pr in matching_priors))
                if not has_sem_or_prior:
                    sem_conf = max(sem_conf, cfg.ext_window_phys_conf)

                # Enforce non-overlapping openings on the same host wall.
                if any(
                    min(u_end, prev.u_end_m) - max(u_start, prev.u_start_m) > 0.0
                    for prev in wall_emitted
                ):
                    continue

                # Inferred connectors with zero face support need independent jamb evidence.
                is_inferred_connector = (
                    len(cw.wall.source_face_ids) == 0
                    and float(cw.wall.tile_support_frac) < cfg.min_host_tile_support_frac
                )
                if is_inferred_connector and source != "jamb_recess":
                    if rejected_out is not None:
                        rejected_out.append(
                            {
                                "host_wall_id": int(cw.wall.wall_id),
                                "reason": "inferred_connector_without_jamb_evidence",
                                "u_start_m": round(float(u_start), 3),
                                "u_end_m": round(float(u_end), 3),
                                "width_m": round(float(u_end - u_start), 3),
                                "height_m": round(open_h, 3),
                            }
                        )
                    continue

                elem = OpeningElement(
                    opening_id=len(openings) + len(wall_emitted),
                    host_wall_id=cw.wall.wall_id,
                    kind=kind,
                    u_start_m=u_start,
                    u_end_m=u_end,
                    z_sill_m=z_sill,
                    z_head_m=z_head,
                    confidence=float(np.clip(sem_conf, 0.0, 1.0)),
                    source=source,
                    panorama_image_ids=pano_ids,
                )
                wall_emitted.append(elem)

        openings.extend(wall_emitted)

    all_walls = tuple(cw.wall for cw in profiler._compiled)
    return filter_openings_against_walls(
        tuple(openings),
        all_walls,
        config=cfg,
        rejected_out=rejected_out,
    )


def _wall_footprint_polygon(wall: WallSegment) -> object | None:
    """Build a Shapely 2D finite (flat-capped) footprint polygon matching IFC wall export."""
    if wall.arc_radius_m is not None:
        return None
    try:
        from shapely.geometry import LineString
    except ImportError:
        return None
    p1 = np.asarray(wall.p1_xy, dtype=np.float64)
    p2 = np.asarray(wall.p2_xy, dtype=np.float64)
    if float(np.hypot(*(p2 - p1))) < 1e-4 or float(wall.thickness_m) <= 1e-4:
        return None
    return LineString([tuple(p1), tuple(p2)]).buffer(
        0.5 * float(wall.thickness_m), cap_style="flat", join_style="mitre"
    )


def _opening_clearance_metrics(
    opening: OpeningElement,
    host_wall: WallSegment,
    other_walls: Sequence[WallSegment],
    z_fractions: Sequence[float] = (0.20, 0.50, 0.80),
) -> tuple[float | None, float | None, float, float, float]:
    """Compute (occupied_frac, clear_strip_m, u_clear_start, u_clear_end, nominal_width_m)."""
    nominal_w = float(opening.u_end_m - opening.u_start_m)
    if host_wall.arc_radius_m is not None or nominal_w <= 1e-4:
        return 0.0, nominal_w, float(opening.u_start_m), float(opening.u_end_m), nominal_w
    try:
        from shapely.geometry import LineString, Polygon
        from shapely.ops import unary_union
    except ImportError:
        return None, None, float(opening.u_start_m), float(opening.u_end_m), nominal_w

    p1 = np.asarray(host_wall.p1_xy, dtype=np.float64)
    p2 = np.asarray(host_wall.p2_xy, dtype=np.float64)
    axis = p2 - p1
    wall_len = float(np.hypot(axis[0], axis[1]))
    if wall_len < 1e-6:
        return 0.0, nominal_w, float(opening.u_start_m), float(opening.u_end_m), nominal_w
    t_vec = axis / wall_len
    n_vec = np.array([-t_vec[1], t_vec[0]], dtype=np.float64)
    half_t = 0.5 * float(host_wall.thickness_m)

    c0 = p1 + opening.u_start_m * t_vec - half_t * n_vec
    c1 = p1 + opening.u_end_m * t_vec - half_t * n_vec
    c2 = p1 + opening.u_end_m * t_vec + half_t * n_vec
    c3 = p1 + opening.u_start_m * t_vec + half_t * n_vec
    open_poly = Polygon([tuple(c0), tuple(c1), tuple(c2), tuple(c3)])
    if open_poly.is_empty or open_poly.area <= 1e-6:
        return 0.0, nominal_w, float(opening.u_start_m), float(opening.u_end_m), nominal_w

    open_h = float(opening.z_head_m - opening.z_sill_m)
    z_levels = [float(opening.z_sill_m) + float(f) * open_h for f in z_fractions]

    obstructing_polys = []
    for w_other in other_walls:
        if w_other.wall_id == host_wall.wall_id or w_other.arc_radius_m is not None:
            continue
        if not any(w_other.z_bottom_m < z_t < w_other.z_top_m for z_t in z_levels):
            continue
        wp = _wall_footprint_polygon(w_other)
        if wp is not None and not wp.is_empty and wp.intersects(open_poly):
            obstructing_polys.append(wp)

    if not obstructing_polys:
        return 0.0, nominal_w, float(opening.u_start_m), float(opening.u_end_m), nominal_w

    obst_union = unary_union(obstructing_polys)
    inter = open_poly.intersection(obst_union)
    occupied_frac = float(inter.area / max(open_poly.area, 1e-9))

    step_m = 0.01
    n_steps = max(2, int(math.ceil(nominal_w / step_m)))
    u_edges = np.linspace(float(opening.u_start_m), float(opening.u_end_m), n_steps + 1)
    u_mids = 0.5 * (u_edges[:-1] + u_edges[1:])
    clear_mask = np.ones(n_steps, dtype=bool)
    for i, u_m in enumerate(u_mids):
        q_a = p1 + float(u_m) * t_vec - (half_t - 1e-4) * n_vec
        q_b = p1 + float(u_m) * t_vec + (half_t - 1e-4) * n_vec
        if LineString([tuple(q_a), tuple(q_b)]).intersects(obst_union):
            clear_mask[i] = False

    best_len = 0.0
    best_u0 = float(opening.u_start_m)
    best_u1 = float(opening.u_start_m)
    run_start: int | None = None
    for i in range(n_steps + 1):
        is_ok = i < n_steps and bool(clear_mask[i])
        if is_ok and run_start is None:
            run_start = i
        elif (not is_ok) and run_start is not None:
            u0 = float(u_edges[run_start])
            u1 = float(u_edges[i])
            if (u1 - u0) > best_len:
                best_len = u1 - u0
                best_u0 = u0
                best_u1 = u1
            run_start = None

    return occupied_frac, best_len, best_u0, best_u1, nominal_w


def audit_opening_clearances(
    openings: Sequence[OpeningElement],
    walls: Sequence[WallSegment],
    *,
    z_fractions: Sequence[float] = (0.20, 0.50, 0.80),
) -> list[dict[str, float | int | str | bool | None]]:
    """Audit each opening's footprint against every other wall and report lost width."""
    wall_by_id = {w.wall_id: w for w in walls}
    results: list[dict[str, float | int | str | bool | None]] = []
    for op in openings:
        host = wall_by_id.get(op.host_wall_id)
        if host is None:
            continue
        occ, clear_w, u0, u1, nom_w = _opening_clearance_metrics(
            op, host, walls, z_fractions=z_fractions
        )
        if occ is None or clear_w is None:
            results.append(
                {
                    "opening_id": int(op.opening_id),
                    "host_wall_id": int(op.host_wall_id),
                    "kind": str(op.kind),
                    "clearance_check_available": False,
                    "nominal_width_m": round(nom_w, 4),
                    "clear_strip_m": None,
                    "occupied_frac": None,
                    "lost_left_m": None,
                    "lost_right_m": None,
                }
            )
            continue
        lost_left = max(0.0, u0 - float(op.u_start_m)) if clear_w > 0.0 else nom_w
        lost_right = max(0.0, float(op.u_end_m) - u1) if clear_w > 0.0 else nom_w
        results.append(
            {
                "opening_id": int(op.opening_id),
                "host_wall_id": int(op.host_wall_id),
                "kind": str(op.kind),
                "clearance_check_available": True,
                "nominal_width_m": round(nom_w, 4),
                "clear_strip_m": round(clear_w, 4),
                "occupied_frac": round(occ, 4),
                "lost_left_m": round(lost_left, 4),
                "lost_right_m": round(lost_right, 4),
            }
        )
    return results


def filter_openings_against_walls(
    openings: Sequence[OpeningElement],
    walls: Sequence[WallSegment],
    *,
    config: OpeningConfig | None = None,
    rejected_out: list[dict[str, object]] | None = None,
) -> tuple[OpeningElement, ...]:
    """Trim or reject openings obstructed by neighboring walls beyond the limit."""
    if not openings or not walls:
        return tuple(openings)
    cfg = config if config is not None else OpeningConfig()
    wall_by_id = {w.wall_id: w for w in walls}
    kept: list[OpeningElement] = []

    for op in openings:
        host = wall_by_id.get(op.host_wall_id)
        if host is None or host.arc_radius_m is not None:
            kept.append(op)
            continue
        occ, clear_w, u0, u1, nom_w = _opening_clearance_metrics(
            op, host, walls, z_fractions=cfg.opening_clearance_z_fractions
        )
        if occ is None or clear_w is None:
            kept.append(op)
            continue
        if occ <= cfg.max_opening_obstruction_frac and clear_w >= cfg.min_open_width_m:
            kept.append(op)
            continue

        min_w = cfg.ext_window_min_width_m if op.kind == "window" else cfg.min_open_width_m
        if clear_w >= min_w:
            trimmed = OpeningElement(
                opening_id=len(kept),
                host_wall_id=op.host_wall_id,
                kind=op.kind,
                u_start_m=u0,
                u_end_m=u1,
                z_sill_m=op.z_sill_m,
                z_head_m=op.z_head_m,
                confidence=op.confidence,
                source=op.source,
                panorama_image_ids=op.panorama_image_ids,
            )
            occ_t, clear_t, _, _, _ = _opening_clearance_metrics(
                trimmed, host, walls, z_fractions=cfg.opening_clearance_z_fractions
            )
            if (
                occ_t is not None
                and clear_t is not None
                and occ_t <= cfg.max_opening_obstruction_frac
                and clear_t >= min_w
            ):
                if rejected_out is not None:
                    rejected_out.append(
                        {
                            "host_wall_id": int(op.host_wall_id),
                            "opening_id": int(op.opening_id),
                            "kind": str(op.kind),
                            "action": "trimmed",
                            "reason": "trimmed_for_adjacent_wall_clearance",
                            "u_start_before_m": round(float(op.u_start_m), 3),
                            "u_end_before_m": round(float(op.u_end_m), 3),
                            "u_start_after_m": round(float(u0), 3),
                            "u_end_after_m": round(float(u1), 3),
                            "nominal_width_m": round(nom_w, 3),
                            "clear_strip_m": round(clear_w, 3),
                            "occupied_frac": round(occ, 4),
                        }
                    )
                kept.append(trimmed)
                continue

        if rejected_out is not None:
            rejected_out.append(
                {
                    "host_wall_id": int(op.host_wall_id),
                    "opening_id": int(op.opening_id),
                    "kind": str(op.kind),
                    "action": "rejected",
                    "reason": "obstructed_by_adjacent_wall",
                    "u_start_m": round(float(op.u_start_m), 3),
                    "u_end_m": round(float(op.u_end_m), 3),
                    "nominal_width_m": round(nom_w, 3),
                    "clear_strip_m": round(clear_w, 3),
                    "occupied_frac": round(occ, 4),
                }
            )

    return tuple(
        OpeningElement(
            opening_id=idx,
            host_wall_id=op.host_wall_id,
            kind=op.kind,
            u_start_m=op.u_start_m,
            u_end_m=op.u_end_m,
            z_sill_m=op.z_sill_m,
            z_head_m=op.z_head_m,
            confidence=op.confidence,
            source=op.source,
            panorama_image_ids=op.panorama_image_ids,
        )
        for idx, op in enumerate(kept)
    )
