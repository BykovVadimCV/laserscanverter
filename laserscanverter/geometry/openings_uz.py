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
from laserscanverter.geometry.hysac_fit import _sample_bev_prob
from laserscanverter.preprocess.level_isolation import query_level_heights


@dataclass(frozen=True)
class OpeningConfig:
    """Configuration for two-scale 2 cm (u, z) opening extraction and occlusion guards."""

    pixel_m: float = 0.02
    lut_cell_m: float = 0.25
    wall_band_pad_m: float = 0.06
    fg_band_depth_m: float = 0.55
    smooth_kernel_px: int = 3
    void_rel_thresh: float = 0.22
    min_open_width_m: float = 0.45
    min_open_height_m: float = 0.40
    min_void_area_m2: float = 0.25
    jamb_recess_min_m: float = 0.020
    fg_dilate_px: int = 2
    sem_open_min: float = 0.30
    sem_solid_max: float = 0.20
    floor_snap_tol_m: float = 0.12
    ceil_snap_tol_m: float = 0.12
    end_margin_m: float = 0.02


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
                pad = fg_outer + 0.05
                x_min = min(wall.p1_xy[0], wall.p2_xy[0]) - pad
                x_max = max(wall.p1_xy[0], wall.p2_xy[0]) + pad
                y_min = min(wall.p1_xy[1], wall.p2_xy[1]) - pad
                y_max = max(wall.p1_xy[1], wall.p2_xy[1]) + pad
                arc_t1 = 0.0
                arc_sweep = 0.0

            zf_c, zc_c, _ = query_level_heights(envelope, col_xy)
            zf_c = np.where(np.isfinite(zf_c), zf_c, wall.z_bottom_m).astype(np.float32)
            zc_c = np.where(np.isfinite(zc_c), zc_c, wall.z_top_m).astype(np.float32)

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
        p_door = _sample_bev_prob(col_xy, semantic_bev, (3,))
        p_win = _sample_bev_prob(col_xy, semantic_bev, (4,))
        p_full = _sample_bev_prob(col_xy, semantic_bev, (5,))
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

        # Candidate opening u-intervals gated by semantic p_open >= 0.30 or PanoramaOpeningPrior.
        cand_cols = (p_open >= cfg.sem_open_min) | prior_col_mask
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
            best_area = 0.0
            best_box: tuple[int, int, int, int] | None = None
            for vc in range(1, n_vcomp + 1):
                m_vc = v_lbl == vc
                area = float(m_vc.sum()) * (px * px)
                if area > best_area:
                    us_v, zs_v = np.nonzero(m_vc)
                    h_m = (int(zs_v.max()) - int(zs_v.min()) + 1) * px
                    w_m = (int(us_v.max()) - int(us_v.min()) + 1) * px
                    if w_m >= cfg.min_open_width_m and h_m >= cfg.min_open_height_m:
                        best_area = area
                        best_box = (
                            u_c_lo + int(us_v.min()),
                            u_c_lo + int(us_v.max()) + 1,
                            int(zs_v.min()),
                            int(zs_v.max()) + 1,
                        )

            matching_priors = [
                pr
                for (pu0, pu1, pr) in wall_priors
                if min(pu1, u_c_hi * px) - max(pu0, u_c_lo * px) > 0.20
            ]
            pano_ids = tuple(
                sorted({img_id for pr in matching_priors for img_id in pr.supporting_image_ids})
            )

            source: OpeningSource
            if best_box is not None and best_area >= cfg.min_void_area_m2:
                u0_i, u1_i, z0_i, z1_i = best_box
                u_start = u0_i * px
                u_end = u1_i * px
                z_sill = cw.z_origin_m + z0_i * px
                z_head = cw.z_origin_m + z1_i * px
                source = "density_drop"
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
                    u_start = u0_i * px
                    u_end = u1_i * px
                    z_sill = cw.z_origin_m + z0_i * px
                    z_head = cw.z_origin_m + z1_i * px
                    source = "jamb_recess+pano" if matching_priors else "jamb_recess"
                elif matching_priors:
                    best_pr = max(matching_priors, key=lambda pr: pr.confidence)
                    span_pr = _project_prior_to_wall(best_pr, cw)
                    if span_pr is None:
                        continue
                    u_start, u_end = span_pr
                    z_sill, z_head = best_pr.z_sill_m, best_pr.z_head_m
                    source = "pano_prior_only"
                else:
                    continue

            # Clamp u to [end_margin_m, length_m - end_margin_m].
            u_start = max(cfg.end_margin_m, float(u_start))
            u_end = min(cw.length_m - cfg.end_margin_m, float(u_end))
            if u_end - u_start < cfg.min_open_width_m:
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
            if z_head - z_sill < cfg.min_open_height_m:
                continue

            # Classify opening archetype from geometry + semantic probabilities.
            touches_floor = (z_sill - local_floor) <= cfg.floor_snap_tol_m
            touches_ceil = (local_ceil - z_head) <= cfg.ceil_snap_tol_m
            mean_pd = float(np.mean(p_door[c_slice]))
            mean_pw = float(np.mean(p_win[c_slice]))
            mean_pf = float(np.mean(p_full[c_slice]))

            kind: OpeningKind
            if touches_floor and touches_ceil:
                kind = "full_opening"
            elif touches_floor:
                kind = "full_opening" if (mean_pf > mean_pd + 0.25 and mean_pf > 0.50) else "door"
            else:
                kind = "window"

            sem_conf = max(mean_pd, mean_pw, mean_pf)
            if matching_priors:
                sem_conf = max(sem_conf, max(pr.confidence for pr in matching_priors))

            # Enforce non-overlapping openings on the same host wall.
            if any(
                min(u_end, prev.u_end_m) - max(u_start, prev.u_start_m) > 0.0
                for prev in wall_emitted
            ):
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

    return tuple(openings)
