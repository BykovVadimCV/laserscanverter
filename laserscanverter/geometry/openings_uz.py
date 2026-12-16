from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
from scipy import ndimage

from laserscanverter.contracts import (
    LevelEnvelope,
    OpeningCandidateLog,
    OpeningElement,
    OpeningKind,
    OpeningSource,
    PanoramaOpeningPrior,
    PointChunk,
    SemanticBEVBundle,
    WallSegment,
    WallTopologyGraph,
)
from laserscanverter.geometry.hysac_fit import _sample_bev_prob, _sample_bev_prob_strip_max
from laserscanverter.preprocess.level_isolation import sample_wall_heights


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
    window_pier_min_width_m: float = 0.16
    phys_door_min_solid_wall_frac: float = 0.30
    phys_door_max_fg_occ_frac: float = 0.40
    phys_door_min_solid_pts_6cm: float = 4.0
    phys_door_min_height_m: float = 1.65
    phys_door_min_width_m: float = 0.60
    phys_door_recess_sem_min: float = 0.12
    phys_door_conf: float = 0.60
    recessed_door_max_sill_m: float = 0.25
    recessed_door_min_mean_prob: float = 0.75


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
    profile = sample_wall_heights(envelope, col_xy, col_normals, thickness_m, offset_m)
    # Do not let an unconfirmed raised sample lift the sill above its fitted host.
    floor = np.where(profile.floor_step_depth_corroborated, profile.floor, wall_z_bot)
    ceiling = np.where(profile.ceiling_observed, profile.ceiling, wall_z_top)
    return floor.astype(np.float32), ceiling.astype(np.float32)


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
        self._passage: dict[int, np.ndarray] = {}
        self._pane_grids: dict[int, tuple[np.ndarray, np.ndarray]] = {}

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
                p1 += wall.body_offset_m * n_vec
                p2 += wall.body_offset_m * n_vec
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
            if (
                wall.unsupported_closure
                and wall.is_external
                and wall.arc_radius_m is None
                and not wall.has_sloped_ceiling
                and wall.z_top_m - wall.z_bottom_m >= 2.0
            ):
                self._passage[wall.wall_id] = np.zeros((int(length_m / 0.1), 8), dtype=np.int64)
            if wall.is_external and wall.arc_radius_m is None:
                shape = ((n_u + 4) // 5, (n_z + 4) // 5)
                self._pane_grids[wall.wall_id] = (np.zeros(shape), np.zeros(shape, dtype=np.uint32))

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

            passage = self._passage.get(cw.wall.wall_id)
            if passage is not None:
                _accumulate_passage(passage, cw.wall, u_sel, d_sel, z_sel)
            iu = np.clip(np.floor(u_sel / px).astype(np.int32), 0, cw.n_u - 1)
            iz = np.floor((z_sel - cw.z_origin_m) / px).astype(np.int32)
            iz_ok = (iz >= 0) & (iz < cw.n_z)
            if not np.any(iz_ok):
                continue
            iu = iu[iz_ok]
            iz = iz[iz_ok]
            d_sel = d_sel[iz_ok]
            abs_sel = abs_sel[iz_ok]

            # Keep exterior returns beyond the original wall band. A coarse grid
            # gives each patch one vote, independent of local scan density.
            grid = self._pane_grids.get(cw.wall.wall_id)
            if grid is not None:
                bins = (iu // 5, iz // 5)
                np.add.at(grid[0], bins, d_sel)
                np.add.at(grid[1], bins, 1)
            in_wall = abs_sel <= cw.wall_half_m
            if np.any(in_wall):
                np.add.at(self._wall_counts[w_idx], (iu[in_wall], iz[in_wall]), 1)
                np.add.at(
                    self._wall_depth_sum[w_idx],
                    (iu[in_wall], iz[in_wall]),
                    # Interior partitions are seen from both rooms. Signed returns
                    # from their opposite faces cancel and mimic a recessed panel.
                    # Use distance from the axis there; retain the signed facade
                    # profile for one-sided glazing and exterior reveal logic.
                    (d_sel if cw.wall.is_external else abs_sel)[in_wall].astype(np.float32),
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


def _runs(mask: np.ndarray) -> list[slice]:
    """Half-open contiguous intervals on the wall axis."""
    edges = np.flatnonzero(np.diff(mask.astype(np.int8), prepend=0, append=0))
    return [slice(int(lo), int(hi)) for lo, hi in edges.reshape(-1, 2)]


def _split_window_piers(
    candidates: np.ndarray, physical: np.ndarray, solid: np.ndarray, min_cols: int
) -> None:
    """Separate window spans only across a continuous, observed wall pier."""
    for span in _runs(candidates):
        windows = _runs(physical[span])
        for left, right in zip(windows, windows[1:], strict=False):
            gap = slice(span.start + left.stop, span.start + right.start)
            for pier in _runs(solid[gap]):
                if pier.stop - pier.start >= min_cols:
                    candidates[gap.start + pier.start : gap.start + pier.stop] = False


@dataclass
class _CandidateTrace:
    logs: list[OpeningCandidateLog] | None
    level_id: int
    host: _CompiledProfileWall
    px: float
    triggers: dict[str, np.ndarray]
    door: np.ndarray
    window: np.ndarray
    full: np.ndarray
    void_height: np.ndarray
    recess_height: np.ndarray
    solid_med: float
    solid_fraction: float
    foreground: np.ndarray

    def record(
        self,
        span: slice,
        rejection: str | None = None,
        *,
        opening: OpeningElement | None = None,
        local_floor: float | None = None,
        local_ceil: float | None = None,
        pre_recovery_sill: float | None = None,
        base_face_frac: float | None = None,
        inward_support_m: float | None = None,
        recovery_blockers: tuple[str, ...] = (),
    ) -> None:
        if self.logs is None:
            return
        self.logs.append(
            OpeningCandidateLog(
                level_id=self.level_id,
                host_wall_id=self.host.wall.wall_id,
                u_start_m=opening.u_start_m if opening else span.start * self.px,
                u_end_m=opening.u_end_m
                if opening
                else min(span.stop * self.px, self.host.length_m),
                triggers=tuple(name for name, mask in self.triggers.items() if mask[span].any()),
                mean_p_door=float(np.mean(self.door[span])),
                mean_p_window=float(np.mean(self.window[span])),
                mean_p_full=float(np.mean(self.full[span])),
                local_floor_m=local_floor,
                local_ceil_m=local_ceil,
                pre_recovery_sill_m=pre_recovery_sill,
                base_face_frac=base_face_frac,
                inward_support_m=inward_support_m,
                door_recovery_blockers=recovery_blockers,
                max_p_door=float(np.max(self.door[span])),
                max_p_window=float(np.max(self.window[span])),
                max_p_full=float(np.max(self.full[span])),
                void_h_m=float(np.median(self.void_height[span])),
                recess_h_m=float(np.median(self.recess_height[span])),
                solid_med=self.solid_med,
                solid_wall_col_frac=self.solid_fraction,
                fg_occ_col_frac=float(np.mean(self.foreground[span])),
                outcome="ACCEPTED" if opening else "REJECTED",
                rejection_code=rejection,
                opening_id=opening.opening_id if opening else None,
                kind=opening.kind if opening else None,
                source=opening.source if opening else None,
                z_sill_m=opening.z_sill_m if opening else None,
                z_head_m=opening.z_head_m if opening else None,
                confidence=opening.confidence if opening else None,
                needs_review=opening.needs_review
                if opening
                else (
                    True
                    if rejection == "REJECT_FG_OCCLUDED"
                    and not self.host.wall.is_external
                    and float(np.max(self.door[span])) >= 0.90
                    else None
                ),
            )
        )


def extract_wall_openings(
    profiler: StreamingOpeningProfiler,
    semantic_bev: SemanticBEVBundle,
    panorama_priors: Sequence[PanoramaOpeningPrior] = (),
    *,
    config: OpeningConfig | None = None,
    candidate_log: list[OpeningCandidateLog] | None = None,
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
            prior_span = _project_prior_to_wall(prior, cw)
            if prior_span is not None:
                wall_priors.append((prior_span[0], prior_span[1], prior))
                c_lo = max(0, int(math.floor(prior_span[0] / px)))
                c_hi = min(n_u, int(math.ceil(prior_span[1] / px)))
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
        # Without reference returns, log semantic/prior intervals but never invent depth.
        solid_med = float(np.median(c_6cm[solid_cells])) if solid_cells.any() else 0.0
        d_face = float(np.median(d_mean_6cm[solid_cells])) if solid_med else 0.0

        # Foreground occlusion guard (4 cm dilated radiator/cabinet mask).
        fg_dilated = (
            ndimage.binary_dilation(fg_occ, iterations=cfg.fg_dilate_px)
            if cfg.fg_dilate_px > 0 and np.any(fg_occ)
            else fg_occ
        )
        raw_void = story_valid & (c_6cm < cfg.void_rel_thresh * solid_med) & (~fg_dilated)
        # 1-iteration closing then opening bridges thin venetian-blind slats / mullions.
        clean_void = ndimage.binary_closing(raw_void, iterations=1)
        clean_void = ndimage.binary_opening(clean_void, iterations=1)

        # A lintel alone is not a solid column. Require returns along the wall face.
        dense = story_valid & (c_6cm > 0.5) & (c_6cm >= cfg.void_rel_thresh * solid_med)
        face = dense & (~fg_dilated) & (np.abs(d_mean_6cm - d_face) < cfg.jamb_recess_min_m)
        valid_rows = np.maximum(story_valid.sum(axis=1), 1)
        face_fraction = face.sum(axis=1) / valid_rows
        solid_support = solid_cols & (face_fraction >= 0.50)
        solid_fraction = float(np.mean(solid_support))
        # Ignore isolated clutter pixels. Count columns occluded over at least 25% of the story.
        foreground = (fg_dilated & story_valid).sum(axis=1) / valid_rows >= 0.25
        raw_physical = np.zeros(n_u, dtype=bool)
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
            raw_physical = phys_raw
            for run in _runs(phys_raw):
                if (run.stop - run.start) * px >= cfg.ext_window_min_width_m:
                    phys_win_cols[run] = True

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
            # Floor-level void or weak door signal corroborated by a recess.
            door_col_raw = (void_h >= cfg.phys_door_min_height_m) | (
                (p_door >= cfg.phys_door_recess_sem_min) & (recess_h >= cfg.phys_door_min_height_m)
            )
            raw_physical = door_col_raw
            for run in _runs(door_col_raw):
                if (run.stop - run.start) * px >= cfg.phys_door_min_width_m:
                    phys_door_cols[run] = True

        # Candidate opening u-intervals gated by semantic p_open, prior, or physical void/recess.
        cand_cols = (p_open >= cfg.sem_open_min) | prior_col_mask | phys_win_cols | phys_door_cols
        cand_cols = ndimage.binary_closing(cand_cols, iterations=3)
        if cw.wall.is_external and np.any(phys_win_cols):
            pier = (face_fraction >= 0.85) & ~prior_col_mask
            _split_window_piers(
                cand_cols, phys_win_cols, pier, max(1, math.ceil(cfg.window_pier_min_width_m / px))
            )

        trace = _CandidateTrace(
            candidate_log,
            semantic_bev.level_id,
            cw,
            px,
            {
                "semantic": p_open >= cfg.sem_open_min,
                "panorama": prior_col_mask,
                "physical_window": raw_physical if cw.wall.is_external else phys_win_cols,
                "physical_door": raw_physical if not cw.wall.is_external else phys_door_cols,
                "foreground": foreground,
            },
            p_door,
            p_win,
            p_full,
            clean_void.sum(axis=1) * px if candidate_log is not None else np.empty(0),
            (dense & ~fg_dilated & (np.abs(d_mean_6cm - d_face) >= cfg.jamb_recess_min_m)).sum(
                axis=1
            )
            * px
            if candidate_log is not None
            else np.empty(0),
            solid_med,
            solid_fraction,
            foreground,
        )
        if candidate_log is not None:
            for narrow in _runs(raw_physical):
                if not cand_cols[narrow].any():
                    trace.record(narrow, "REJECT_MIN_WIDTH")
        if candidate_log is not None and not cw.wall.is_external:
            # Occlusion can erase a door-sized shadow before candidate generation.
            shadow = (story_valid & (c_6cm < cfg.void_rel_thresh * solid_med)).sum(
                axis=1
            ) * px >= cfg.phys_door_min_height_m
            for blocked in _runs(shadow & foreground & ~cand_cols):
                if (blocked.stop - blocked.start) * px >= cfg.phys_door_min_width_m:
                    trace.record(blocked, "REJECT_FG_OCCLUDED")

        wall_emitted: list[OpeningElement] = []
        for span in _runs(cand_cols):
            u_c_lo = max(0, span.start - 2)
            u_c_hi = min(n_u, span.stop + 2)
            if not solid_med:
                trace.record(span, "REJECT_LOW_SOLID_REF")
                continue
            if (u_c_hi - u_c_lo) * px < cfg.min_open_width_m:
                trace.record(span, "REJECT_MIN_WIDTH")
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

            source: OpeningSource
            if use_ext_box and ext_box is not None:
                u0_i, u1_i, z0_i, z1_i = ext_box
                u_start = u0_i * px
                u_end = u1_i * px
                z_sill = cw.z_origin_m + z0_i * px
                z_head = cw.z_origin_m + z1_i * px
                if ext_void_frac >= 0.40:
                    source = "density_drop"
                else:
                    source = "jamb_recess+pano" if matching_priors else "jamb_recess"
            elif best_box is not None and best_area >= cfg.min_void_area_m2:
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
                recess_mask = (
                    sub_dense
                    & ~fg_dilated[u_c_lo:u_c_hi, :]
                    & (np.abs(d_mean_6cm[u_c_lo:u_c_hi, :] - d_face) >= cfg.jamb_recess_min_m)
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
                        trace.record(span, "REJECT_PRIOR_PROJECTION")
                        continue
                    u_start, u_end = span_pr
                    z_sill, z_head = best_pr.z_sill_m, best_pr.z_head_m
                    source = "pano_prior_only"
                else:
                    trace.record(
                        span,
                        "REJECT_FG_OCCLUDED"
                        if np.mean(foreground[span]) >= cfg.phys_door_max_fg_occ_frac
                        else "REJECT_NO_VOID_OR_RECESS",
                    )
                    continue

            # Clamp u to [end_margin_m, length_m - end_margin_m].
            u_start = max(cfg.end_margin_m, float(u_start))
            u_end = min(cw.length_m - cfg.end_margin_m, float(u_end))
            if u_end - u_start < cfg.min_open_width_m:
                trace.record(span, "REJECT_MIN_WIDTH")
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
                trace.record(c_slice, "REJECT_MIN_HEIGHT")
                continue

            # Classify opening archetype from geometry + semantic probabilities.
            touches_floor = (z_sill - local_floor) <= cfg.floor_snap_tol_m
            touches_ceil = (local_ceil - z_head) <= cfg.ceil_snap_tol_m
            has_sem_or_prior = bool(float(np.max(p_open[c_slice])) >= cfg.sem_open_min) or bool(
                matching_priors
            )
            if not has_sem_or_prior:
                if touches_floor:
                    # Missing wall ends and full-height scan gaps are not door evidence.
                    if (
                        cw.wall.is_external
                        or touches_ceil
                        or z_head - z_sill < cfg.phys_door_min_height_m
                        or np.mean(phys_door_cols[c_slice]) < 0.70
                    ):
                        trace.record(c_slice, "REJECT_FLOOR_GUARD")
                        continue
                    if np.mean(foreground[c_slice]) >= cfg.phys_door_max_fg_occ_frac:
                        trace.record(c_slice, "REJECT_FG_OCCLUDED")
                        continue
                    if source == "jamb_recess":
                        # A shallow protrusion also passes the absolute depth-difference test.
                        # A recessed panel must sit closer to the axis from either wall face.
                        heights = (z_centers >= z_sill) & (z_centers <= z_head)
                        panel = dense[c_slice] & ~fg_dilated[c_slice] & heights
                        depths = np.abs(d_mean_6cm[c_slice][panel])
                        if (
                            not depths.size
                            or abs(d_face) - float(np.median(depths)) + 1e-6 < cfg.jamb_recess_min_m
                        ):
                            trace.record(c_slice, "REJECT_NOT_RECESSED")
                            continue
                    shoulder = max(1, math.ceil(0.20 / px))
                    left = solid_support[max(0, c_slice.start - shoulder) : c_slice.start]
                    right = solid_support[c_slice.stop : c_slice.stop + shoulder]
                    if (
                        solid_med < cfg.phys_door_min_solid_pts_6cm
                        or solid_fraction < cfg.phys_door_min_solid_wall_frac
                        or not left.any()
                        or not right.any()
                    ):
                        trace.record(c_slice, "REJECT_LOW_SOLID_REF")
                        continue
                elif not np.any(phys_win_cols[c_slice]):
                    # A clipped interior door shadow must not turn into a window.
                    trace.record(c_slice, "REJECT_FLOOR_GUARD")
                    continue

            mean_pd = float(np.mean(p_door[c_slice]))
            mean_pw = float(np.mean(p_win[c_slice]))
            mean_pf = float(np.mean(p_full[c_slice]))

            # A low occlusion can truncate the bottom of an otherwise door-sized panel.
            # Require sustained door evidence and reject a solid sill below the panel.
            recovered = False
            pre_recovery_sill = z_sill
            base_face_frac: float | None = None
            inward_support_m: float | None = None
            recovery_blockers: tuple[str, ...] = ()
            if not touches_floor and not cw.wall.is_external:
                base = (z_centers >= local_floor + 0.04) & (z_centers < z_sill - px)
                panel = (z_centers >= z_sill) & (z_centers < z_head)
                inward = abs(d_face) - np.abs(d_mean_6cm[c_slice]) >= cfg.jamb_recess_min_m
                support = (inward & dense[c_slice] & ~fg_dilated[c_slice] & panel).sum(axis=1) * px
                base_face_frac = float(np.mean(face[c_slice][:, base])) if base.any() else None
                inward_support_m = float(np.median(support))
                # Record individual failures, rather than guessing from a semantic peak.
                checks = {
                    "TOUCHES_CEILING": not touches_ceil,
                    "NOT_RECESS": source == "jamb_recess",
                    "SILL_TOO_HIGH": z_sill - local_floor <= cfg.recessed_door_max_sill_m,
                    "HOST_ABOVE_FLOOR": cw.wall.z_bottom_m <= local_floor + cfg.floor_snap_tol_m,
                    "PANEL_TOO_SHORT": z_head - z_sill >= cfg.phys_door_min_height_m,
                    "HEAD_TOO_LOW": z_head - local_floor >= 1.90,
                    "PANEL_TOO_NARROW": u_end - u_start >= cfg.phys_door_min_width_m,
                    "LOW_DOOR_MEAN": mean_pd >= cfg.recessed_door_min_mean_prob,
                    "COMPETING_SEMANTICS": max(mean_pw, mean_pf) < cfg.sem_solid_max,
                    "FOREGROUND_OCCLUSION": (
                        np.mean(foreground[c_slice]) < cfg.phys_door_max_fg_occ_frac
                    ),
                    "LOW_REFERENCE_DENSITY": solid_med >= cfg.phys_door_min_solid_pts_6cm,
                    "NO_BASE_COLUMNS": base_face_frac is not None,
                    "SOLID_SILL": base_face_frac is not None and base_face_frac < 0.25,
                    "INSUFFICIENT_INWARD_SUPPORT": (
                        inward_support_m >= 0.80 * cfg.phys_door_min_height_m
                    ),
                }
                recovery_blockers = tuple(name for name, passed in checks.items() if not passed)
                if not recovery_blockers:
                    z_sill = max(cw.wall.z_bottom_m, local_floor)
                    touches_floor = True
                    recovered = True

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
            if not has_sem_or_prior:
                sem_conf = max(
                    sem_conf, cfg.phys_door_conf if touches_floor else cfg.ext_window_phys_conf
                )

            # Enforce non-overlapping openings on the same host wall.
            if any(
                min(u_end, prev.u_end_m) - max(u_start, prev.u_start_m) > 0.0
                for prev in wall_emitted
            ):
                trace.record(c_slice, "REJECT_OVERLAP_DEDUP")
                continue

            pane = None
            if kind == "window" and cw.wall.wall_id in profiler._pane_grids:
                pane = _pane_plane(
                    profiler._pane_grids[cw.wall.wall_id],
                    5 * px,
                    u_start,
                    u_end,
                    z_sill - cw.z_origin_m,
                    z_head - cw.z_origin_m,
                )
                if pane is not None:
                    pane += cw.wall.body_offset_m
            elem = OpeningElement(
                pane_offset_m=pane,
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
                needs_review=recovered
                or (
                    kind == "window"
                    and not cw.wall.is_external
                    and mean_pd >= cfg.sem_open_min
                    and mean_pd > max(mean_pw, mean_pf)
                )
                or not has_sem_or_prior
                or source in ("pano_prior_only", "semantic_heights_fallback"),
            )
            trace.record(
                c_slice,
                opening=elem,
                local_floor=local_floor,
                local_ceil=local_ceil,
                pre_recovery_sill=pre_recovery_sill,
                base_face_frac=base_face_frac,
                inward_support_m=inward_support_m,
                recovery_blockers=recovery_blockers,
            )
            wall_emitted.append(elem)

        passage = profiler._passage.get(cw.wall.wall_id)
        if passage is not None and not wall_emitted:
            for start, end in _clear_spans(passage):
                if end - start + 1e-8 < cfg.min_open_width_m:
                    continue
                op = OpeningElement(
                    len(openings) + len(wall_emitted),
                    cw.wall.wall_id,
                    "full_opening",
                    start,
                    end,
                    cw.wall.z_bottom_m,
                    cw.wall.z_top_m,
                    0.5,
                    "floor_continuity",
                    (),
                    needs_review=True,
                )
                span = slice(int(start / px), int(math.ceil(end / px)))
                trace.record(span, opening=op)
                wall_emitted.append(op)
        openings.extend(wall_emitted)

    return tuple(openings)


def _pane_plane(
    grid: tuple[np.ndarray, np.ndarray], step: float, u0: float, u1: float, z0: float, z1: float
) -> float | None:
    """Robust plane proxy from the central glazing area, excluding jambs and sill."""
    sums, counts = grid
    u, z = [(np.arange(n) + 0.5) * step for n in counts.shape]
    patch = np.ix_((u > u0 + step) & (u < u1 - step), (z > z0 + step) & (z < z1 - step))
    count = counts[patch]
    valid = count >= 2
    if valid.sum() < max(12, 0.30 * valid.size):
        return None
    depths = sums[patch][valid] / count[valid]
    # Choose the densest band before taking the median. A partial sill
    # or foreground object biases the median of all occupied patches.
    ordered = np.sort(depths)
    ends = np.searchsorted(ordered, ordered + 0.09, side="right")
    first = int(np.argmax(ends - np.arange(len(ordered))))
    good = (depths >= ordered[first]) & (depths <= ordered[first] + 0.09)
    valid[valid] = good
    if good.mean() < 0.65 or min(valid.any(axis=0).mean(), valid.any(axis=1).mean()) < 0.6:
        return None
    return float(np.median(depths[good]))


def reconcile_facade_windows(graph: WallTopologyGraph) -> WallTopologyGraph:
    """Keep reference axes fixed. Only enlarge provisional hosts with repeated evidence."""
    faces = {f.face_id: f for f in graph.face_candidates}
    walls = []
    notes = list(graph.warnings)
    for wall in graph.walls:
        if not wall.is_external or wall.arc_radius_m is not None:
            walls.append(wall)
            continue
        group = [faces[k] for k in wall.source_face_ids if k in faces]
        # A weak same-facing pair can be glass and trim. Avoid applying this
        # rule to interior partitions where normal direction is ambiguous.
        weak = wall.thickness_source == "twin_face_measured" and any(
            a.paired_face_id == b.face_id
            and np.dot(a.normal_xy, b.normal_xy) > 0.98
            and min(a.tile_support_frac, b.tile_support_frac) < 0.5
            for a in group
            for b in group
            if a != b
        )
        if weak:
            wall = replace(wall, thickness_source="prior_default", fit_rmse_m=None)
            notes.append(f"Wall {wall.wall_id}: weak same-facing exterior pair")
        offsets = [
            o.pane_offset_m - wall.body_offset_m
            for o in graph.openings
            if o.host_wall_id == wall.wall_id and o.pane_offset_m is not None
        ]
        if wall.thickness_source == "prior_default" and len(offsets) >= 2 and group:
            # Determine the room side from observed face normals, independently
            # of the window estimates. Never grow into the room.
            delta = np.subtract(wall.p2_xy, wall.p1_xy)
            normal = np.array([-delta[1], delta[0]]) / max(np.linalg.norm(delta), 1e-9)
            votes = [float(normal @ f.normal_xy) for f in group if f.tile_support_frac >= 0.3]
            if votes and min(votes) * max(votes) > 0 and min(map(abs, votes)) > 0.95:
                outward = -math.copysign(1.0, votes[0])
                depths = np.asarray(offsets) * outward
                extent = float(depths.max()) + 0.05
                extra = extent - wall.thickness_m / 2
                if (
                    depths.min() > 0.05
                    and np.ptp(depths) <= 0.16
                    and extra > 0
                    and wall.thickness_m + extra <= 0.60
                ):
                    center = wall.body_offset_m + outward * extra / 2
                    width = wall.thickness_m + extra
                    wall = replace(
                        wall,
                        thickness_m=width,
                        left_face_offset_m=center + width / 2,
                        right_face_offset_m=center - width / 2,
                        fit_rmse_m=None,
                    )
                    notes.append(
                        f"Wall {wall.wall_id}: provisional exterior depth from window returns"
                    )
        walls.append(wall)
    hosts = {w.wall_id: w for w in walls}
    openings = []
    for op in graph.openings:
        host = hosts[op.host_wall_id]
        if (
            op.pane_offset_m is not None
            and abs(op.pane_offset_m - host.body_offset_m) + 0.04 > host.thickness_m / 2 + 1e-7
        ):
            op = replace(op, needs_review=True)
            notes.append(f"Window {op.opening_id}: plane outside host. Retained centered placement")
        openings.append(op)
    return replace(graph, walls=tuple(walls), openings=tuple(openings), warnings=tuple(notes))


def _accumulate_passage(
    grid: np.ndarray, wall: WallSegment, u: np.ndarray, d: np.ndarray, z: np.ndarray
) -> None:
    """Require floor returns across and beyond both wall faces in each 10 cm strip."""
    half = wall.thickness_m / 2
    col = np.floor(u / 0.1).astype(int)
    nearby = (col >= 0) & (col < len(grid)) & (np.abs(d) < half + 0.10)
    depth = np.searchsorted([-half, -half / 2, 0, half / 2, half], d)
    floor = nearby & (np.abs(z - wall.z_bottom_m) < 0.035)
    np.add.at(grid, (col[floor], depth[floor]), 1)
    ceiling = nearby & (np.abs(d) < half) & (np.abs(z - wall.z_top_m) < 0.05)
    blocked = nearby & (z > wall.z_bottom_m + 0.05) & (z < wall.z_top_m - 0.06)
    np.add.at(grid[:, 6], col[ceiling], 1)
    np.add.at(grid[:, 7], col[blocked], 1)


def _clear_spans(grid: np.ndarray) -> list[tuple[float, float]]:
    # Missing data never counts as clearance. Keep the host ends and require
    # a continuous floor, an observed ceiling and no body-height returns.
    clear = (grid[:, :6] >= 2).all(axis=1) & (grid[:, 6] >= 3) & (grid[:, 7] == 0)
    clear[:1] = False
    clear[-1:] = False
    return [(r.start * 0.1, r.stop * 0.1) for r in _runs(clear) if r.stop - r.start >= 5]
