from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from laserscanverter.contracts import (
    LevelEnvelope,
    PointChunk,
    SemanticBEVBundle,
    StationRecord,
    VoxelField,
)
from laserscanverter.preprocess.level_isolation import query_level_heights

COS_GRAZING_CUTOFF = math.cos(math.radians(85.0))


@dataclass(frozen=True)
class WallPlaneSpec:
    """Lightweight wall-plane descriptor consumed by StreamingWallTileAccumulator."""

    wall_id: int
    p1_xy: tuple[float, float]
    p2_xy: tuple[float, float]
    normal_xy: tuple[float, float]
    band_half_m: float = 0.06

    def __post_init__(self) -> None:
        if self.band_half_m <= 0.0:
            raise ValueError(f"band_half_m must be positive, got {self.band_half_m}")
        norm = math.hypot(self.normal_xy[0], self.normal_xy[1])
        if not math.isfinite(norm) or abs(norm - 1.0) > 1e-2:
            raise ValueError(
                f"WallPlaneSpec {self.wall_id} normal_xy must be unit length, got norm={norm}"
            )


@dataclass(frozen=True)
class DensityGateConfig:
    """Parameters for dual-path 5x5 cm wall-tile density gating."""

    tile_size_m: float = 0.05
    lut_cell_m: float = 0.25
    slab_margin_m: float = 0.08
    local_slab_margin_m: float = 0.15
    opening_col_prob_min: float = 0.40
    opening_strip_half_m: float = 0.08
    r_min_m: float = 0.25
    tau_ratio: float = 0.25
    n_min: int = 3
    alpha_loc: float = 0.18
    alpha_cap: float = 0.30
    alpha_floor: float = 0.12
    smooth_sigma_tiles: float = 10.0
    min_col_occupied_tiles: int = 5


@dataclass
class _CompiledWall:
    spec: WallPlaneSpec
    p1: np.ndarray
    u_vec: np.ndarray
    n_vec: np.ndarray
    length_m: float
    x_min: float
    x_max: float
    y_min: float
    y_max: float
    n_u: int
    n_v: int


class StreamingWallTileAccumulator:
    """Constant-memory streaming 5x5 cm wall-tile counter using Z-prefilter, LUT, and X-sort."""

    def __init__(
        self,
        walls: Sequence[WallPlaneSpec],
        *,
        z_min_m: float,
        z_max_m: float,
        config: DensityGateConfig | None = None,
        structured_station_ids: Sequence[int] | None = None,
    ) -> None:
        cfg = config if config is not None else DensityGateConfig()
        if cfg.tile_size_m <= 0.0:
            raise ValueError(f"tile_size_m must be positive, got {cfg.tile_size_m}")
        if z_max_m <= z_min_m:
            raise ValueError(f"z_max_m={z_max_m} must exceed z_min_m={z_min_m}")

        self.config = cfg
        self.z_min_m = float(z_min_m)
        self.z_max_m = float(z_max_m)
        self.z_band_lo = self.z_min_m + cfg.slab_margin_m
        self.z_band_hi = self.z_max_m - cfg.slab_margin_m
        if self.z_band_hi <= self.z_band_lo:
            self.z_band_lo = self.z_min_m
            self.z_band_hi = self.z_max_m

        self.station_id_to_slot: dict[int, int] | None = None
        if structured_station_ids is not None:
            self.station_id_to_slot = {
                int(sid): idx for idx, sid in enumerate(structured_station_ids)
            }

        tile_m = cfg.tile_size_m
        self._n_v = max(1, int(math.ceil((self.z_band_hi - self.z_band_lo) / tile_m)))
        self._compiled: list[_CompiledWall] = []
        self._grids: list[np.ndarray] = []

        for spec in walls:
            p1 = np.array(spec.p1_xy, dtype=np.float64)
            p2 = np.array(spec.p2_xy, dtype=np.float64)
            delta = p2 - p1
            length_m = float(np.hypot(delta[0], delta[1]))
            if length_m < 1e-4:
                continue
            u_vec = delta / length_m
            n_vec = np.array(spec.normal_xy, dtype=np.float64)
            n_vec = n_vec / max(float(np.hypot(n_vec[0], n_vec[1])), 1e-12)
            pad = spec.band_half_m + 0.02
            n_u = max(1, int(math.ceil(length_m / tile_m)))
            self._compiled.append(
                _CompiledWall(
                    spec=spec,
                    p1=p1,
                    u_vec=u_vec,
                    n_vec=n_vec,
                    length_m=length_m,
                    x_min=min(spec.p1_xy[0], spec.p2_xy[0]) - pad,
                    x_max=max(spec.p1_xy[0], spec.p2_xy[0]) + pad,
                    y_min=min(spec.p1_xy[1], spec.p2_xy[1]) - pad,
                    y_max=max(spec.p1_xy[1], spec.p2_xy[1]) + pad,
                    n_u=n_u,
                    n_v=self._n_v,
                )
            )
            if self.station_id_to_slot is not None:
                grid = np.zeros((len(self.station_id_to_slot), n_u, self._n_v), dtype=np.uint32)
            else:
                grid = np.zeros((n_u, self._n_v), dtype=np.uint32)
            self._grids.append(grid)

        self._wall_index_by_id = {cw.spec.wall_id: idx for idx, cw in enumerate(self._compiled)}
        self._lut_origin_xy = (0.0, 0.0)
        self._lut_mask = np.zeros((1, 1), dtype=bool)
        if self._compiled:
            self._build_spatial_lut()

    def _build_spatial_lut(self) -> None:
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
            xs = cw.p1[0] + ts * cw.u_vec[0]
            ys = cw.p1[1] + ts * cw.u_vec[1]
            cx = np.clip(np.floor((xs - x0) / cell_m).astype(np.int32), 0, width - 1)
            cy = np.clip(np.floor((ys - y0) / cell_m).astype(np.int32), 0, height - 1)
            mask[cy, cx] = True

        self._lut_origin_xy = (x0, y0)
        self._lut_mask = ndimage.binary_dilation(mask, structure=np.ones((3, 3), dtype=bool))

    def persistent_bytes(self) -> int:
        """Return total persistent byte footprint of the 5x5 cm tile count grids."""
        return sum(int(grid.nbytes) for grid in self._grids)

    def wall_grid(self, wall_id: int) -> np.ndarray:
        """Return accumulated uint32 tile count grid for wall_id."""
        idx = self._wall_index_by_id.get(wall_id)
        if idx is None:
            raise KeyError(f"Unknown wall_id={wall_id} in StreamingWallTileAccumulator")
        return self._grids[idx]

    def _accumulate_arrays(
        self,
        xyz: np.ndarray,
        weights: np.ndarray | None,
        station_slot: int | None,
    ) -> None:
        if len(xyz) == 0 or not self._compiled:
            return

        z_ok = (xyz[:, 2] >= self.z_band_lo) & (xyz[:, 2] <= self.z_band_hi)
        if not np.any(z_ok):
            return
        pts = xyz[z_ok]
        w_pts = weights[z_ok] if weights is not None else None

        cell_m = self.config.lut_cell_m
        x0, y0 = self._lut_origin_xy
        lut_h, lut_w = self._lut_mask.shape
        cx = np.floor((pts[:, 0] - x0) / cell_m).astype(np.int32)
        cy = np.floor((pts[:, 1] - y0) / cell_m).astype(np.int32)
        in_lut_bounds = (cx >= 0) & (cx < lut_w) & (cy >= 0) & (cy < lut_h)
        if not np.any(in_lut_bounds):
            return
        lut_keep = np.zeros(len(pts), dtype=bool)
        lut_keep[in_lut_bounds] = self._lut_mask[cy[in_lut_bounds], cx[in_lut_bounds]]
        if not np.any(lut_keep):
            return

        pts = pts[lut_keep]
        if w_pts is not None:
            w_pts = w_pts[lut_keep]

        # Sort surviving wall-band points once along X for O(log N) per-wall slicing.
        x_order = np.argsort(pts[:, 0], kind="quicksort")
        xs_sorted = pts[x_order, 0]
        pts_sorted = pts[x_order]
        w_sorted = w_pts[x_order] if w_pts is not None else None
        tile_m = self.config.tile_size_m

        for wall_idx, cw in enumerate(self._compiled):
            lo = int(np.searchsorted(xs_sorted, cw.x_min, side="left"))
            hi = int(np.searchsorted(xs_sorted, cw.x_max, side="right"))
            if hi <= lo:
                continue
            cand = pts_sorted[lo:hi]
            y_ok = (cand[:, 1] >= cw.y_min) & (cand[:, 1] <= cw.y_max)
            if not np.any(y_ok):
                continue
            cand = cand[y_ok]
            dx = cand[:, 0] - cw.p1[0]
            dy = cand[:, 1] - cw.p1[1]
            d_perp = dx * cw.n_vec[0] + dy * cw.n_vec[1]
            in_band = np.abs(d_perp) <= cw.spec.band_half_m
            if not np.any(in_band):
                continue
            u_coord = dx[in_band] * cw.u_vec[0] + dy[in_band] * cw.u_vec[1]
            u_ok = (u_coord >= 0.0) & (u_coord < cw.length_m)
            if not np.any(u_ok):
                continue

            iu = np.clip(np.floor(u_coord[u_ok] / tile_m).astype(np.int32), 0, cw.n_u - 1)
            z_sel = cand[in_band, 2][u_ok]
            iv = np.clip(
                np.floor((z_sel - self.z_band_lo) / tile_m).astype(np.int32), 0, cw.n_v - 1
            )
            target = (
                self._grids[wall_idx][station_slot]
                if station_slot is not None
                else self._grids[wall_idx]
            )
            if w_sorted is not None:
                w_sel = w_sorted[lo:hi][y_ok][in_band][u_ok].astype(np.uint32)
                np.add.at(target, (iu, iv), w_sel)
            else:
                np.add.at(target, (iu, iv), 1)

    def accumulate_chunk(self, chunk: PointChunk, virtual_mask: np.ndarray | None = None) -> None:
        """Accumulate one streamed PointChunk into 5x5 cm wall-tile grids."""
        if len(chunk.xyz) == 0:
            return
        station_slot: int | None = None
        if self.station_id_to_slot is not None:
            station_slot = self.station_id_to_slot.get(chunk.station_id)
            if station_slot is None:
                return
        if virtual_mask is not None:
            if len(virtual_mask) != len(chunk.xyz):
                raise ValueError(
                    f"virtual_mask length {len(virtual_mask)} != chunk length {len(chunk.xyz)}"
                )
            pts = chunk.xyz[~np.asarray(virtual_mask, dtype=bool)]
        else:
            pts = chunk.xyz
        self._accumulate_arrays(pts, None, station_slot)

    def accumulate_voxel_field(self, voxel_field: VoxelField) -> None:
        """Accumulate VoxelField centroids weighted by raw voxel counts (zero extra E57 pass)."""
        if self.station_id_to_slot is not None:
            raise ValueError(
                "accumulate_voxel_field is for unified/hybrid clouds without per-station slots"
            )
        self._accumulate_arrays(voxel_field.xyz.astype(np.float64), voxel_field.counts, None)


def build_wall_valid_tile_mask(
    spec: WallPlaneSpec,
    z_band_lo_m: float,
    n_u: int,
    n_v: int,
    envelope: LevelEnvelope,
    semantic_bev: SemanticBEVBundle,
    *,
    config: DensityGateConfig | None = None,
) -> np.ndarray:
    """Build (n_u, n_v) bool mask over local [z_floor+margin, z_ceil-margin] outside openings."""
    cfg = config if config is not None else DensityGateConfig()
    if n_u <= 0 or n_v <= 0:
        return np.zeros((max(n_u, 0), max(n_v, 0)), dtype=bool)
    p1 = np.array(spec.p1_xy, dtype=np.float64)
    p2 = np.array(spec.p2_xy, dtype=np.float64)
    delta = p2 - p1
    length = float(np.hypot(delta[0], delta[1]))
    if length < 1e-4:
        return np.zeros((n_u, n_v), dtype=bool)

    u_vec = delta / length
    n_vec = np.array(spec.normal_xy, dtype=np.float64)
    n_norm = max(float(np.hypot(n_vec[0], n_vec[1])), 1e-12)
    n_vec = n_vec / n_norm

    u_centers = (np.arange(n_u, dtype=np.float64) + 0.5) * cfg.tile_size_m
    col_xy = p1[None, :] + u_centers[:, None] * u_vec[None, :]
    zf_u, zc_u, _ = query_level_heights(envelope, col_xy)
    zf_u = np.where(np.isfinite(zf_u), zf_u, envelope.z_floor_median_m)
    zc_u = np.where(np.isfinite(zc_u), zc_u, envelope.z_ceil_median_m)

    px_m = float(semantic_bev.pixel_m)
    height, width = semantic_bev.shape_hw
    ox, oy = semantic_bev.origin_xy
    n_half = max(1, int(math.ceil(cfg.opening_strip_half_m / px_m)))
    offsets = np.linspace(-cfg.opening_strip_half_m, cfg.opening_strip_half_m, 2 * n_half + 1)
    pts = col_xy[:, None, :] + offsets[None, :, None] * n_vec[None, None, :]
    jj = np.floor((pts[:, :, 0] - ox) / px_m).astype(np.int32)
    ii = height - 1 - np.floor((pts[:, :, 1] - oy) / px_m).astype(np.int32)
    ok = (ii >= 0) & (ii < height) & (jj >= 0) & (jj < width)
    p_open_grid = np.zeros((n_u, len(offsets)), dtype=np.float32)
    if np.any(ok):
        p_open_grid[ok] = (
            semantic_bev.prob[3, ii[ok], jj[ok]]
            + semantic_bev.prob[4, ii[ok], jj[ok]]
            + semantic_bev.prob[5, ii[ok], jj[ok]]
        )
    p_open_u = np.max(p_open_grid, axis=1)

    v_centers = z_band_lo_m + (np.arange(n_v, dtype=np.float64) + 0.5) * cfg.tile_size_m
    z_in = (v_centers[None, :] >= zf_u[:, None] + cfg.local_slab_margin_m) & (
        v_centers[None, :] <= zc_u[:, None] - cfg.local_slab_margin_m
    )
    col_solid = p_open_u < cfg.opening_col_prob_min
    return z_in & col_solid[:, None]


def evaluate_structured_wall_tiles(
    counts_by_station: np.ndarray,
    wall_p1: tuple[float, float],
    wall_p2: tuple[float, float],
    wall_normal: tuple[float, float],
    z_band_lo_m: float,
    stations: Sequence[StationRecord],
    *,
    config: DensityGateConfig | None = None,
    two_sided: bool = True,
    valid_tile_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """Evaluate per-station max-ratio physics gate on a structured multi-station wall grid."""
    cfg = config if config is not None else DensityGateConfig()
    if counts_by_station.ndim != 3:
        raise ValueError(
            f"counts_by_station must be 3D (S, n_u, n_v), got shape {counts_by_station.shape}"
        )
    n_s, n_u, n_v = counts_by_station.shape
    if n_s != len(stations):
        raise ValueError(
            f"counts_by_station has {n_s} stations but {len(stations)} StationRecords were given"
        )
    if valid_tile_mask is not None and valid_tile_mask.shape != (n_u, n_v):
        raise ValueError(f"valid_tile_mask shape {valid_tile_mask.shape} != {(n_u, n_v)}")
    if n_s == 0 or n_u == 0 or n_v == 0:
        return np.zeros((n_u, n_v), dtype=bool), 0.0
    n_norm = math.hypot(wall_normal[0], wall_normal[1])
    if not math.isfinite(n_norm) or abs(n_norm - 1.0) > 1e-2:
        raise ValueError(f"wall_normal must be unit length, got norm={n_norm}")

    p1 = np.array(wall_p1, dtype=np.float64)
    p2 = np.array(wall_p2, dtype=np.float64)
    delta = p2 - p1
    length = float(np.hypot(delta[0], delta[1]))
    if length < 1e-4:
        return np.zeros((n_u, n_v), dtype=bool), 0.0
    u_vec = delta / length
    n_vec3 = np.array([wall_normal[0] / n_norm, wall_normal[1] / n_norm, 0.0], dtype=np.float64)

    tile_m = cfg.tile_size_m
    u_centers = (np.arange(n_u, dtype=np.float64) + 0.5) * tile_m
    v_centers = z_band_lo_m + (np.arange(n_v, dtype=np.float64) + 0.5) * tile_m
    xy_u = p1[None, :] + u_centers[:, None] * u_vec[None, :]
    tile_x = np.broadcast_to(xy_u[:, 0:1], (n_u, n_v))
    tile_y = np.broadcast_to(xy_u[:, 1:2], (n_u, n_v))
    tile_z = np.broadcast_to(v_centers[None, :], (n_u, n_v))
    tile_area = tile_m * tile_m

    max_ratio = np.zeros((n_u, n_v), dtype=np.float64)
    max_obs = counts_by_station.max(axis=0)

    for s_idx, stn in enumerate(stations):
        if stn.optical_origin is None or stn.angular_step_rad is None:
            raise ValueError(
                f"Structured density gate requires optical_origin and angular_step_rad "
                f"for station {stn.station_id}"
            )
        d_az, d_el = stn.angular_step_rad
        if d_az <= 0.0 or d_el <= 0.0:
            raise ValueError(
                f"Station {stn.station_id} angular_step_rad must be positive, got {(d_az, d_el)}"
            )
        ox, oy, oz = (
            float(stn.optical_origin[0]),
            float(stn.optical_origin[1]),
            float(stn.optical_origin[2]),
        )
        rx = ox - tile_x
        ry = oy - tile_y
        rz = oz - tile_z
        dist = np.sqrt(rx * rx + ry * ry + rz * rz)
        r_safe = np.maximum(dist, cfg.r_min_m)
        dot_n = (rx * n_vec3[0] + ry * n_vec3[1]) / r_safe
        cos_theta = np.abs(dot_n) if two_sided else np.maximum(dot_n, 0.0)
        visible = cos_theta >= COS_GRAZING_CUTOFF
        n_exp = np.where(visible, (tile_area * cos_theta) / (r_safe * r_safe * d_az * d_el), 0.0)
        ratio = np.where(n_exp > 1e-6, counts_by_station[s_idx] / np.maximum(n_exp, 1e-6), 0.0)
        max_ratio = np.maximum(max_ratio, ratio)

    passed = (max_ratio >= cfg.tau_ratio) & (max_obs >= cfg.n_min)
    if valid_tile_mask is not None:
        passed &= valid_tile_mask
        support_frac = float(np.mean(passed[valid_tile_mask])) if np.any(valid_tile_mask) else 0.0
    else:
        support_frac = float(np.mean(passed)) if passed.size > 0 else 0.0
    return passed, support_frac


def evaluate_adaptive_wall_tiles(
    counts_2d: np.ndarray,
    global_wall_median: float,
    *,
    config: DensityGateConfig | None = None,
    valid_tile_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """Evaluate adaptive local-percentile relative-density gate for unified/hybrid clouds."""
    cfg = config if config is not None else DensityGateConfig()
    if counts_2d.ndim != 2:
        raise ValueError(f"counts_2d must be 2D (n_u, n_v), got shape {counts_2d.shape}")
    n_u, n_v = counts_2d.shape
    if n_u == 0 or n_v == 0:
        return np.zeros((n_u, n_v), dtype=bool), 0.0
    if valid_tile_mask is not None and valid_tile_mask.shape != (n_u, n_v):
        raise ValueError(f"valid_tile_mask shape {valid_tile_mask.shape} != {(n_u, n_v)}")

    counts_f = counts_2d.astype(np.float64, copy=False)
    occ = (
        (counts_f >= cfg.n_min) & valid_tile_mask
        if valid_tile_mask is not None
        else counts_f >= cfg.n_min
    )
    if not np.any(occ):
        return np.zeros((n_u, n_v), dtype=bool), 0.0

    m_wall = float(np.median(counts_f[occ]))
    m_global = max(float(global_wall_median), float(cfg.n_min))

    col_ref = np.full(n_u, m_wall, dtype=np.float64)
    for col_idx in range(n_u):
        col_occ = occ[col_idx]
        if int(col_occ.sum()) >= cfg.min_col_occupied_tiles:
            col_ref[col_idx] = float(np.percentile(counts_f[col_idx, col_occ], 60.0))

    ref_smooth = ndimage.gaussian_filter1d(col_ref, sigma=cfg.smooth_sigma_tiles, mode="nearest")
    floor_term = cfg.alpha_floor * min(m_wall, m_global)
    cap_term = cfg.alpha_cap * m_global
    col_thresh = np.maximum(
        float(cfg.n_min),
        np.maximum(np.minimum(cfg.alpha_loc * ref_smooth, cap_term), floor_term),
    )
    passed = counts_f >= col_thresh[:, None]
    if valid_tile_mask is not None:
        passed &= valid_tile_mask
        support_frac = float(np.mean(passed[valid_tile_mask])) if np.any(valid_tile_mask) else 0.0
    else:
        support_frac = float(np.mean(passed))
    return passed, support_frac
