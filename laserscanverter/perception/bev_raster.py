from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np

from laserscanverter.contracts import (
    BEV_CHANNELS_8,
    BEV_CHANNELS_14,
    BEVRasterBundle,
    LevelEnvelope,
    PointChunk,
    VoxelField,
)
from laserscanverter.ingest.stream import E57Stream
from laserscanverter.preprocess.reflect_filter import StreamingReflectionFilter

PIXEL_M = 0.02
Z_BIN_M = 0.05
BAND_MARGIN_M = 0.10
LOW_TOP_M = 0.90
MID_TOP_M = 2.00
FLOOR_TOL_M = 0.03
DENSITY_REF = 4000.0
BELOW_DEPTH_M = 3.00
DEEP_BELOW_M = 0.35
SLOPED_NZ_MIN = 0.30
SLOPED_NZ_MAX = 0.85
MAX_STORY_HEIGHT_M = 8.0


def _resample_mask_nearest(
    src_mask: np.ndarray,
    src_origin: tuple[float, float],
    src_cell_m: float,
    dst_origin: tuple[float, float],
    dst_pixel_m: float,
    dst_hw: tuple[int, int],
) -> np.ndarray:
    height, width = dst_hw
    xs = dst_origin[0] + (np.arange(width, dtype=np.float64) + 0.5) * dst_pixel_m
    ys = dst_origin[1] + (height - 1 - np.arange(height, dtype=np.float64) + 0.5) * dst_pixel_m
    src_c = np.floor((xs - src_origin[0]) / src_cell_m).astype(np.int32)
    src_r = np.floor((ys - src_origin[1]) / src_cell_m).astype(np.int32)
    c_ok = (src_c >= 0) & (src_c < src_mask.shape[1])
    r_ok = (src_r >= 0) & (src_r < src_mask.shape[0])
    out = np.zeros((height, width), dtype=bool)
    if np.any(r_ok) and np.any(c_ok):
        r_idx = np.flatnonzero(r_ok)
        c_idx = np.flatnonzero(c_ok)
        out[np.ix_(r_idx, c_idx)] = src_mask[np.ix_(src_r[r_ok], src_c[c_ok])]
    return out


def _resample_height_grid_nearest(
    src_grid: np.ndarray,
    src_origin: tuple[float, float],
    src_cell_m: float,
    dst_origin: tuple[float, float],
    dst_pixel_m: float,
    dst_hw: tuple[int, int],
    fallback_m: float,
) -> np.ndarray:
    height, width = dst_hw
    xs = dst_origin[0] + (np.arange(width, dtype=np.float64) + 0.5) * dst_pixel_m
    ys = dst_origin[1] + (height - 1 - np.arange(height, dtype=np.float64) + 0.5) * dst_pixel_m
    src_c = np.floor((xs - src_origin[0]) / src_cell_m).astype(np.int32)
    src_r = np.floor((ys - src_origin[1]) / src_cell_m).astype(np.int32)
    c_ok = (src_c >= 0) & (src_c < src_grid.shape[1])
    r_ok = (src_r >= 0) & (src_r < src_grid.shape[0])
    out = np.full((height, width), fallback_m, dtype=np.float32)
    if np.any(r_ok) and np.any(c_ok):
        r_idx = np.flatnonzero(r_ok)
        c_idx = np.flatnonzero(c_ok)
        sampled = src_grid[np.ix_(src_r[r_ok], src_c[c_ok])]
        valid = np.isfinite(sampled)
        block = np.where(valid, sampled, fallback_m).astype(np.float32)
        out[np.ix_(r_idx, c_idx)] = block
    return out


def _project_voxel_channels_14(
    voxel_field: VoxelField,
    origin_xy: tuple[float, float],
    pixel_m: float,
    shape_hw: tuple[int, int],
    bev_context_mask: np.ndarray,
    z_floor_2cm: np.ndarray,
    z_ceil_2cm: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Project channels 8..13 and sloped_stair_mask directly from Tier 2 VoxelField."""
    height, width = shape_hw
    n_pix = height * width
    extra = np.zeros((6, height, width), dtype=np.float32)
    sloped_mask = np.zeros((height, width), dtype=bool)
    if len(voxel_field.xyz) == 0:
        return extra, sloped_mask

    xyz = voxel_field.xyz.astype(np.float64)
    j = np.floor((xyz[:, 0] - origin_xy[0]) / pixel_m).astype(np.int64)
    i = height - 1 - np.floor((xyz[:, 1] - origin_xy[1]) / pixel_m).astype(np.int64)
    ok = (i >= 0) & (i < height) & (j >= 0) & (j < width)
    if not np.any(ok):
        return extra, sloped_mask

    idx_ok = np.flatnonzero(ok)
    i_ok = i[idx_ok]
    j_ok = j[idx_ok]
    in_ctx = bev_context_mask[i_ok, j_ok]
    if not np.any(in_ctx):
        return extra, sloped_mask

    idx_ok = idx_ok[in_ctx]
    i_ok = i_ok[in_ctx]
    j_ok = j_ok[in_ctx]
    flat = i_ok * width + j_ok

    z_fl = z_floor_2cm.ravel()[flat]
    z_cl = z_ceil_2cm.ravel()[flat]
    h_loc = np.maximum(z_cl - z_fl, 0.5)
    z_v = xyz[idx_ok, 2]
    dz_f = z_v - z_fl
    dz_c = z_cl - z_v
    normals = voxel_field.normals[idx_ok]
    abs_nz = np.abs(normals[:, 2])

    # Sloped stair mask: non-slab voxels with 0.30 <= |n_z| <= 0.85 near story band.
    sloped_v = (
        (dz_f >= -0.50) & (dz_c >= 0.10) & (abs_nz >= SLOPED_NZ_MIN) & (abs_nz <= SLOPED_NZ_MAX)
    )
    if np.any(sloped_v):
        sloped_mask[i_ok[sloped_v], j_ok[sloped_v]] = True

    # Non-slab voxels for channels 8..13.
    non_slab = (dz_f >= 0.15) & (dz_c >= 0.15)
    if not np.any(non_slab):
        return extra, sloped_mask

    ns_flat = flat[non_slab]
    ns_z = z_v[non_slab]
    ns_dz_f = dz_f[non_slab]
    ns_dz_c = dz_c[non_slab]
    ns_h_loc = h_loc[non_slab]
    ns_rel = ns_dz_f / ns_h_loc
    ns_planarity = voxel_field.planarity[idx_ok[non_slab]]
    ns_normals = normals[non_slab]
    ns_abs_nz = abs_nz[non_slab]

    # Ch 8: lintel_occ in 0.74 <= (z - z_floor)/H_loc <= 0.94.
    lintel_hit = (ns_rel >= 0.74) & (ns_rel <= 0.94)
    if np.any(lintel_hit):
        extra[0].ravel()[ns_flat[lintel_hit]] = 1.0

    # Ch 9: max planarity over non-slab voxels.
    plan_flat = extra[1].ravel()
    np.maximum.at(plan_flat, ns_flat, ns_planarity)

    # Ch 10: vert_normal_frac (|n_z| <= 0.25).
    tot_ns = np.bincount(ns_flat, minlength=n_pix).astype(np.float32)
    is_vert = ns_abs_nz <= 0.25
    vert_cnt = np.bincount(ns_flat[is_vert], minlength=n_pix).astype(np.float32)
    extra[2] = np.where(tot_ns > 0, vert_cnt / np.maximum(tot_ns, 1.0), 0.0).reshape(height, width)

    # Ch 11 & 12: mean cos(2*theta) and sin(2*theta) of vertical normals.
    if np.any(is_vert):
        v_flat = ns_flat[is_vert]
        nx = ns_normals[is_vert, 0].astype(np.float64)
        ny = ns_normals[is_vert, 1].astype(np.float64)
        n_xy = np.hypot(nx, ny)
        good_xy = n_xy > 1e-5
        if np.any(good_xy):
            ux = nx[good_xy] / n_xy[good_xy]
            uy = ny[good_xy] / n_xy[good_xy]
            c2 = (ux * ux - uy * uy).astype(np.float64)
            s2 = (2.0 * ux * uy).astype(np.float64)
            g_flat = v_flat[good_xy]
            g_cnt = np.bincount(g_flat, minlength=n_pix).astype(np.float64)
            c2_sum = np.bincount(g_flat, weights=c2, minlength=n_pix)
            s2_sum = np.bincount(g_flat, weights=s2, minlength=n_pix)
            denom = np.maximum(g_cnt, 1.0)
            extra[3] = (
                np.where(g_cnt > 0, c2_sum / denom, 0.0).astype(np.float32).reshape(height, width)
            )
            extra[4] = (
                np.where(g_cnt > 0, s2_sum / denom, 0.0).astype(np.float32).reshape(height, width)
            )

    # Ch 13: ceil_contact — vertical span ratio gated on reaching within 0.25 m of z_ceil.
    z_min_col = np.full(n_pix, np.inf, dtype=np.float32)
    z_max_col = np.full(n_pix, -np.inf, dtype=np.float32)
    min_dz_c = np.full(n_pix, np.inf, dtype=np.float32)
    np.minimum.at(z_min_col, ns_flat, ns_z.astype(np.float32))
    np.maximum.at(z_max_col, ns_flat, ns_z.astype(np.float32))
    np.minimum.at(min_dz_c, ns_flat, ns_dz_c.astype(np.float32))
    h_loc_flat = np.maximum(z_ceil_2cm.ravel() - z_floor_2cm.ravel(), 0.5)
    touches_ceil = (min_dz_c <= 0.25) & np.isfinite(z_min_col)
    span_ratio = np.where(
        touches_ceil,
        np.clip((z_max_col - z_min_col) / h_loc_flat, 0.0, 1.0),
        0.0,
    )
    extra[5] = span_ratio.astype(np.float32).reshape(height, width)

    return extra, sloped_mask


def _project_sloped_stair_mask(
    voxel_field: VoxelField | None,
    origin_xy: tuple[float, float],
    pixel_m: float,
    shape_hw: tuple[int, int],
    bev_context_mask: np.ndarray,
    z_floor_2cm: np.ndarray,
    z_ceil_2cm: np.ndarray,
) -> np.ndarray:
    height, width = shape_hw
    sloped_mask = np.zeros((height, width), dtype=bool)
    if voxel_field is None or len(voxel_field.xyz) == 0:
        return sloped_mask

    xyz = voxel_field.xyz.astype(np.float64)
    j = np.floor((xyz[:, 0] - origin_xy[0]) / pixel_m).astype(np.int64)
    i = height - 1 - np.floor((xyz[:, 1] - origin_xy[1]) / pixel_m).astype(np.int64)
    ok = (i >= 0) & (i < height) & (j >= 0) & (j < width)
    if not np.any(ok):
        return sloped_mask
    idx_ok = np.flatnonzero(ok)
    i_ok = i[idx_ok]
    j_ok = j[idx_ok]
    in_ctx = bev_context_mask[i_ok, j_ok]
    if not np.any(in_ctx):
        return sloped_mask
    idx_ok = idx_ok[in_ctx]
    i_ok = i_ok[in_ctx]
    j_ok = j_ok[in_ctx]
    flat = i_ok * width + j_ok

    dz_f = xyz[idx_ok, 2] - z_floor_2cm.ravel()[flat]
    dz_c = z_ceil_2cm.ravel()[flat] - xyz[idx_ok, 2]
    abs_nz = np.abs(voxel_field.normals[idx_ok, 2])
    sloped = (
        (dz_f >= -0.50) & (dz_c >= 0.10) & (abs_nz >= SLOPED_NZ_MIN) & (abs_nz <= SLOPED_NZ_MAX)
    )
    if np.any(sloped):
        sloped_mask[i_ok[sloped], j_ok[sloped]] = True
    return sloped_mask


class StreamingBEVRasterizer:
    """Streaming 2 cm BEV rasterizer using netinput.py 5 cm slices and local height fields."""

    def __init__(
        self,
        envelope: LevelEnvelope,
        *,
        channels: tuple[str, ...] = BEV_CHANNELS_8,
        pixel_m: float = PIXEL_M,
        local_origin_shift: tuple[float, float, float] = (0.0, 0.0, 0.0),
        pad_m: float = 0.50,
        frame_bounds_xy: tuple[float, float, float, float] | None = None,
    ) -> None:
        if pixel_m <= 0.0:
            raise ValueError(f"pixel_m must be positive, got {pixel_m}")
        if channels not in (BEV_CHANNELS_8, BEV_CHANNELS_14):
            raise ValueError(
                f"channels must be BEV_CHANNELS_8 or BEV_CHANNELS_14, got {channels!r}"
            )
        self.envelope = envelope
        self.channels = channels
        self.pixel_m = float(pixel_m)
        self.local_origin_shift = local_origin_shift

        if frame_bounds_xy is not None:
            x0, y0, x1, y1 = frame_bounds_xy
        else:
            ctx_rows, ctx_cols = np.nonzero(envelope.bev_context_mask)
            if len(ctx_rows) == 0:
                raise ValueError(f"LevelEnvelope {envelope.label} has an empty bev_context_mask")
            hc = envelope.hull_cell_m
            hx0, hy0 = envelope.hull_origin_xy
            x0 = hx0 + float(ctx_cols.min()) * hc - pad_m
            x1 = hx0 + float(ctx_cols.max() + 1) * hc + pad_m
            y0 = hy0 + float(ctx_rows.min()) * hc - pad_m
            y1 = hy0 + float(ctx_rows.max() + 1) * hc + pad_m

        self.origin_xy = (float(x0), float(y0))
        self.width = max(1, int(math.ceil((x1 - x0) / self.pixel_m)))
        self.height = max(1, int(math.ceil((y1 - y0) / self.pixel_m)))
        self.shape_hw = (self.height, self.width)

        self.bev_context_mask = _resample_mask_nearest(
            envelope.bev_context_mask,
            envelope.hull_origin_xy,
            envelope.hull_cell_m,
            self.origin_xy,
            self.pixel_m,
            self.shape_hw,
        )
        self.interior_hull_mask = _resample_mask_nearest(
            envelope.interior_hull_mask,
            envelope.hull_origin_xy,
            envelope.hull_cell_m,
            self.origin_xy,
            self.pixel_m,
            self.shape_hw,
        )
        self._z_floor_2cm = _resample_height_grid_nearest(
            envelope.z_floor_grid,
            envelope.hf_origin_xy,
            envelope.hf_cell_m,
            self.origin_xy,
            self.pixel_m,
            self.shape_hw,
            envelope.z_floor_median_m,
        )
        self._z_ceil_2cm = _resample_height_grid_nearest(
            envelope.z_ceil_grid,
            envelope.hf_origin_xy,
            envelope.hf_cell_m,
            self.origin_xy,
            self.pixel_m,
            self.shape_hw,
            envelope.z_ceil_median_m,
        )

        local_h = np.clip(self._z_ceil_2cm - self._z_floor_2cm, 0.30, MAX_STORY_HEIGHT_M)
        self._nz_loc = np.maximum(
            1, np.floor((local_h - 2.0 * BAND_MARGIN_M) / Z_BIN_M).astype(np.int32)
        )
        self._nz_max = int(self._nz_loc.max())
        self._z_floor_flat = self._z_floor_2cm.ravel()
        self._z_ceil_flat = self._z_ceil_2cm.ravel()
        self._nz_loc_flat = self._nz_loc.ravel()

        n_pix = self.height * self.width
        self._vox = np.zeros(n_pix * self._nz_max, dtype=np.uint16)
        self._floor_vis = np.zeros(n_pix, dtype=bool)
        self._ceil_vis = np.zeros(n_pix, dtype=bool)
        self._below_floor = np.zeros(n_pix, dtype=bool)
        self._deep_below = np.zeros(n_pix, dtype=bool)
        self._seen = np.zeros(n_pix, dtype=bool)
        self._count = np.zeros(n_pix, dtype=np.uint32)
        self._n_points_rasterized = 0
        self._z_clip_lo = float(envelope.z_bounds_m[0]) - BELOW_DEPTH_M - 0.10
        self._z_clip_hi = float(envelope.z_bounds_m[1]) + 0.35

    def accumulate_chunk(self, chunk: PointChunk, virtual_mask: np.ndarray | None = None) -> None:
        """Stream one non-virtual PointChunk into persistent 2 cm BEV accumulators."""
        pts = chunk.xyz
        if len(pts) == 0:
            return
        if virtual_mask is not None:
            if len(virtual_mask) != len(pts):
                raise ValueError(
                    f"virtual_mask length {len(virtual_mask)} != chunk length {len(pts)}"
                )
            keep = ~np.asarray(virtual_mask, dtype=bool)
            if not np.any(keep):
                return
            pts = pts[keep]

        # Coarse Z pre-clip before pixel indexing.
        z_ok = (pts[:, 2] >= self._z_clip_lo) & (pts[:, 2] <= self._z_clip_hi)
        if not np.any(z_ok):
            return
        pts = pts[z_ok]

        j = np.floor((pts[:, 0] - self.origin_xy[0]) / self.pixel_m).astype(np.int64)
        i = (
            self.height
            - 1
            - np.floor((pts[:, 1] - self.origin_xy[1]) / self.pixel_m).astype(np.int64)
        )
        ok = (i >= 0) & (i < self.height) & (j >= 0) & (j < self.width)
        if not np.any(ok):
            return

        i_ok = i[ok]
        j_ok = j[ok]
        in_ctx = self.bev_context_mask[i_ok, j_ok]
        if not np.any(in_ctx):
            return

        i_ok = i_ok[in_ctx]
        j_ok = j_ok[in_ctx]
        z_ok_pts = pts[ok, 2][in_ctx]
        flat = i_ok * self.width + j_ok
        self._n_points_rasterized += len(flat)

        z_fl = self._z_floor_flat[flat]
        z_cl = self._z_ceil_flat[flat]
        dz_f = z_ok_pts - z_fl
        dz_c = z_cl - z_ok_pts

        # Gate seen_mask to this story's band outside the hull so lower stories never leak into L2.
        in_level_seen = ((dz_f >= -DEEP_BELOW_M) & (dz_c >= -DEEP_BELOW_M)) | (
            self.interior_hull_mask[i_ok, j_ok] & (dz_f > -BELOW_DEPTH_M)
        )
        self._seen[flat[in_level_seen]] = True

        self._floor_vis[flat[np.abs(dz_f) < FLOOR_TOL_M]] = True
        self._ceil_vis[flat[np.abs(dz_c) < FLOOR_TOL_M]] = True
        self._below_floor[flat[(dz_f < -BAND_MARGIN_M) & (dz_f > -BELOW_DEPTH_M)]] = True
        self._deep_below[flat[(dz_f < -DEEP_BELOW_M) & (dz_f > -BELOW_DEPTH_M)]] = True

        inner = (dz_f > FLOOR_TOL_M) & (dz_c > FLOOR_TOL_M)
        if np.any(inner):
            n_pix = self.height * self.width
            self._count += np.bincount(flat[inner], minlength=n_pix).astype(np.uint32)

        k_bin = np.floor((dz_f - BAND_MARGIN_M) / Z_BIN_M).astype(np.int64)
        nz_local = self._nz_loc_flat[flat]
        in_band = (k_bin >= 0) & (k_bin < nz_local)
        if np.any(in_band):
            vox_idx = flat[in_band] * self._nz_max + k_bin[in_band]
            counts = np.bincount(vox_idx, minlength=len(self._vox))
            nz_hits = np.flatnonzero(counts)
            if nz_hits.size > 0:
                updated = self._vox[nz_hits].astype(np.uint32) + counts[nz_hits].astype(np.uint32)
                self._vox[nz_hits] = np.minimum(updated, 65535).astype(np.uint16)

    def finalize(self, voxel_field: VoxelField | None = None) -> BEVRasterBundle:
        """Finalize accumulated slices into an immutable float32 BEVRasterBundle."""
        if self.channels == BEV_CHANNELS_14 and voxel_field is None:
            raise ValueError("voxel_field is required when finalizing BEV_CHANNELS_14")

        height, width = self.shape_hw
        nz_max = self._nz_max
        vox = self._vox.reshape(height, width, nz_max)
        occ = vox > 0

        zc = BAND_MARGIN_M + (np.arange(nz_max, dtype=np.float32) + 0.5) * Z_BIN_M
        k_idx = np.arange(nz_max, dtype=np.int32)[None, None, :]
        valid_slice = k_idx < self._nz_loc[:, :, None]

        n_ch = len(self.channels)
        tensor = np.zeros((n_ch, height, width), dtype=np.float32)

        band_masks = (
            zc < LOW_TOP_M,
            (zc >= LOW_TOP_M) & (zc < MID_TOP_M),
            zc >= MID_TOP_M,
        )
        for ch_idx, b_mask in enumerate(band_masks):
            if not np.any(b_mask):
                continue
            valid_band = valid_slice[:, :, b_mask]
            denom = valid_band.sum(axis=-1, dtype=np.float32)
            occ_band = (occ[:, :, b_mask] & valid_band).sum(axis=-1, dtype=np.float32)
            tensor[ch_idx] = np.where(denom > 0.0, occ_band / np.maximum(denom, 1.0), 0.0)

        tensor[3] = self._floor_vis.reshape(height, width).astype(np.float32)
        tensor[4] = self._ceil_vis.reshape(height, width).astype(np.float32)
        tensor[5] = np.clip(
            np.log1p(self._count.reshape(height, width).astype(np.float32))
            / math.log1p(DENSITY_REF),
            0.0,
            1.0,
        )

        # vert_frac: point-weighted fraction in 5 cm slices whose upper and lower neighbors exist.
        occ_valid = occ & valid_slice
        up = np.zeros_like(occ_valid)
        dn = np.zeros_like(occ_valid)
        up[:, :, :-1] = occ_valid[:, :, 1:]
        dn[:, :, 1:] = occ_valid[:, :, :-1]
        vert = occ_valid & up & dn
        vox_valid = np.where(valid_slice, vox, 0)
        tot = vox_valid.sum(axis=-1, dtype=np.int64)
        vert_sum = np.where(vert, vox_valid, 0).sum(axis=-1, dtype=np.int64)
        tensor[6] = np.where(tot > 0, vert_sum / np.maximum(tot, 1), 0.0).astype(np.float32)
        tensor[7] = self._below_floor.reshape(height, width).astype(np.float32)

        if self.channels == BEV_CHANNELS_14 and voxel_field is not None:
            extra_6, sloped_stair_mask = _project_voxel_channels_14(
                voxel_field,
                self.origin_xy,
                self.pixel_m,
                self.shape_hw,
                self.bev_context_mask,
                self._z_floor_2cm,
                self._z_ceil_2cm,
            )
            tensor[8:14] = extra_6
        else:
            sloped_stair_mask = _project_sloped_stair_mask(
                voxel_field,
                self.origin_xy,
                self.pixel_m,
                self.shape_hw,
                self.bev_context_mask,
                self._z_floor_2cm,
                self._z_ceil_2cm,
            )

        return BEVRasterBundle(
            schema_version="1.0",
            level_id=self.envelope.level_id,
            label=self.envelope.label,
            origin_xy=self.origin_xy,
            local_origin_shift=self.local_origin_shift,
            pixel_m=self.pixel_m,
            shape_hw=self.shape_hw,
            channel_names=self.channels,
            tensor=tensor,
            seen_mask=self._seen.reshape(height, width).copy(),
            bev_context_mask=self.bev_context_mask.copy(),
            interior_hull_mask=self.interior_hull_mask.copy(),
            deep_below_mask=self._deep_below.reshape(height, width).copy(),
            sloped_stair_mask=sloped_stair_mask,
            z_floor_med_m=self.envelope.z_floor_median_m,
            z_ceil_med_m=self.envelope.z_ceil_median_m,
            n_points_rasterized=self._n_points_rasterized,
        )


def rasterize_level_bev(
    stream: E57Stream,
    envelope: LevelEnvelope,
    voxel_field: VoxelField | None = None,
    reflection_filters: Mapping[int, StreamingReflectionFilter] | None = None,
    *,
    channels: tuple[str, ...] = BEV_CHANNELS_8,
    pixel_m: float = PIXEL_M,
) -> BEVRasterBundle:
    """Stream non-virtual points from E57Stream into a story-normalized BEVRasterBundle."""
    rasterizer = StreamingBEVRasterizer(
        envelope,
        channels=channels,
        pixel_m=pixel_m,
        local_origin_shift=stream.manifest.coord_frame.local_origin_shift,
    )
    for chunk in stream.iter_all_chunks(need_normals=bool(reflection_filters), reuse_buffers=True):
        virtual_mask = None
        if reflection_filters is not None:
            stn_filter = reflection_filters.get(chunk.station_id)
            if stn_filter is not None:
                virtual_mask = stn_filter.filter_chunk(chunk)
        rasterizer.accumulate_chunk(chunk, virtual_mask=virtual_mask)
    return rasterizer.finalize(voxel_field=voxel_field)
