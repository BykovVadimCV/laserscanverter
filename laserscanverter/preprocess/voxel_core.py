from __future__ import annotations

import tracemalloc
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from laserscanverter.contracts import (
    EmptyPointCloudError,
    IngestManifest,
    NormalSource,
    NormalVerificationReport,
    PointChunk,
    PreprocessWarning,
    ScanTopology,
    VoxelField,
    VoxelFlags,
)

OFFSET_21 = 1 << 20
MASK_21 = (1 << 21) - 1
VOID24_DTYPE = np.dtype((np.void, 24))


@dataclass(frozen=True)
class VoxelCoreConfig:
    """Configuration for streaming 3 cm voxel accumulation, bilateral PCA, and normal audit."""

    sub_batch_points: int = 500_000
    compact_threshold: int = 1_200_000
    max_voxels_at_3cm: int = 2_400_000
    adaptive_voxel_m: float = 0.04
    pca_batch_size: int = 50_000
    stage1_radius_m: float = 0.065
    stage1_k: int = 12
    stage1_k_min: int = 5
    stage2_radius_m: float = 0.12
    stage2_k: int = 24
    sigma_perp_m: float = 0.018
    normal_cos_gate: float = 0.85
    gap_min_m: float = 0.025
    gap_max_m: float = 0.060
    planar_p_min: float = 0.35
    planar_c_max: float = 0.035
    planar_gap_max: float = 0.25
    planar_neff_min: float = 6.0
    vertical_nz_max: float = 0.18
    horizontal_nz_min: float = 0.92
    audit_sample_size: int = 5_000
    audit_min_planar: int = 200
    audit_seed: int = 0
    kdtree_workers: int = -1


@dataclass
class _VoxelTable:
    keys: np.ndarray
    xyz: np.ndarray
    counts: np.ndarray
    z_min: np.ndarray
    z_max: np.ndarray
    primary_sid: np.ndarray
    normal_sum: np.ndarray | None
    intensity_sum: np.ndarray | None
    rgb_sum: np.ndarray | None


def pack_voxel_keys_int64(ijk: np.ndarray) -> np.ndarray:
    """Pack integer voxel indices (N, 3) within [-2^20, 2^20 - 1] into monotonic int64 keys."""
    ix = (ijk[:, 0].astype(np.int64, copy=False) + OFFSET_21) & MASK_21
    iy = (ijk[:, 1].astype(np.int64, copy=False) + OFFSET_21) & MASK_21
    iz = (ijk[:, 2].astype(np.int64, copy=False) + OFFSET_21) & MASK_21
    return (ix << 42) | (iy << 21) | iz


def unpack_voxel_keys_int64(keys: np.ndarray) -> np.ndarray:
    """Unpack monotonic int64 voxel keys back to signed (N, 3) int64 indices."""
    ix = ((keys >> 42) & MASK_21) - OFFSET_21
    iy = ((keys >> 21) & MASK_21) - OFFSET_21
    iz = (keys & MASK_21) - OFFSET_21
    return np.column_stack((ix, iy, iz))


def pack_voxel_keys_void24(ijk: np.ndarray) -> np.ndarray:
    """Pack arbitrary (N, 3) int64 voxel indices into lexicographic 24-byte void keys."""
    contig = np.ascontiguousarray(ijk, dtype=np.int64)
    return contig.view(VOID24_DTYPE).ravel()


def _ijk_exceeds_int64_range(ijk: np.ndarray) -> bool:
    if ijk.size == 0:
        return False
    return int(ijk.min()) < -OFFSET_21 or int(ijk.max()) >= OFFSET_21


def _dominant_station_ids(sids: np.ndarray, counts: np.ndarray, starts: np.ndarray) -> np.ndarray:
    if sids.size == 0:
        return np.empty(0, dtype=np.int16)
    first_sid = sids[0]
    if bool(np.all(sids == first_sid)):
        return np.full(len(starts), first_sid, dtype=np.int16)

    ends = np.empty_like(starts)
    ends[:-1] = starts[1:]
    ends[-1] = len(sids)
    merged_sid = sids[starts].copy()
    multi = np.flatnonzero((ends - starts) > 1)
    for group_idx in multi:
        lo = int(starts[group_idx])
        hi = int(ends[group_idx])
        best_pos = lo + int(np.argmax(counts[lo:hi]))
        merged_sid[group_idx] = sids[best_pos]
    return merged_sid


def _merge_tables(tables: list[_VoxelTable]) -> _VoxelTable:
    if len(tables) == 1:
        return tables[0]

    lengths = [len(t.keys) for t in tables]
    has_normals = any(t.normal_sum is not None for t in tables)
    has_intensity = any(t.intensity_sum is not None for t in tables)
    has_rgb = any(t.rgb_sum is not None for t in tables)

    keys_all = np.concatenate([t.keys for t in tables])
    for t in tables:
        t.keys = np.empty(0, dtype=keys_all.dtype)
    order = np.argsort(keys_all, kind="quicksort")
    s_keys = keys_all[order]
    del keys_all

    first_mask = np.empty(len(s_keys), dtype=bool)
    first_mask[0] = True
    first_mask[1:] = s_keys[1:] != s_keys[:-1]
    starts = np.flatnonzero(first_mask)
    del first_mask

    u_keys = s_keys[starts]
    del s_keys

    counts_all = np.concatenate([t.counts for t in tables])
    for t in tables:
        t.counts = np.empty(0, dtype=np.uint32)
    s_counts = counts_all[order]
    del counts_all
    u_counts = np.add.reduceat(s_counts.astype(np.uint64), starts).astype(np.uint32)

    # Merge xyz one axis at a time in float64 to avoid allocating an (N, 3) float64 copy.
    xyz_all = np.concatenate([t.xyz for t in tables], axis=0)
    for t in tables:
        t.xyz = np.empty((0, 3), dtype=np.float32)
    u_xyz = np.empty((len(starts), 3), dtype=np.float32)
    w_f64 = s_counts.astype(np.float64)
    inv_u = 1.0 / u_counts.astype(np.float64)
    for axis in range(3):
        axis_weighted = xyz_all[order, axis].astype(np.float64) * w_f64
        u_xyz[:, axis] = (np.add.reduceat(axis_weighted, starts) * inv_u).astype(np.float32)
        del axis_weighted
    del xyz_all, w_f64, inv_u

    z_min_all = np.concatenate([t.z_min for t in tables])
    for t in tables:
        t.z_min = np.empty(0, dtype=np.float32)
    u_z_min = np.minimum.reduceat(z_min_all[order], starts).astype(np.float32)
    del z_min_all

    z_max_all = np.concatenate([t.z_max for t in tables])
    for t in tables:
        t.z_max = np.empty(0, dtype=np.float32)
    u_z_max = np.maximum.reduceat(z_max_all[order], starts).astype(np.float32)
    del z_max_all

    sid_all = np.concatenate([t.primary_sid for t in tables])
    for t in tables:
        t.primary_sid = np.empty(0, dtype=np.int16)
    u_sid = _dominant_station_ids(sid_all[order], s_counts, starts)
    del sid_all, s_counts

    u_normal = None
    if has_normals:
        normal_all = np.concatenate(
            [
                t.normal_sum
                if t.normal_sum is not None
                else np.zeros((n_rows, 3), dtype=np.float32)
                for t, n_rows in zip(tables, lengths, strict=True)
            ],
            axis=0,
        )
        for t in tables:
            t.normal_sum = None
        u_normal = np.add.reduceat(normal_all[order], starts, axis=0).astype(np.float32)
        del normal_all

    u_intensity = None
    if has_intensity:
        intensity_all = np.concatenate(
            [
                t.intensity_sum
                if t.intensity_sum is not None
                else np.zeros(n_rows, dtype=np.float32)
                for t, n_rows in zip(tables, lengths, strict=True)
            ]
        )
        for t in tables:
            t.intensity_sum = None
        u_intensity = np.add.reduceat(intensity_all[order].astype(np.float64), starts).astype(
            np.float32
        )
        del intensity_all

    u_rgb = None
    if has_rgb:
        rgb_all = np.concatenate(
            [
                t.rgb_sum if t.rgb_sum is not None else np.zeros((n_rows, 3), dtype=np.float32)
                for t, n_rows in zip(tables, lengths, strict=True)
            ],
            axis=0,
        )
        for t in tables:
            t.rgb_sum = None
        u_rgb = np.add.reduceat(rgb_all[order].astype(np.float64), starts, axis=0).astype(
            np.float32
        )
        del rgb_all

    del order, starts
    return _VoxelTable(
        keys=u_keys,
        xyz=u_xyz,
        counts=u_counts,
        z_min=u_z_min,
        z_max=u_z_max,
        primary_sid=u_sid,
        normal_sum=u_normal,
        intensity_sum=u_intensity,
        rgb_sum=u_rgb,
    )


def _normalize_vectors(vectors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    norms = np.linalg.norm(vectors, axis=1)
    valid = np.isfinite(norms) & (norms > 1e-6)
    unit = np.zeros_like(vectors, dtype=np.float32)
    unit[valid] = (vectors[valid] / norms[valid, None]).astype(np.float32)
    unit[~valid, 2] = 1.0
    return unit, valid


def _stage1_seed_normals(
    tree: cKDTree,
    xyz: np.ndarray,
    query_indices: np.ndarray,
    config: VoxelCoreConfig,
) -> np.ndarray:
    n_voxels = len(xyz)
    n_queries = len(query_indices)
    seed_normals = np.zeros((n_queries, 3), dtype=np.float32)
    seed_normals[:, 2] = 1.0
    k1 = min(config.stage1_k, n_voxels)
    k_min = min(config.stage1_k_min, n_voxels)
    if k1 < 3:
        return seed_normals

    for start in range(0, n_queries, config.pca_batch_size):
        stop = min(start + config.pca_batch_size, n_queries)
        q_idx = query_indices[start:stop]
        q_xyz = xyz[q_idx]

        _, nbr_idx = tree.query(
            q_xyz,
            k=k1,
            distance_upper_bound=config.stage1_radius_m,
            workers=config.kdtree_workers,
        )
        if nbr_idx.ndim == 1:
            nbr_idx = nbr_idx[:, None]

        valid = nbr_idx < n_voxels
        valid_counts = valid.sum(axis=1)

        sparse_pos = np.flatnonzero(valid_counts < k_min)
        if sparse_pos.size > 0 and k_min >= 3:
            _, fb_idx = tree.query(q_xyz[sparse_pos], k=k_min, workers=config.kdtree_workers)
            if fb_idx.ndim == 1:
                fb_idx = fb_idx[:, None]
            nbr_idx[sparse_pos, :k_min] = fb_idx
            valid[sparse_pos, :] = False
            valid[sparse_pos, :k_min] = fb_idx < n_voxels

        safe_idx = np.where(valid, nbr_idx, 0)
        pts = xyz[safe_idx]
        w = valid.astype(np.float32)
        w_sum = np.maximum(w.sum(axis=1), 1.0)
        mean = np.einsum("bk,bkd->bd", w, pts) / w_sum[:, None]
        centered = (pts - mean[:, None, :]) * w[:, :, None]
        cov = np.einsum("bki,bkj->bij", centered, centered) / w_sum[:, None, None]
        _, eigvecs = np.linalg.eigh(cov)
        seed_normals[start:stop] = eigvecs[:, :, 0].astype(np.float32)

    return seed_normals


def _stage2_bilateral_pca(
    tree: cKDTree,
    xyz: np.ndarray,
    query_indices: np.ndarray,
    all_seed_normals: np.ndarray,
    config: VoxelCoreConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n_voxels = len(xyz)
    n_queries = len(query_indices)
    normals = np.zeros((n_queries, 3), dtype=np.float32)
    normals[:, 2] = 1.0
    planarity = np.zeros(n_queries, dtype=np.float32)
    linearity = np.zeros(n_queries, dtype=np.float32)
    curvature = np.zeros(n_queries, dtype=np.float32)
    gap_frac = np.ones(n_queries, dtype=np.float32)
    n_eff = np.zeros(n_queries, dtype=np.float32)

    k2 = min(config.stage2_k, n_voxels)
    if k2 < 3:
        return normals, planarity, linearity, curvature, gap_frac, n_eff

    inv_two_sigma2 = 0.5 / (config.sigma_perp_m * config.sigma_perp_m)

    for start in range(0, n_queries, config.pca_batch_size):
        stop = min(start + config.pca_batch_size, n_queries)
        q_idx = query_indices[start:stop]
        q_xyz = xyz[q_idx]
        n_seed = all_seed_normals[q_idx]

        _, nbr_idx = tree.query(
            q_xyz,
            k=k2,
            distance_upper_bound=config.stage2_radius_m,
            workers=config.kdtree_workers,
        )
        if nbr_idx.ndim == 1:
            nbr_idx = nbr_idx[:, None]

        valid = nbr_idx < n_voxels
        safe_idx = np.where(valid, nbr_idx, 0)
        pts = xyz[safe_idx]
        delta = pts - q_xyz[:, None, :]

        d_perp = np.abs(np.einsum("bkd,bd->bk", delta, n_seed))
        valid_counts = np.maximum(valid.sum(axis=1), 1)
        in_gap = valid & (d_perp > config.gap_min_m) & (d_perp <= config.gap_max_m)
        gap_frac[start:stop] = (in_gap.sum(axis=1) / valid_counts).astype(np.float32)

        nbr_normals = all_seed_normals[safe_idx]
        cos_align = np.abs(np.einsum("bkd,bd->bk", nbr_normals, n_seed))
        w_perp = np.exp(-(d_perp * d_perp) * inv_two_sigma2)
        w = np.where(valid & (cos_align >= config.normal_cos_gate), w_perp, 0.0).astype(np.float32)

        w_sum = w.sum(axis=1)
        n_eff[start:stop] = w_sum
        w_safe = np.maximum(w_sum, 1e-8)

        mean = np.einsum("bk,bkd->bd", w, pts) / w_safe[:, None]
        centered = pts - mean[:, None, :]
        cov = np.einsum("bk,bki,bkj->bij", w, centered, centered) / w_safe[:, None, None]

        eigvals, eigvecs = np.linalg.eigh(cov)
        l3 = np.maximum(eigvals[:, 0], 0.0)
        l2 = np.maximum(eigvals[:, 1], 0.0)
        l1 = np.maximum(eigvals[:, 2], 1e-12)
        l_sum = np.maximum(l1 + l2 + l3, 1e-12)

        planarity[start:stop] = ((l2 - l3) / l1).astype(np.float32)
        linearity[start:stop] = ((l1 - l2) / l1).astype(np.float32)
        curvature[start:stop] = (l3 / l_sum).astype(np.float32)

        refined = eigvecs[:, :, 0].astype(np.float32)
        flip = np.sum(refined * n_seed, axis=1) < 0.0
        refined[flip] *= -1.0
        normals[start:stop] = refined

    return normals, planarity, linearity, curvature, gap_frac, n_eff


def _audit_precomputed_normals(
    tree: cKDTree,
    table: _VoxelTable,
    precomputed_unit: np.ndarray,
    precomputed_valid: np.ndarray,
    manifest: IngestManifest,
    config: VoxelCoreConfig,
) -> NormalVerificationReport:
    n_voxels = len(table.xyz)
    eligible = np.flatnonzero(precomputed_valid & (table.counts >= 2))
    if eligible.size < config.audit_min_planar:
        eligible = np.flatnonzero(precomputed_valid)
    if eligible.size == 0:
        return NormalVerificationReport(
            had_precomputed_normals=True,
            decision="REJECTED_NOISY_FALLBACK",
            sample_planar_count=0,
            median_pca_angle_deg=None,
            p90_pca_angle_deg=None,
            frac_within_15deg=None,
            median_ray_angle_deg=None,
        )

    rng = np.random.default_rng(config.audit_seed)
    sample_n = min(config.audit_sample_size, eligible.size)
    sample_idx = np.sort(rng.choice(eligible, size=sample_n, replace=False))

    k2 = min(config.stage2_k, n_voxels)
    _, nbr_idx = tree.query(
        table.xyz[sample_idx],
        k=k2,
        distance_upper_bound=config.stage2_radius_m,
        workers=config.kdtree_workers,
    )
    valid_nbrs = nbr_idx[nbr_idx < n_voxels]
    seed_subset = np.unique(np.concatenate((sample_idx, valid_nbrs)))
    subset_seeds = _stage1_seed_normals(tree, table.xyz, seed_subset, config)

    sparse_seed_map = np.zeros((n_voxels, 3), dtype=np.float32)
    sparse_seed_map[:, 2] = 1.0
    sparse_seed_map[seed_subset] = subset_seeds

    pca_normals, planarity, _, curvature, gap_frac, n_eff = _stage2_bilateral_pca(
        tree, table.xyz, sample_idx, sparse_seed_map, config
    )

    planar_mask = (
        (planarity >= 0.50)
        & (curvature <= 0.03)
        & (gap_frac <= 0.20)
        & (n_eff >= config.planar_neff_min)
    )
    planar_count = int(planar_mask.sum())
    if planar_count == 0:
        return NormalVerificationReport(
            had_precomputed_normals=True,
            decision="REJECTED_NOISY_FALLBACK",
            sample_planar_count=0,
            median_pca_angle_deg=None,
            p90_pca_angle_deg=None,
            frac_within_15deg=None,
            median_ray_angle_deg=None,
        )

    planar_idx = sample_idx[planar_mask]
    n_pre_p = precomputed_unit[planar_idx]
    n_pca_p = pca_normals[planar_mask]
    cos_theta = np.clip(np.abs(np.sum(n_pre_p * n_pca_p, axis=1)), 0.0, 1.0)
    theta_deg = np.degrees(np.arccos(cos_theta))

    median_theta = float(np.median(theta_deg))
    p90_theta = float(np.percentile(theta_deg, 90.0))
    frac_15 = float(np.mean(theta_deg < 15.0))

    median_ray_deg: float | None = None
    origin_by_sid = {
        stn.station_id: stn.optical_origin
        for stn in manifest.stations
        if stn.optical_origin is not None
    }
    if origin_by_sid:
        ray_angles: list[np.ndarray] = []
        planar_sids = table.primary_sid[planar_idx]
        for sid, origin in origin_by_sid.items():
            sid_mask = planar_sids == sid
            if not np.any(sid_mask):
                continue
            rays = origin[None, :] - table.xyz[planar_idx[sid_mask]].astype(np.float64)
            ray_norms = np.linalg.norm(rays, axis=1)
            good_ray = ray_norms > 1e-4
            if not np.any(good_ray):
                continue
            rays_unit = rays[good_ray] / ray_norms[good_ray, None]
            dots = np.sum(n_pre_p[sid_mask][good_ray] * rays_unit, axis=1)
            ray_angles.append(np.degrees(np.arccos(np.clip(np.abs(dots), 0.0, 1.0))))
        if ray_angles:
            median_ray_deg = float(np.median(np.concatenate(ray_angles)))

    suspect_semantics = any(
        stn.normals_semantic == "scan_direction_suspect" for stn in manifest.stations
    )

    if planar_count < config.audit_min_planar:
        decision = "REJECTED_NOISY_FALLBACK"
    elif median_theta <= 10.0 and p90_theta <= 20.0 and frac_15 >= 0.85 and not suspect_semantics:
        decision = "VERIFIED_SURFACE"
    elif (
        median_theta > 20.0
        or frac_15 < 0.50
        or (median_ray_deg is not None and median_ray_deg < 12.0)
    ):
        decision = "REJECTED_SCAN_DIRECTION"
    else:
        decision = "REJECTED_NOISY_FALLBACK"

    return NormalVerificationReport(
        had_precomputed_normals=True,
        decision=decision,
        sample_planar_count=planar_count,
        median_pca_angle_deg=median_theta,
        p90_pca_angle_deg=p90_theta,
        frac_within_15deg=frac_15,
        median_ray_angle_deg=median_ray_deg,
    )


class StreamingVoxelCore:
    """Single-pass bounded-memory 3 cm sparse voxel accumulator and bilateral PCA solver."""

    def __init__(
        self,
        voxel_m: float = 0.03,
        config: VoxelCoreConfig | None = None,
        local_origin_shift: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> None:
        if voxel_m <= 0.0:
            raise ValueError(f"voxel_m must be positive, got {voxel_m}")
        self.voxel_m = float(voxel_m)
        self.config = config if config is not None else VoxelCoreConfig()
        self.local_origin_shift = local_origin_shift
        self._key_encoding = "int64_21bit"
        self._staged: list[_VoxelTable] = []
        self._staged_rows = 0
        self._total_raw_points = 0
        self._warnings: list[PreprocessWarning] = []
        self._resized_to_4cm = False

    def _switch_to_void24(self) -> None:
        if self._key_encoding == "void24_fallback":
            return
        self._key_encoding = "void24_fallback"
        for table in self._staged:
            ijk = unpack_voxel_keys_int64(table.keys)
            table.keys = pack_voxel_keys_void24(ijk)
        self._warnings.append(
            PreprocessWarning(
                code="VOXEL_KEY_RANGE_FALLBACK",
                module="voxel_core",
                station_id=None,
                message="Voxel index exceeded 21-bit range; switched to 24-byte void keys",
            )
        )

    def _rebin_to_adaptive_voxel_size(self, table: _VoxelTable) -> _VoxelTable:
        target_m = self.config.adaptive_voxel_m
        ijk = np.floor(table.xyz.astype(np.float64) / target_m).astype(np.int64)
        if self._key_encoding == "int64_21bit" and _ijk_exceeds_int64_range(ijk):
            self._key_encoding = "void24_fallback"
            self._warnings.append(
                PreprocessWarning(
                    code="VOXEL_KEY_RANGE_FALLBACK",
                    module="voxel_core",
                    station_id=None,
                    message="Voxel index exceeded 21-bit range during 4 cm re-binning",
                )
            )
        new_keys = (
            pack_voxel_keys_int64(ijk)
            if self._key_encoding == "int64_21bit"
            else pack_voxel_keys_void24(ijk)
        )
        rebinned_input = _VoxelTable(
            keys=new_keys,
            xyz=table.xyz,
            counts=table.counts,
            z_min=table.z_min,
            z_max=table.z_max,
            primary_sid=table.primary_sid,
            normal_sum=table.normal_sum,
            intensity_sum=table.intensity_sum,
            rgb_sum=table.rgb_sum,
        )
        empty_partner = _VoxelTable(
            keys=np.empty(0, dtype=new_keys.dtype),
            xyz=np.empty((0, 3), dtype=np.float32),
            counts=np.empty(0, dtype=np.uint32),
            z_min=np.empty(0, dtype=np.float32),
            z_max=np.empty(0, dtype=np.float32),
            primary_sid=np.empty(0, dtype=np.int16),
            normal_sum=(
                np.empty((0, 3), dtype=np.float32) if table.normal_sum is not None else None
            ),
            intensity_sum=(
                np.empty(0, dtype=np.float32) if table.intensity_sum is not None else None
            ),
            rgb_sum=np.empty((0, 3), dtype=np.float32) if table.rgb_sum is not None else None,
        )
        rebinned = _merge_tables([rebinned_input, empty_partner])
        self.voxel_m = target_m
        self._resized_to_4cm = True
        self._warnings.append(
            PreprocessWarning(
                code="ADAPTIVE_VOXEL_RESIZE_4CM",
                module="voxel_core",
                station_id=None,
                message=(
                    f"Unique 3 cm voxels ({len(table.keys)}) exceeded "
                    f"{self.config.max_voxels_at_3cm}; re-binned in place to "
                    f"{target_m:.2f} m ({len(rebinned.keys)} voxels)"
                ),
            )
        )
        return rebinned

    def _compact(self) -> None:
        if len(self._staged) <= 1:
            self._staged_rows = 0
            return
        tables = self._staged
        self._staged = []
        self._staged_rows = 0
        merged = _merge_tables(tables)
        del tables
        if (
            not self._resized_to_4cm
            and self.voxel_m < self.config.adaptive_voxel_m
            and len(merged.keys) > self.config.max_voxels_at_3cm
        ):
            merged = self._rebin_to_adaptive_voxel_size(merged)
        self._staged = [merged]

    def _accumulate_subbatch(
        self,
        xyz_sub: np.ndarray,
        station_id: int,
        normals_sub: np.ndarray | None,
        intensity_sub: np.ndarray | None,
        rgb_sub: np.ndarray | None,
    ) -> None:
        n_pts = len(xyz_sub)
        if n_pts == 0:
            return

        ijk = np.floor(xyz_sub / self.voxel_m).astype(np.int64)
        if self._key_encoding == "int64_21bit" and _ijk_exceeds_int64_range(ijk):
            self._switch_to_void24()

        keys = (
            pack_voxel_keys_int64(ijk)
            if self._key_encoding == "int64_21bit"
            else pack_voxel_keys_void24(ijk)
        )
        del ijk

        order = np.argsort(keys, kind="quicksort")
        s_keys = keys[order]
        del keys

        first_mask = np.empty(n_pts, dtype=bool)
        first_mask[0] = True
        first_mask[1:] = s_keys[1:] != s_keys[:-1]
        starts = np.flatnonzero(first_mask)
        del first_mask

        u_keys = s_keys[starts]
        del s_keys

        ends = np.empty_like(starts)
        ends[:-1] = starts[1:]
        ends[-1] = n_pts
        u_counts = (ends - starts).astype(np.uint32)
        del ends

        xyz_ord = xyz_sub[order]
        u_xyz = (np.add.reduceat(xyz_ord, starts, axis=0) / u_counts[:, None]).astype(np.float32)
        u_z_min = np.minimum.reduceat(xyz_ord[:, 2], starts).astype(np.float32)
        u_z_max = np.maximum.reduceat(xyz_ord[:, 2], starts).astype(np.float32)
        del xyz_ord

        u_sid = np.full(len(u_keys), station_id, dtype=np.int16)

        u_normal: np.ndarray | None = None
        if normals_sub is not None:
            n_ord = normals_sub[order].astype(np.float32, copy=False)
            n_norms = np.linalg.norm(n_ord, axis=1)
            n_valid = np.isfinite(n_norms) & (n_norms > 1e-6)
            n_unit = np.zeros_like(n_ord)
            n_unit[n_valid] = n_ord[n_valid] / n_norms[n_valid, None]
            u_normal = np.add.reduceat(n_unit, starts, axis=0).astype(np.float32)
            del n_ord, n_norms, n_valid, n_unit

        u_intensity: np.ndarray | None = None
        if intensity_sub is not None:
            i_ord = np.nan_to_num(intensity_sub[order].astype(np.float64), nan=0.0)
            u_intensity = np.add.reduceat(i_ord, starts).astype(np.float32)
            del i_ord

        u_rgb: np.ndarray | None = None
        if rgb_sub is not None:
            rgb_ord = rgb_sub[order].astype(np.float64)
            u_rgb = np.add.reduceat(rgb_ord, starts, axis=0).astype(np.float32)
            del rgb_ord

        del order, starts
        table = _VoxelTable(
            keys=u_keys,
            xyz=u_xyz,
            counts=u_counts,
            z_min=u_z_min,
            z_max=u_z_max,
            primary_sid=u_sid,
            normal_sum=u_normal,
            intensity_sum=u_intensity,
            rgb_sum=u_rgb,
        )
        self._staged.append(table)
        self._staged_rows += len(u_keys)
        self._total_raw_points += n_pts

        if self._staged_rows >= self.config.compact_threshold:
            self._compact()

    def accumulate_chunk(self, chunk: PointChunk, virtual_mask: np.ndarray | None = None) -> None:
        """Ingest one PointChunk in 500k-point sub-batches, optionally excluding virtual points."""
        n_total = len(chunk.xyz)
        if n_total == 0:
            self._warnings.append(
                PreprocessWarning(
                    code="EMPTY_STATION_SKIPPED",
                    module="voxel_core",
                    station_id=chunk.station_id,
                    message=(
                        f"Skipped empty chunk {chunk.chunk_index} for station {chunk.station_id}"
                    ),
                )
            )
            return

        if virtual_mask is not None:
            if len(virtual_mask) != n_total:
                raise ValueError(
                    f"virtual_mask length {len(virtual_mask)} does not match chunk size {n_total}"
                )
            keep_all = ~np.asarray(virtual_mask, dtype=bool)
            if not np.any(keep_all):
                return
        else:
            keep_all = None

        step = self.config.sub_batch_points
        for start in range(0, n_total, step):
            stop = min(start + step, n_total)
            if keep_all is not None:
                sub_keep = keep_all[start:stop]
                if not np.any(sub_keep):
                    continue
                xyz_sub = chunk.xyz[start:stop][sub_keep]
                n_sub = chunk.normals[start:stop][sub_keep] if chunk.normals is not None else None
                i_sub = (
                    chunk.intensity[start:stop][sub_keep] if chunk.intensity is not None else None
                )
                rgb_sub = chunk.rgb[start:stop][sub_keep] if chunk.rgb is not None else None
            else:
                xyz_sub = chunk.xyz[start:stop]
                n_sub = chunk.normals[start:stop] if chunk.normals is not None else None
                i_sub = chunk.intensity[start:stop] if chunk.intensity is not None else None
                rgb_sub = chunk.rgb[start:stop] if chunk.rgb is not None else None

            self._accumulate_subbatch(xyz_sub, chunk.station_id, n_sub, i_sub, rgb_sub)

    def finalize(self, manifest: IngestManifest) -> VoxelField:
        """Compact voxels, audit precomputed normals, run bilateral PCA, and emit VoxelField."""
        if self._total_raw_points == 0 or not self._staged:
            raise EmptyPointCloudError("StreamingVoxelCore received zero valid points")

        self._compact()
        table = self._staged[0]
        if (
            not self._resized_to_4cm
            and self.voxel_m < self.config.adaptive_voxel_m
            and len(table.keys) > self.config.max_voxels_at_3cm
        ):
            table = self._rebin_to_adaptive_voxel_size(table)
        self._staged = []
        self._staged_rows = 0

        if manifest.scan_topology is ScanTopology.UNIFIED_MERGED:
            table.primary_sid = np.full(len(table.keys), -1, dtype=np.int16)

        n_voxels = len(table.xyz)
        all_indices = np.arange(n_voxels, dtype=np.int64)
        tree = cKDTree(table.xyz, compact_nodes=True, balanced_tree=False)

        oriented_mask = np.zeros(n_voxels, dtype=bool)
        if table.normal_sum is not None:
            pre_unit, pre_valid = _normalize_vectors(table.normal_sum)
            table.normal_sum = None
            audit = _audit_precomputed_normals(
                tree, table, pre_unit, pre_valid, manifest, self.config
            )
            if audit.decision == "VERIFIED_SURFACE":
                normals, planarity, linearity, curvature, gap_frac, n_eff = _stage2_bilateral_pca(
                    tree, table.xyz, all_indices, pre_unit, self.config
                )
                normal_source = NormalSource.PRECOMPUTED_VERIFIED
                oriented_mask = pre_valid
            elif audit.decision == "REJECTED_SCAN_DIRECTION":
                self._warnings.append(
                    PreprocessWarning(
                        code="PRECOMPUTED_NORMALS_REJECTED_SCAN_DIR",
                        module="voxel_core",
                        station_id=None,
                        message=(
                            f"Rejected E57 normals as scan directions "
                            f"(median={audit.median_pca_angle_deg:.2f} deg); "
                            "computed Bilateral PCA and oriented signs toward free space"
                        ),
                    )
                )
                seeds = _stage1_seed_normals(tree, table.xyz, all_indices, self.config)
                normals, planarity, linearity, curvature, gap_frac, n_eff = _stage2_bilateral_pca(
                    tree, table.xyz, all_indices, seeds, self.config
                )
                flip = pre_valid & (np.sum(normals * pre_unit, axis=1) < 0.0)
                normals[flip] *= -1.0
                oriented_mask = pre_valid
                normal_source = NormalSource.PCA_BILATERAL_RAY_ORIENTED
            else:
                self._warnings.append(
                    PreprocessWarning(
                        code="PRECOMPUTED_NORMALS_NOISY_FALLBACK",
                        module="voxel_core",
                        station_id=None,
                        message=(
                            "Precomputed normals failed surface verification; "
                            "falling back to full Two-Stage Bilateral PCA"
                        ),
                    )
                )
                seeds = _stage1_seed_normals(tree, table.xyz, all_indices, self.config)
                normals, planarity, linearity, curvature, gap_frac, n_eff = _stage2_bilateral_pca(
                    tree, table.xyz, all_indices, seeds, self.config
                )
                normal_source = NormalSource.PCA_BILATERAL
            del pre_unit, pre_valid
        else:
            audit = NormalVerificationReport(
                had_precomputed_normals=False,
                decision="NO_PRECOMPUTED_NORMALS",
                sample_planar_count=0,
                median_pca_angle_deg=None,
                p90_pca_angle_deg=None,
                frac_within_15deg=None,
                median_ray_angle_deg=None,
            )
            seeds = _stage1_seed_normals(tree, table.xyz, all_indices, self.config)
            normals, planarity, linearity, curvature, gap_frac, n_eff = _stage2_bilateral_pca(
                tree, table.xyz, all_indices, seeds, self.config
            )
            normal_source = NormalSource.PCA_BILATERAL

        # Orient unoriented normals toward optical_origin when structured station poses exist.
        if not np.any(oriented_mask):
            origin_by_sid = {
                stn.station_id: stn.optical_origin
                for stn in manifest.stations
                if stn.optical_origin is not None
            }
            for sid, origin in origin_by_sid.items():
                sid_mask = table.primary_sid == sid
                if not np.any(sid_mask):
                    continue
                to_origin = origin[None, :] - table.xyz[sid_mask].astype(np.float64)
                flip_sub = np.sum(normals[sid_mask] * to_origin, axis=1) < 0.0
                if np.any(flip_sub):
                    sid_indices = np.flatnonzero(sid_mask)
                    normals[sid_indices[flip_sub]] *= -1.0
                oriented_mask[sid_mask] = True
            if np.any(oriented_mask):
                normal_source = NormalSource.PCA_BILATERAL_RAY_ORIENTED

        is_planar = (
            (planarity >= self.config.planar_p_min)
            & (curvature <= self.config.planar_c_max)
            & (gap_frac <= self.config.planar_gap_max)
            & (n_eff >= self.config.planar_neff_min)
        )
        abs_nz = np.abs(normals[:, 2])
        is_vertical = is_planar & (abs_nz <= self.config.vertical_nz_max)
        is_horizontal = is_planar & (abs_nz >= self.config.horizontal_nz_min)

        flags = np.full(n_voxels, int(VoxelFlags.IS_NON_VIRTUAL), dtype=np.uint8)
        flags[is_planar] |= int(VoxelFlags.IS_PLANAR)
        flags[is_vertical] |= int(VoxelFlags.IS_VERTICAL)
        flags[is_horizontal] |= int(VoxelFlags.IS_HORIZONTAL)
        flags[oriented_mask] |= int(VoxelFlags.NORMALS_ORIENTED)

        intensity_mean: np.ndarray | None = None
        if table.intensity_sum is not None:
            intensity_mean = (table.intensity_sum / table.counts).astype(np.float32)

        rgb_mean: np.ndarray | None = None
        if table.rgb_sum is not None:
            rgb_mean = np.clip(np.rint(table.rgb_sum / table.counts[:, None]), 0.0, 255.0).astype(
                np.uint8
            )

        peak_ram_mb = 0.0
        if tracemalloc.is_tracing():
            _, peak_bytes = tracemalloc.get_traced_memory()
            peak_ram_mb = peak_bytes / 1e6

        return VoxelField(
            schema_version="1.0",
            voxel_m=self.voxel_m,
            key_encoding=self._key_encoding,
            local_origin_shift=self.local_origin_shift,
            total_raw_points_ingested=self._total_raw_points,
            packed_keys=table.keys,
            xyz=table.xyz,
            counts=table.counts,
            z_min=table.z_min,
            z_max=table.z_max,
            normals=normals,
            planarity=planarity,
            linearity=linearity,
            curvature=curvature,
            gap_frac=gap_frac,
            flags=flags,
            primary_sid=table.primary_sid,
            intensity_mean=intensity_mean,
            rgb_mean=rgb_mean,
            normal_source=normal_source,
            normal_audit=audit,
            peak_ram_mb_measured=peak_ram_mb,
            warnings=tuple(self._warnings),
        )


def query_voxel_flags(voxel_field: VoxelField, xyz: np.ndarray) -> np.ndarray:
    """Look up VoxelFlags (uint8) for arbitrary shifted world XYZ points via searchsorted."""
    pts = np.asarray(xyz, dtype=np.float64)
    if pts.size == 0:
        return np.empty(0, dtype=np.uint8)
    ijk = np.floor(pts / voxel_field.voxel_m).astype(np.int64)
    if voxel_field.key_encoding == "int64_21bit":
        in_range = (
            (ijk[:, 0] >= -OFFSET_21)
            & (ijk[:, 0] < OFFSET_21)
            & (ijk[:, 1] >= -OFFSET_21)
            & (ijk[:, 1] < OFFSET_21)
            & (ijk[:, 2] >= -OFFSET_21)
            & (ijk[:, 2] < OFFSET_21)
        )
        keys = pack_voxel_keys_int64(ijk)
    else:
        in_range = np.ones(len(ijk), dtype=bool)
        keys = pack_voxel_keys_void24(ijk)

    n_keys = len(voxel_field.packed_keys)
    found_flags = np.zeros(len(pts), dtype=np.uint8)
    if n_keys == 0:
        return found_flags

    pos = np.searchsorted(voxel_field.packed_keys, keys)
    valid_pos = in_range & (pos < n_keys)
    safe_pos = np.where(valid_pos, pos, 0)
    matched = valid_pos & (voxel_field.packed_keys[safe_pos] == keys)
    found_flags[matched] = voxel_field.flags[safe_pos[matched]]
    return found_flags
