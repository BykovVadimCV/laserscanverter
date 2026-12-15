from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from laserscanverter.contracts import (
    MirrorAperture,
    MirrorSeed,
    PointChunk,
    PreprocessWarning,
    ReflectionReport,
    ScanTopology,
)
from laserscanverter.ingest.stream import E57Stream
from laserscanverter.preprocess.voxel_core import pack_voxel_keys_int64


@dataclass(frozen=True)
class ReflectionConfig:
    """Configuration for topology-gated single-echo specular reflection filtering."""

    enabled: bool = True
    voxel_m: float = 0.03
    max_station_voxels: int = 400_000
    slab_nz_min: float = 0.85
    slab_z_margin_m: float = 0.18
    z_band_rel_station: tuple[float, float] = (-1.2, 1.5)
    ransac_iterations: int = 200
    ransac_inlier_m: float = 0.04
    ransac_min_inliers: int = 80
    max_planes: int = 12
    offset_sweep_m: tuple[float, ...] = (-0.06, -0.03, 0.0, 0.03, 0.06)
    behind_plane_margin_m: float = 0.12
    front_plane_margin_m: float = 0.05
    pass1_match_radius_m: float = 0.05
    pass1_sigma_m: float = 0.025
    normal_cos_min: float = 0.80
    score_threshold: float = 0.35
    aperture_cell_m: float = 0.10
    aperture_min_points: int = 25
    min_aperture_span_m: float = 0.25
    elevated_match_ratio: float = 0.35
    floor_touch_match_ratio: float = 0.65
    floor_touch_margin_m: float = 0.20
    seeded_match_ratio: float = 0.20
    aperture_pad_m: float = 0.06
    pass2_match_radius_m: float = 0.06
    seed_plane_snap_m: float = 0.15
    kdtree_workers: int = -1
    rng_seed: int = 0


def _fast_station_normals(
    tree: cKDTree, xyz: np.ndarray, k: int = 12, radius_m: float = 0.10, workers: int = -1
) -> np.ndarray:
    n_pts = len(xyz)
    normals = np.zeros((n_pts, 3), dtype=np.float32)
    normals[:, 2] = 1.0
    k_eff = min(k, n_pts)
    if k_eff < 3:
        return normals

    batch_size = 50_000
    for start in range(0, n_pts, batch_size):
        stop = min(start + batch_size, n_pts)
        q_xyz = xyz[start:stop]
        _, nbr_idx = tree.query(q_xyz, k=k_eff, distance_upper_bound=radius_m, workers=workers)
        if nbr_idx.ndim == 1:
            nbr_idx = nbr_idx[:, None]
        valid = nbr_idx < n_pts
        safe = np.where(valid, nbr_idx, 0)
        pts = xyz[safe]
        w = valid.astype(np.float32)
        w_sum = np.maximum(w.sum(axis=1), 1.0)
        mean = np.einsum("bk,bkd->bd", w, pts) / w_sum[:, None]
        centered = (pts - mean[:, None, :]) * w[:, :, None]
        cov = np.einsum("bki,bkj->bij", centered, centered) / w_sum[:, None, None]
        _, eigvecs = np.linalg.eigh(cov)
        normals[start:stop] = eigvecs[:, :, 0].astype(np.float32)
    return normals


def _extract_vertical_planes(
    xyz: np.ndarray,
    normals: np.ndarray,
    station_origin: np.ndarray,
    config: ReflectionConfig,
) -> list[tuple[np.ndarray, float]]:
    z_lo = station_origin[2] + config.z_band_rel_station[0]
    z_hi = station_origin[2] + config.z_band_rel_station[1]
    vert_mask = (xyz[:, 2] >= z_lo) & (xyz[:, 2] <= z_hi) & (np.abs(normals[:, 2]) <= 0.25)
    cand_xy = xyz[vert_mask, :2].astype(np.float64)
    if len(cand_xy) < config.ransac_min_inliers:
        return []

    rng = np.random.default_rng(config.rng_seed)
    remaining = np.ones(len(cand_xy), dtype=bool)
    planes: list[tuple[np.ndarray, float]] = []

    for _ in range(config.max_planes):
        active_idx = np.flatnonzero(remaining)
        if active_idx.size < config.ransac_min_inliers:
            break
        pts = cand_xy[active_idx]
        n_active = len(pts)

        p_a = rng.integers(0, n_active, size=config.ransac_iterations)
        p_b = rng.integers(0, n_active, size=config.ransac_iterations)
        diff = pts[p_b] - pts[p_a]
        seg_len = np.linalg.norm(diff, axis=1)
        valid_pairs = seg_len > 0.25
        if not np.any(valid_pairs):
            break

        p_a = p_a[valid_pairs]
        diff = diff[valid_pairs] / seg_len[valid_pairs, None]
        # 2D line normal perpendicular to segment direction.
        cand_n = np.column_stack((-diff[:, 1], diff[:, 0]))
        cand_d = -np.sum(cand_n * pts[p_a], axis=1)

        best_count = 0
        best_n2: np.ndarray | None = None
        best_d2 = 0.0
        for idx_i in range(len(cand_n)):
            dist = np.abs(pts @ cand_n[idx_i] + cand_d[idx_i])
            count = int(np.sum(dist <= config.ransac_inlier_m))
            if count > best_count:
                best_count = count
                best_n2 = cand_n[idx_i]
                best_d2 = float(cand_d[idx_i])

        if best_n2 is None or best_count < config.ransac_min_inliers:
            break

        inlier_mask = np.abs(pts @ best_n2 + best_d2) <= config.ransac_inlier_m
        inlier_pts = pts[inlier_mask]
        centroid = inlier_pts.mean(axis=0)
        centered = inlier_pts - centroid
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        n2 = vt[-1]
        n2 = n2 / max(float(np.linalg.norm(n2)), 1e-12)
        d_val = -float(np.dot(n2, centroid))

        normal_3d = np.array([n2[0], n2[1], 0.0], dtype=np.float64)
        if float(np.dot(normal_3d, station_origin) + d_val) < 0.0:
            normal_3d = -normal_3d
            d_val = -d_val

        planes.append((normal_3d, d_val))

        # Remove inliers within slightly wider band to avoid extracting the same wall twice.
        strip_mask = np.abs(pts @ normal_3d[:2] + d_val) <= (config.ransac_inlier_m * 1.5)
        remaining[active_idx[strip_mask]] = False

    return planes


def _plane_basis(normal: np.ndarray, d: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    v_axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    u_axis = np.cross(v_axis, normal)
    u_norm = float(np.linalg.norm(u_axis))
    if u_norm < 1e-9:
        u_axis = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        u_axis = u_axis / u_norm
    origin_on_plane = -d * normal
    return u_axis, v_axis, origin_on_plane


def _householder_reflect_points(pts: np.ndarray, normal: np.ndarray, d: float) -> np.ndarray:
    signed_dist = pts @ normal + d
    return pts - 2.0 * signed_dist[:, None] * normal[None, :]


def _householder_reflect_normals(normals: np.ndarray, plane_normal: np.ndarray) -> np.ndarray:
    dots = normals @ plane_normal
    return normals - 2.0 * dots[:, None] * plane_normal[None, :]


def _project_rays_to_plane(
    pts: np.ndarray,
    origin: np.ndarray,
    normal: np.ndarray,
    d: float,
    u_axis: np.ndarray,
    v_axis: np.ndarray,
    origin_on_plane: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    dirs = pts - origin[None, :]
    denom = dirs @ normal
    valid = denom < -1e-6
    numer = -(float(np.dot(normal, origin)) + d)
    t = np.zeros(len(pts), dtype=np.float64)
    t[valid] = numer / denom[valid]
    valid &= (t > 0.0) & (t < 1.0)
    hit = origin[None, :] + t[:, None] * dirs
    rel = hit - origin_on_plane[None, :]
    u_coord = rel @ u_axis
    v_coord = rel @ v_axis
    return u_coord, v_coord, valid


class StreamingReflectionFilter:
    """Single-station Pass-1 reflection detector and Pass-2 virtual-point masker."""

    def __init__(
        self,
        station_origin: np.ndarray,
        config: ReflectionConfig | None = None,
        mirror_seeds: Sequence[MirrorSeed] | None = None,
        station_id: int = 0,
    ) -> None:
        origin_arr = np.asarray(station_origin, dtype=np.float64).reshape(3)
        self.station_origin = origin_arr.copy()
        self.config = config if config is not None else ReflectionConfig()
        self.station_id = station_id
        self.mirror_seeds: tuple[MirrorSeed, ...] = (
            tuple(mirror_seeds) if mirror_seeds is not None else ()
        )
        self._voxel_keys: np.ndarray | None = None
        self._voxel_xyz: np.ndarray | None = None
        self._apertures: tuple[MirrorAperture, ...] = ()
        self._pass2_front_trees: list[cKDTree] = []
        self._pass2_front_normals: list[np.ndarray] = []
        self._virtual_counts: list[int] = []
        self._total_input_points = 0
        self._warnings: list[PreprocessWarning] = []

    @property
    def apertures(self) -> tuple[MirrorAperture, ...]:
        return self._apertures

    @property
    def total_input_points(self) -> int:
        return self._total_input_points

    @property
    def total_virtual_points_removed(self) -> int:
        return sum(self._virtual_counts)

    @property
    def warnings(self) -> tuple[PreprocessWarning, ...]:
        return tuple(self._warnings)

    def accumulate_chunk(self, chunk: PointChunk) -> None:
        """Accumulate station points into a capped 3 cm voxel set for Pass-1 plane scoring."""
        n_pts = len(chunk.xyz)
        if n_pts == 0:
            return
        self._total_input_points += n_pts

        ijk = np.floor(chunk.xyz / self.config.voxel_m).astype(np.int64)
        keys = pack_voxel_keys_int64(ijk)
        order = np.argsort(keys, kind="quicksort")
        s_keys = keys[order]
        first_mask = np.empty(n_pts, dtype=bool)
        first_mask[0] = True
        first_mask[1:] = s_keys[1:] != s_keys[:-1]
        starts = np.flatnonzero(first_mask)
        u_keys = s_keys[starts]
        u_xyz = chunk.xyz[order[starts]].astype(np.float32)

        if self._voxel_keys is None or self._voxel_xyz is None:
            self._voxel_keys = u_keys
            self._voxel_xyz = u_xyz
        else:
            all_keys = np.concatenate((self._voxel_keys, u_keys))
            all_xyz = np.concatenate((self._voxel_xyz, u_xyz), axis=0)
            m_order = np.argsort(all_keys, kind="quicksort")
            ms_keys = all_keys[m_order]
            m_first = np.empty(len(ms_keys), dtype=bool)
            m_first[0] = True
            m_first[1:] = ms_keys[1:] != ms_keys[:-1]
            m_starts = np.flatnonzero(m_first)
            self._voxel_keys = ms_keys[m_starts]
            self._voxel_xyz = all_xyz[m_order[m_starts]]

        if len(self._voxel_keys) > self.config.max_station_voxels:
            stride = max(2, len(self._voxel_keys) // self.config.max_station_voxels + 1)
            self._voxel_keys = self._voxel_keys[::stride]
            self._voxel_xyz = self._voxel_xyz[::stride]

    def _fit_seeded_plane(
        self,
        seed: MirrorSeed,
        xyz: np.ndarray,
        ransac_planes: list[tuple[np.ndarray, float]],
    ) -> tuple[np.ndarray, float, tuple[float, float], tuple[float, float]] | None:
        rays = np.asarray(seed.boundary_rays_world, dtype=np.float64)
        if rays.ndim != 2 or rays.shape[1] != 3 or len(rays) < 3:
            return None
        ray_norms = np.linalg.norm(rays, axis=1)
        valid_rays = ray_norms > 1e-6
        if int(valid_rays.sum()) < 3:
            return None
        rays = rays[valid_rays] / ray_norms[valid_rays, None]
        cam = np.asarray(seed.camera_origin_world, dtype=np.float64).reshape(3)

        # Intersect boundary rays with nearby station voxels to estimate the plane.
        rel_pts = xyz.astype(np.float64) - cam[None, :]
        hit_pts: list[np.ndarray] = []
        for ray in rays:
            proj = rel_pts @ ray
            in_front = proj > 0.25
            if not np.any(in_front):
                continue
            cand = rel_pts[in_front]
            t_cand = proj[in_front]
            perp_sq = np.sum((cand - t_cand[:, None] * ray[None, :]) ** 2, axis=1)
            near = perp_sq <= 0.08 * 0.08
            if np.any(near):
                t_hit = float(np.percentile(t_cand[near], 25.0))
                hit_pts.append(cam + t_hit * ray)

        best_plane: tuple[np.ndarray, float] | None = None
        if len(hit_pts) >= 3:
            hits_arr = np.asarray(hit_pts, dtype=np.float64)
            centroid_xy = hits_arr[:, :2].mean(axis=0)
            _, _, vt = np.linalg.svd(hits_arr[:, :2] - centroid_xy, full_matrices=False)
            n2 = vt[-1]
            n2 = n2 / max(float(np.linalg.norm(n2)), 1e-12)
            d_fit = -float(np.dot(n2, centroid_xy))
            n_fit = np.array([n2[0], n2[1], 0.0], dtype=np.float64)
            if float(np.dot(n_fit, self.station_origin) + d_fit) < 0.0:
                n_fit = -n_fit
                d_fit = -d_fit
            best_plane = (n_fit, d_fit)

            # Snap to nearest RANSAC wall plane within seed_plane_snap_m if aligned.
            for r_n, r_d in ransac_planes:
                if abs(float(np.dot(r_n, n_fit))) >= 0.95:
                    mean_dist = float(np.mean(np.abs(hits_arr @ r_n + r_d)))
                    if mean_dist <= self.config.seed_plane_snap_m:
                        best_plane = (r_n, r_d)
                        break
        elif ransac_planes:
            # Fallback: pick RANSAC plane intersected in front by all boundary rays.
            for r_n, r_d in ransac_planes:
                denom = rays @ r_n
                if np.all(denom < -1e-3):
                    t_vals = -(float(np.dot(r_n, cam)) + r_d) / denom
                    if np.all(t_vals > 0.25):
                        best_plane = (r_n, r_d)
                        break

        if best_plane is None:
            return None

        p_n, p_d = best_plane
        u_axis, v_axis, origin_on_plane = _plane_basis(p_n, p_d)
        denom = rays @ p_n
        if not np.all(denom < -1e-4):
            return None
        t_vals = -(float(np.dot(p_n, cam)) + p_d) / denom
        if np.any(t_vals <= 0.1):
            return None
        plane_hits = cam[None, :] + t_vals[:, None] * rays
        rel = plane_hits - origin_on_plane[None, :]
        u_vals = rel @ u_axis
        v_vals = rel @ v_axis
        return (
            p_n,
            p_d,
            (float(u_vals.min()), float(u_vals.max())),
            (float(v_vals.min()), float(v_vals.max())),
        )

    def _score_plane_behind_voxels(
        self,
        xyz_ns: np.ndarray,
        normals_ns: np.ndarray,
        normal: np.ndarray,
        d: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        signed = xyz_ns @ normal + d
        front_mask = signed > self.config.front_plane_margin_m
        behind_mask = signed < -self.config.behind_plane_margin_m
        if int(front_mask.sum()) < 30 or int(behind_mask.sum()) < self.config.aperture_min_points:
            empty_idx = np.empty(0, dtype=np.int64)
            empty_bool = np.empty(0, dtype=bool)
            return (
                empty_idx,
                empty_bool,
                np.empty(0, dtype=np.float64),
                np.empty(0, dtype=np.float64),
            )

        front_xyz = xyz_ns[front_mask]
        front_n = normals_ns[front_mask]
        front_tree = cKDTree(front_xyz, compact_nodes=True, balanced_tree=False)

        behind_idx = np.flatnonzero(behind_mask)
        behind_xyz = xyz_ns[behind_idx]
        behind_n = normals_ns[behind_idx]

        refl_xyz = _householder_reflect_points(behind_xyz, normal, d)
        refl_n = _householder_reflect_normals(behind_n, normal)

        dists, nn_idx = front_tree.query(
            refl_xyz,
            k=1,
            distance_upper_bound=self.config.pass1_match_radius_m,
            workers=self.config.kdtree_workers,
        )
        valid_nn = nn_idx < len(front_xyz)
        safe_nn = np.where(valid_nn, nn_idx, 0)
        cos_n = np.abs(np.sum(refl_n * front_n[safe_nn], axis=1))
        inv_2s2 = 0.5 / (self.config.pass1_sigma_m * self.config.pass1_sigma_m)
        scores = np.where(
            valid_nn & (cos_n >= self.config.normal_cos_min),
            np.exp(-(dists * dists) * inv_2s2),
            0.0,
        )
        matched = scores >= self.config.score_threshold

        u_axis, v_axis, origin_on_plane = _plane_basis(normal, d)
        u_coord, v_coord, ray_ok = _project_rays_to_plane(
            behind_xyz, self.station_origin, normal, d, u_axis, v_axis, origin_on_plane
        )
        return behind_idx[ray_ok], matched[ray_ok], u_coord[ray_ok], v_coord[ray_ok]

    def finalize_planes(self) -> tuple[MirrorAperture, ...]:
        """Run Pass-1 reflection detection and prepare Pass-2 trees if any mirror is confirmed."""
        if self._voxel_xyz is None or len(self._voxel_xyz) < 100:
            self._apertures = ()
            return self._apertures

        xyz_all = self._voxel_xyz.astype(np.float64)
        all_tree = cKDTree(self._voxel_xyz, compact_nodes=True, balanced_tree=False)
        normals_all = _fast_station_normals(
            all_tree, self._voxel_xyz, workers=self.config.kdtree_workers
        ).astype(np.float64)

        z_p2 = float(np.percentile(xyz_all[:, 2], 2.0))
        z_p98 = float(np.percentile(xyz_all[:, 2], 98.0))
        non_slab = (
            (np.abs(normals_all[:, 2]) < self.config.slab_nz_min)
            & (xyz_all[:, 2] > z_p2 + self.config.slab_z_margin_m)
            & (xyz_all[:, 2] < z_p98 - self.config.slab_z_margin_m)
        )
        if int(non_slab.sum()) < 100:
            self._apertures = ()
            return self._apertures

        xyz_ns = xyz_all[non_slab]
        normals_ns = normals_all[non_slab]
        planes = _extract_vertical_planes(xyz_ns, normals_ns, self.station_origin, self.config)

        confirmed: list[MirrorAperture] = []
        structure_8 = np.ones((3, 3), dtype=int)

        for plane_n, plane_d in planes:
            u_axis, v_axis, origin_on_plane = _plane_basis(plane_n, plane_d)
            wall_inliers = (
                np.abs(xyz_ns @ plane_n + plane_d) <= self.config.ransac_inlier_m * 2.0
            ) & (np.abs(normals_ns @ plane_n) >= 0.85)
            if int(wall_inliers.sum()) < self.config.ransac_min_inliers:
                continue
            rel_wall = xyz_ns[wall_inliers] - origin_on_plane[None, :]
            wall_u = rel_wall @ u_axis
            wall_v = rel_wall @ v_axis
            wall_u_lo = float(wall_u.min()) - 0.15
            wall_u_hi = float(wall_u.max()) + 0.15
            wall_v_lo = float(wall_v.min()) - 0.15
            wall_v_hi = float(wall_v.max()) + 0.15

            best_d = plane_d
            best_matched_total = -1
            best_eval: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
            for delta in self.config.offset_sweep_m:
                d_try = plane_d + delta
                b_idx, matched, u_c, v_c = self._score_plane_behind_voxels(
                    xyz_ns, normals_ns, plane_n, d_try
                )
                in_wall = (
                    (u_c >= wall_u_lo)
                    & (u_c <= wall_u_hi)
                    & (v_c >= wall_v_lo)
                    & (v_c <= wall_v_hi)
                )
                if not np.any(in_wall):
                    continue
                b_idx = b_idx[in_wall]
                matched = matched[in_wall]
                u_c = u_c[in_wall]
                v_c = v_c[in_wall]
                m_sum = int(matched.sum())
                if m_sum > best_matched_total:
                    best_matched_total = m_sum
                    best_d = d_try
                    best_eval = (b_idx, matched, u_c, v_c)

            if best_eval is None or best_matched_total < self.config.aperture_min_points:
                continue

            _, matched, u_c, v_c = best_eval
            if len(u_c) < self.config.aperture_min_points:
                continue

            cell = self.config.aperture_cell_m
            u0 = float(u_c.min())
            v0 = float(v_c.min())
            iu = np.floor((u_c - u0) / cell).astype(np.int32)
            iv = np.floor((v_c - v0) / cell).astype(np.int32)
            grid_h = int(iv.max()) + 1
            grid_w = int(iu.max()) + 1
            occ = np.zeros((grid_h, grid_w), dtype=bool)
            occ[iv, iu] = True
            labeled, n_comp = ndimage.label(occ, structure=structure_8)
            pt_labels = labeled[iv, iu]

            u_axis, v_axis, origin_on_plane = _plane_basis(plane_n, best_d)
            all_behind = (xyz_all @ plane_n + best_d) < -self.config.behind_plane_margin_m
            if np.any(all_behind):
                u_all_b, v_all_b, ok_all_b = _project_rays_to_plane(
                    xyz_all[all_behind],
                    self.station_origin,
                    plane_n,
                    best_d,
                    u_axis,
                    v_axis,
                    origin_on_plane,
                )
                u_all_b = u_all_b[ok_all_b]
                v_all_b = v_all_b[ok_all_b]
            else:
                u_all_b = np.empty(0, dtype=np.float64)
                v_all_b = np.empty(0, dtype=np.float64)

            for comp_id in range(1, n_comp + 1):
                comp_mask = pt_labels == comp_id
                comp_count = int(comp_mask.sum())
                if comp_count < self.config.aperture_min_points:
                    continue
                comp_ratio = float(np.mean(matched[comp_mask]))
                u_min = float(u_c[comp_mask].min())
                u_max = float(u_c[comp_mask].max())
                v_min = float(v_c[comp_mask].min())
                v_max = float(v_c[comp_mask].max())
                if (u_max - u_min) < self.config.min_aperture_span_m or (
                    v_max - v_min
                ) < self.config.min_aperture_span_m:
                    continue

                # Floor-touching symmetric corridor guard using full behind-plane rays.
                in_u_strip = (u_all_b >= u_min) & (u_all_b <= u_max)
                v_floor_min = float(v_all_b[in_u_strip].min()) if np.any(in_u_strip) else v_min
                touches_floor = min(v_min, v_floor_min) <= (z_p2 + self.config.floor_touch_margin_m)
                req_ratio = (
                    self.config.floor_touch_match_ratio
                    if touches_floor
                    else self.config.elevated_match_ratio
                )
                if comp_ratio >= req_ratio:
                    confirmed.append(
                        MirrorAperture(
                            station_id=self.station_id,
                            normal=plane_n.copy(),
                            d=float(best_d),
                            u_axis=u_axis.copy(),
                            v_axis=v_axis.copy(),
                            origin_on_plane=origin_on_plane.copy(),
                            u_bounds=(
                                u_min - self.config.aperture_pad_m,
                                u_max + self.config.aperture_pad_m,
                            ),
                            v_bounds=(
                                v_min - self.config.aperture_pad_m,
                                v_max + self.config.aperture_pad_m,
                            ),
                            match_ratio=comp_ratio,
                            touches_floor=touches_floor,
                            panorama_seeded=False,
                            virtual_point_count=0,
                        )
                    )

        # Evaluate optional calibrated panorama mirror seeds with lowered confirmation threshold.
        for seed in self.mirror_seeds:
            if seed.station_id is not None and seed.station_id != self.station_id:
                continue
            fitted = self._fit_seeded_plane(seed, xyz_all, planes)
            if fitted is None:
                continue
            s_n, s_d, u_rng, v_rng = fitted
            _, matched, u_c, v_c = self._score_plane_behind_voxels(xyz_ns, normals_ns, s_n, s_d)
            in_box = (
                (u_c >= u_rng[0] - self.config.aperture_pad_m)
                & (u_c <= u_rng[1] + self.config.aperture_pad_m)
                & (v_c >= v_rng[0] - self.config.aperture_pad_m)
                & (v_c <= v_rng[1] + self.config.aperture_pad_m)
            )
            if int(in_box.sum()) < max(10, self.config.aperture_min_points // 2):
                continue
            seed_ratio = float(np.mean(matched[in_box]))
            if seed_ratio < self.config.seeded_match_ratio:
                continue
            u_axis, v_axis, origin_on_plane = _plane_basis(s_n, s_d)
            touches_floor = v_rng[0] <= (z_p2 + self.config.floor_touch_margin_m)
            confirmed.append(
                MirrorAperture(
                    station_id=self.station_id,
                    normal=s_n.copy(),
                    d=float(s_d),
                    u_axis=u_axis.copy(),
                    v_axis=v_axis.copy(),
                    origin_on_plane=origin_on_plane.copy(),
                    u_bounds=(
                        u_rng[0] - self.config.aperture_pad_m,
                        u_rng[1] + self.config.aperture_pad_m,
                    ),
                    v_bounds=(
                        v_rng[0] - self.config.aperture_pad_m,
                        v_rng[1] + self.config.aperture_pad_m,
                    ),
                    match_ratio=seed_ratio,
                    touches_floor=touches_floor,
                    panorama_seeded=True,
                    virtual_point_count=0,
                )
            )

        self._apertures = tuple(confirmed)
        self._virtual_counts = [0] * len(self._apertures)
        self._pass2_front_trees = []
        self._pass2_front_normals = []

        # Build Pass-2 full front-side trees (including floor/ceiling slabs) only when needed.
        if self._apertures:
            for ap in self._apertures:
                front_full = (xyz_all @ ap.normal + ap.d) > self.config.front_plane_margin_m
                if np.any(front_full):
                    self._pass2_front_trees.append(
                        cKDTree(xyz_all[front_full], compact_nodes=True, balanced_tree=False)
                    )
                    self._pass2_front_normals.append(normals_all[front_full])
                else:
                    self._pass2_front_trees.append(cKDTree(np.zeros((1, 3), dtype=np.float64)))
                    self._pass2_front_normals.append(np.array([[0.0, 0.0, 1.0]], dtype=np.float64))

        # Release Pass-1 station voxel buffer once Pass-2 trees (if any) are built.
        self._voxel_keys = None
        self._voxel_xyz = None
        return self._apertures

    def filter_chunk(self, chunk: PointChunk) -> np.ndarray:
        """Return boolean mask of virtual reflected points in chunk during Pass 2."""
        n_pts = len(chunk.xyz)
        virtual_mask = np.zeros(n_pts, dtype=bool)
        if n_pts == 0 or not self._apertures:
            return virtual_mask

        pts = chunk.xyz
        has_chunk_normals = chunk.normals is not None

        for ap_idx, ap in enumerate(self._apertures):
            signed = pts @ ap.normal + ap.d
            behind = signed < -self.config.front_plane_margin_m
            if not np.any(behind):
                continue
            behind_idx = np.flatnonzero(behind)
            b_pts = pts[behind_idx]

            u_c, v_c, ray_ok = _project_rays_to_plane(
                b_pts,
                self.station_origin,
                ap.normal,
                ap.d,
                ap.u_axis,
                ap.v_axis,
                ap.origin_on_plane,
            )
            in_ap = (
                ray_ok
                & (u_c >= ap.u_bounds[0])
                & (u_c <= ap.u_bounds[1])
                & (v_c >= ap.v_bounds[0])
                & (v_c <= ap.v_bounds[1])
            )
            if not np.any(in_ap):
                continue

            cand_idx = behind_idx[in_ap]
            refl_pts = _householder_reflect_points(pts[cand_idx], ap.normal, ap.d)
            front_tree = self._pass2_front_trees[ap_idx]
            front_n = self._pass2_front_normals[ap_idx]

            _, nn_idx = front_tree.query(
                refl_pts,
                k=1,
                distance_upper_bound=self.config.pass2_match_radius_m,
                workers=self.config.kdtree_workers,
            )
            matched = nn_idx < len(front_n)
            if has_chunk_normals and np.any(matched) and chunk.normals is not None:
                m_pos = np.flatnonzero(matched)
                c_n = chunk.normals[cand_idx[m_pos]].astype(np.float64)
                c_norms = np.linalg.norm(c_n, axis=1)
                valid_cn = c_norms > 1e-6
                if np.any(valid_cn):
                    c_unit = np.zeros_like(c_n)
                    c_unit[valid_cn] = c_n[valid_cn] / c_norms[valid_cn, None]
                    r_n = _householder_reflect_normals(c_unit, ap.normal)
                    cos_n = np.abs(np.sum(r_n * front_n[nn_idx[m_pos]], axis=1))
                    bad_n = valid_cn & (cos_n < self.config.normal_cos_min)
                    matched[m_pos[bad_n]] = False

            if np.any(matched):
                hit_indices = cand_idx[matched]
                newly_marked = int(np.sum(~virtual_mask[hit_indices]))
                virtual_mask[hit_indices] = True
                self._virtual_counts[ap_idx] += newly_marked

        return virtual_mask

    def filter_real_points(self, chunk: PointChunk) -> PointChunk:
        """Detach retained rows from reusable reader buffers. True means reflected."""
        virtual = self.filter_chunk(chunk)
        if virtual.dtype != np.bool_ or virtual.shape != (len(chunk.xyz),):
            raise ValueError("Expected one boolean virtual flag per point")
        keep = ~virtual
        return replace(
            chunk,
            xyz=chunk.xyz[keep],
            normals=None if chunk.normals is None else chunk.normals[keep],
            rgb=None if chunk.rgb is None else chunk.rgb[keep],
            intensity=None if chunk.intensity is None else chunk.intensity[keep],
            row_col=None if chunk.row_col is None else chunk.row_col[keep],
        )

    def finalized_apertures(self) -> tuple[MirrorAperture, ...]:
        """Return apertures updated with Pass-2 virtual_point_count totals."""
        return tuple(
            MirrorAperture(
                station_id=ap.station_id,
                normal=ap.normal.copy(),
                d=ap.d,
                u_axis=ap.u_axis.copy(),
                v_axis=ap.v_axis.copy(),
                origin_on_plane=ap.origin_on_plane.copy(),
                u_bounds=ap.u_bounds,
                v_bounds=ap.v_bounds,
                match_ratio=ap.match_ratio,
                touches_floor=ap.touches_floor,
                panorama_seeded=ap.panorama_seeded,
                virtual_point_count=self._virtual_counts[idx],
            )
            for idx, ap in enumerate(self._apertures)
        )


def run_reflection_gate(
    e57_stream: E57Stream,
    config: ReflectionConfig | None = None,
    mirror_seeds: Sequence[MirrorSeed] | None = None,
) -> tuple[ReflectionReport, dict[int, StreamingReflectionFilter]]:
    """Run topology-gated Pass-1 reflection detection across structured stations."""
    cfg = config if config is not None else ReflectionConfig()
    if not cfg.enabled:
        return (
            ReflectionReport(
                schema_version="1.0",
                executed=False,
                skipped_reason="DISABLED_BY_CONFIG",
                stations_evaluated=0,
                stations_pass2_run=0,
                stations_pass2_skipped=0,
                total_input_points=0,
                total_virtual_points_removed=0,
                apertures=(),
                warnings=(),
            ),
            {},
        )

    manifest = e57_stream.manifest
    if manifest.scan_topology not in (
        ScanTopology.STRUCTURED_MULTISTATION,
        ScanTopology.SINGLE_STRUCTURED_STATION,
    ):
        return (
            ReflectionReport(
                schema_version="1.0",
                executed=False,
                skipped_reason="TOPOLOGY_UNSTRUCTURED",
                stations_evaluated=0,
                stations_pass2_run=0,
                stations_pass2_skipped=0,
                total_input_points=0,
                total_virtual_points_removed=0,
                apertures=(),
                warnings=(),
            ),
            {},
        )

    active_filters: dict[int, StreamingReflectionFilter] = {}
    all_apertures: list[MirrorAperture] = []
    all_warnings: list[PreprocessWarning] = []
    stations_evaluated = 0
    stations_pass2_run = 0
    stations_pass2_skipped = 0
    total_input_points = 0

    for station in manifest.stations:
        if station.optical_origin is None or station.point_count == 0:
            continue
        stations_evaluated += 1
        stn_filter = StreamingReflectionFilter(
            station.optical_origin,
            config=cfg,
            mirror_seeds=mirror_seeds,
            station_id=station.station_id,
        )
        for chunk in e57_stream.iter_station_chunks(station.station_id, reuse_buffers=True):
            stn_filter.accumulate_chunk(chunk)
        total_input_points += stn_filter.total_input_points
        apertures = stn_filter.finalize_planes()
        all_warnings.extend(stn_filter.warnings)
        if apertures:
            stations_pass2_run += 1
            active_filters[station.station_id] = stn_filter
            all_apertures.extend(apertures)
        else:
            stations_pass2_skipped += 1

    report = ReflectionReport(
        schema_version="1.0",
        executed=True,
        skipped_reason=None,
        stations_evaluated=stations_evaluated,
        stations_pass2_run=stations_pass2_run,
        stations_pass2_skipped=stations_pass2_skipped,
        total_input_points=total_input_points,
        total_virtual_points_removed=0,
        apertures=tuple(all_apertures),
        warnings=tuple(all_warnings),
    )
    return report, active_filters
