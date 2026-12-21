from __future__ import annotations

import os
import time
import tracemalloc
from pathlib import Path

import numpy as np
import pytest

from laserscanverter.contracts import (
    CoordinateFrameSpec,
    EmptyPointCloudError,
    FileProvenance,
    IngestManifest,
    MirrorSeed,
    NormalSource,
    PointChunk,
    ScanTopology,
    StationRecord,
    VoxelFlags,
)
from laserscanverter.ingest import E57Stream
from laserscanverter.preprocess import (
    LevelIsolationConfig,
    ReflectionConfig,
    StreamingReflectionFilter,
    StreamingVoxelCore,
    VoxelCoreConfig,
    interior_voxel_mask,
    isolate_levels,
    pack_voxel_keys_int64,
    pack_voxel_keys_void24,
    query_level_heights,
    query_voxel_flags,
    run_reflection_gate,
    unpack_voxel_keys_int64,
)


def _make_manifest(
    topology: ScanTopology = ScanTopology.UNIFIED_MERGED,
    *,
    has_normals: bool = False,
    normals_semantic: str = "none",
    optical_origin: np.ndarray | None = None,
    camera_centers: tuple[tuple[float, float, float], ...] = (),
    tilt_deg: float = 0.0,
) -> IngestManifest:
    station = StationRecord(
        station_id=0,
        guid=None,
        name="synthetic",
        point_count=100_000,
        R_world=np.eye(3, dtype=np.float64),
        t_world=np.zeros(3, dtype=np.float64),
        optical_origin=None if optical_origin is None else optical_origin.astype(np.float64),
        tilt_deg=tilt_deg,
        angular_step_rad=None,
        angular_step_source=None,
        coord_encoding="cartesian",
        has_normals=has_normals,
        normals_semantic=normals_semantic,
        has_intensity=False,
        intensity_limits=None,
        has_rgb=False,
        color_limits=None,
        has_row_col=False,
        grid_shape=None,
        header_bounds_local=None,
    )
    return IngestManifest(
        path="<synthetic>",
        file_size_bytes=0,
        scan_topology=topology,
        provenance=FileProvenance(
            vendor="synthetic",
            software_version=None,
            sensor_model=None,
            e57_version=(1, 0),
            extensions={},
        ),
        coord_frame=CoordinateFrameSpec(local_origin_shift=(0.0, 0.0, 0.0)),
        total_points=100_000,
        stations=(station,),
        panoramas=(),
        warnings=(),
        camera_station_centers=camera_centers,
    )


def _sample_plane_grid(
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    z_range: tuple[float, float],
    step: float,
    rng: np.random.Generator,
    noise_m: float = 0.002,
) -> np.ndarray:
    xs = (
        np.arange(x_range[0], x_range[1] + 1e-9, step)
        if x_range[1] > x_range[0]
        else np.array([x_range[0]])
    )
    ys = (
        np.arange(y_range[0], y_range[1] + 1e-9, step)
        if y_range[1] > y_range[0]
        else np.array([y_range[0]])
    )
    zs = (
        np.arange(z_range[0], z_range[1] + 1e-9, step)
        if z_range[1] > z_range[0]
        else np.array([z_range[0]])
    )
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    pts = np.column_stack((gx.ravel(), gy.ravel(), gz.ravel())).astype(np.float64)
    if noise_m > 0.0:
        pts += rng.normal(0.0, noise_m, size=pts.shape)
    return pts


def _require_real_e57(filename: str) -> Path:
    base_dir = os.environ.get("LASERSCANVERTER_REAL_E57_DIR")
    if not base_dir:
        pytest.skip("Set LASERSCANVERTER_REAL_E57_DIR to run real-scan Tier 2 verification")
    candidate = Path(base_dir) / filename
    if not candidate.is_file():
        pytest.skip(f"Real E57 scan not found at {candidate}")
    return candidate


def test_t2_u1_voxel_key_packing_and_streaming_invariance() -> None:
    rng = np.random.default_rng(42)
    ijk = rng.integers(-50_000, 50_001, size=(100_000, 3), dtype=np.int64)
    packed = pack_voxel_keys_int64(ijk)
    unpacked = unpack_voxel_keys_int64(packed)
    assert np.array_equal(ijk, unpacked)

    # Bit-exact equivalence between int64 and void24 unique sets.
    void_keys = pack_voxel_keys_void24(ijk)
    assert len(np.unique(packed)) == len(np.unique(void_keys))

    # Streaming order invariance across chunk splits.
    pts = rng.uniform(-5.0, 5.0, size=(120_000, 3))
    manifest = _make_manifest()
    core_fwd = StreamingVoxelCore(voxel_m=0.03)
    for start in range(0, len(pts), 40_000):
        core_fwd.accumulate_chunk(
            PointChunk(station_id=0, chunk_index=start, xyz=pts[start : start + 40_000])
        )
    vf_fwd = core_fwd.finalize(manifest)

    perm = rng.permutation(len(pts))
    core_rev = StreamingVoxelCore(voxel_m=0.03)
    for start in range(0, len(pts), 30_000):
        idx = perm[start : start + 30_000]
        core_rev.accumulate_chunk(PointChunk(station_id=0, chunk_index=start, xyz=pts[idx]))
    vf_rev = core_rev.finalize(manifest)

    assert np.array_equal(vf_fwd.packed_keys, vf_rev.packed_keys)
    assert np.array_equal(vf_fwd.counts, vf_rev.counts)
    assert float(np.max(np.abs(vf_fwd.xyz - vf_rev.xyz))) < 1e-4

    # query_voxel_flags returns IS_NON_VIRTUAL for existing points and 0 for distant points.
    found = query_voxel_flags(vf_fwd, pts[:200])
    assert np.all((found & int(VoxelFlags.IS_NON_VIRTUAL)) != 0)
    outside = query_voxel_flags(vf_fwd, np.array([[999.0, 999.0, 999.0]]))
    assert int(outside[0]) == 0

    # Range fallback to void24 when coordinate index exceeds +/- 2^20.
    far_pts = np.array([[40_000.0, 0.0, 0.0], [40_000.01, 0.0, 0.0], [40_000.05, 0.0, 0.0]])
    core_far = StreamingVoxelCore(voxel_m=0.03)
    core_far.accumulate_chunk(PointChunk(station_id=0, chunk_index=0, xyz=far_pts))
    vf_far = core_far.finalize(manifest)
    assert vf_far.key_encoding == "void24_fallback"
    assert any(w.code == "VOXEL_KEY_RANGE_FALLBACK" for w in vf_far.warnings)
    assert np.all((query_voxel_flags(vf_far, far_pts) & int(VoxelFlags.IS_NON_VIRTUAL)) != 0)

    # Empty cloud raises EmptyPointCloudError.
    empty_core = StreamingVoxelCore(voxel_m=0.03)
    empty_core.accumulate_chunk(
        PointChunk(station_id=0, chunk_index=0, xyz=np.empty((0, 3), dtype=np.float64))
    )
    with pytest.raises(EmptyPointCloudError):
        empty_core.finalize(manifest)


def test_t2_u2_thin_partitions_and_clutter_rejection() -> None:
    rng = np.random.default_rng(7)
    step = 0.025
    parts: list[np.ndarray] = []
    labels: list[str] = []

    def add_group(pts: np.ndarray, tag: str) -> None:
        parts.append(pts)
        labels.extend([tag] * len(pts))

    # 8 cm, 10 cm, 12 cm double-sided partitions (two parallel faces along Y).
    for offset_x, thickness, tag in (
        (0.0, 0.08, "wall_8cm"),
        (4.0, 0.10, "wall_10cm"),
        (8.0, 0.12, "wall_12cm"),
    ):
        face_a = _sample_plane_grid(
            (offset_x, offset_x + 2.0), (0.0, 0.0), (0.0, 2.2), step, rng, noise_m=0.0015
        )
        face_b = _sample_plane_grid(
            (offset_x, offset_x + 2.0),
            (thickness, thickness),
            (0.0, 2.2),
            step,
            rng,
            noise_m=0.0015,
        )
        add_group(np.vstack((face_a, face_b)), tag)

    # L-corner junction at x=12..14, y=0 and x=12, y=0..2.
    corner_a = _sample_plane_grid((12.0, 14.0), (0.0, 0.0), (0.0, 2.2), step, rng, noise_m=0.0015)
    corner_b = _sample_plane_grid((12.0, 12.0), (0.0, 2.0), (0.0, 2.2), step, rng, noise_m=0.0015)
    add_group(np.vstack((corner_a, corner_b)), "corner_lt")

    # Volumetric bush clutter (dense 3D cloud in a 1 m cube).
    bush = rng.uniform([16.0, 0.0, 0.2], [17.0, 1.0, 1.4], size=(12_000, 3))
    add_group(bush, "vol_clutter")

    # Sinusoidal pleated curtain (amplitude 5 cm, wavelength 11 cm, cloth scatter 6 mm).
    xs_c = np.arange(19.0, 21.0, step)
    zs_c = np.arange(0.0, 2.2, step)
    gx, gz = np.meshgrid(xs_c, zs_c, indexing="ij")
    gy = 0.05 * np.sin(2.0 * np.pi * (gx - 19.0) / 0.11)
    curtain = np.column_stack((gx.ravel(), gy.ravel(), gz.ravel()))
    curtain += rng.normal(0.0, 0.006, size=curtain.shape)
    add_group(curtain, "curtain")

    all_pts = np.vstack(parts)
    core = StreamingVoxelCore(voxel_m=0.03)
    core.accumulate_chunk(PointChunk(station_id=0, chunk_index=0, xyz=all_pts))
    vf = core.finalize(_make_manifest())

    is_planar = (vf.flags & int(VoxelFlags.IS_PLANAR)) != 0
    vx = vf.xyz[:, 0]
    vz = vf.xyz[:, 2]

    # Measure interior-of-panel recall (excluding 10 cm outer edges with truncated support).
    for x0, tag, min_recall in (
        (0.0, "wall_8cm", 0.88),
        (4.0, "wall_10cm", 0.92),
        (8.0, "wall_12cm", 0.92),
    ):
        mask = (vx >= x0 + 0.12) & (vx <= x0 + 1.88) & (vz >= 0.12) & (vz <= 2.08)
        recall = float(np.mean(is_planar[mask]))
        assert recall >= min_recall, f"{tag} recall {recall:.3f} < {min_recall}"
        ny_err = np.degrees(np.arccos(np.clip(np.abs(vf.normals[mask & is_planar, 1]), 0.0, 1.0)))
        assert float(np.median(ny_err)) <= 1.2

    corner_mask = (vx >= 11.95) & (vx <= 13.88) & (vz >= 0.12) & (vz <= 2.08)
    assert float(np.mean(is_planar[corner_mask])) >= 0.90

    bush_mask = (vx >= 15.9) & (vx <= 17.1)
    bush_rej = 1.0 - float(np.mean(is_planar[bush_mask]))
    assert bush_rej >= 0.98, f"vol clutter rejection {bush_rej:.3f} < 0.98"

    curtain_mask = (vx >= 18.9) & (vx <= 21.1)
    curtain_rej = 1.0 - float(np.mean(is_planar[curtain_mask]))
    assert curtain_rej >= 0.82, f"curtain rejection {curtain_rej:.3f} < 0.82"


def test_t2_u3_statistical_normal_audit() -> None:
    rng = np.random.default_rng(11)
    step = 0.03
    floor = _sample_plane_grid((0.0, 4.0), (0.0, 4.0), (0.0, 0.0), step, rng, noise_m=0.002)
    ceil = _sample_plane_grid((0.0, 4.0), (0.0, 4.0), (2.8, 2.8), step, rng, noise_m=0.002)
    wall_y0 = _sample_plane_grid((0.0, 4.0), (0.0, 0.0), (0.0, 2.8), step, rng, noise_m=0.002)
    wall_x0 = _sample_plane_grid((0.0, 0.0), (0.0, 4.0), (0.0, 2.8), step, rng, noise_m=0.002)
    room_pts = np.vstack((floor, ceil, wall_y0, wall_x0))
    true_n = np.vstack(
        (
            np.tile([0.0, 0.0, 1.0], (len(floor), 1)),
            np.tile([0.0, 0.0, -1.0], (len(ceil), 1)),
            np.tile([0.0, 1.0, 0.0], (len(wall_y0), 1)),
            np.tile([1.0, 0.0, 0.0], (len(wall_x0), 1)),
        )
    ).astype(np.float32)

    # Case A: ReCap true surface normals with ~4 deg noise.
    noise_rad = np.radians(4.0)
    noisy_n = true_n + rng.normal(0.0, noise_rad / np.sqrt(2.0), size=true_n.shape).astype(
        np.float32
    )
    noisy_n /= np.linalg.norm(noisy_n, axis=1, keepdims=True)
    core_recap = StreamingVoxelCore(voxel_m=0.03)
    core_recap.accumulate_chunk(
        PointChunk(station_id=0, chunk_index=0, xyz=room_pts, normals=noisy_n)
    )
    vf_recap = core_recap.finalize(_make_manifest(has_normals=True, normals_semantic="surface"))
    assert vf_recap.normal_audit.decision == "VERIFIED_SURFACE"
    assert vf_recap.normal_source is NormalSource.PRECOMPUTED_VERIFIED
    assert vf_recap.normal_audit.median_pca_angle_deg is not None
    assert vf_recap.normal_audit.median_pca_angle_deg <= 8.0
    assert vf_recap.normal_audit.frac_within_15deg is not None
    assert vf_recap.normal_audit.frac_within_15deg >= 0.95
    assert np.any((vf_recap.flags & int(VoxelFlags.IS_PLANAR)) != 0)

    # Case B: Cyclone 3DR 1-station laser scan directions (origin -> point).
    origin = np.array([2.0, 2.0, 1.4], dtype=np.float64)
    ray_1stn = (origin[None, :] - room_pts).astype(np.float32)
    ray_1stn /= np.linalg.norm(ray_1stn, axis=1, keepdims=True)
    core_cyc1 = StreamingVoxelCore(voxel_m=0.03)
    core_cyc1.accumulate_chunk(
        PointChunk(station_id=0, chunk_index=0, xyz=room_pts, normals=ray_1stn)
    )
    vf_cyc1 = core_cyc1.finalize(
        _make_manifest(
            topology=ScanTopology.SINGLE_STRUCTURED_STATION,
            has_normals=True,
            normals_semantic="unknown",
            optical_origin=origin,
        )
    )
    assert vf_cyc1.normal_audit.decision == "REJECTED_SCAN_DIRECTION"
    assert vf_cyc1.normal_source is NormalSource.PCA_BILATERAL_RAY_ORIENTED
    assert any(w.code == "PRECOMPUTED_NORMALS_REJECTED_SCAN_DIR" for w in vf_cyc1.warnings)
    assert vf_cyc1.normal_audit.median_pca_angle_deg is not None
    assert vf_cyc1.normal_audit.median_pca_angle_deg >= 25.0
    assert vf_cyc1.normal_audit.frac_within_15deg is not None
    assert vf_cyc1.normal_audit.frac_within_15deg <= 0.20
    # Verify rejected ray vectors oriented floor (+Z) vs ceiling (-Z).
    floor_vox = (vf_cyc1.xyz[:, 2] < 0.1) & ((vf_cyc1.flags & int(VoxelFlags.IS_HORIZONTAL)) != 0)
    ceil_vox = (vf_cyc1.xyz[:, 2] > 2.7) & ((vf_cyc1.flags & int(VoxelFlags.IS_HORIZONTAL)) != 0)
    assert float(np.median(vf_cyc1.normals[floor_vox, 2])) > 0.9
    assert float(np.median(vf_cyc1.normals[ceil_vox, 2])) < -0.9

    # Case C: Cyclone 3DR 3-station unified ray directions.
    origins_3 = np.array([[1.0, 1.0, 1.4], [3.0, 1.5, 1.4], [2.0, 3.2, 1.4]], dtype=np.float64)
    chosen = origins_3[rng.integers(0, 3, size=len(room_pts))]
    ray_3stn = (chosen - room_pts).astype(np.float32)
    ray_3stn /= np.linalg.norm(ray_3stn, axis=1, keepdims=True)
    core_cyc3 = StreamingVoxelCore(voxel_m=0.03)
    core_cyc3.accumulate_chunk(
        PointChunk(station_id=0, chunk_index=0, xyz=room_pts, normals=ray_3stn)
    )
    vf_cyc3 = core_cyc3.finalize(_make_manifest(has_normals=True, normals_semantic="unknown"))
    assert vf_cyc3.normal_audit.decision == "REJECTED_SCAN_DIRECTION"
    assert vf_cyc3.normal_audit.median_pca_angle_deg is not None
    assert vf_cyc3.normal_audit.median_pca_angle_deg >= 25.0
    assert vf_cyc3.normal_audit.frac_within_15deg is not None
    assert vf_cyc3.normal_audit.frac_within_15deg <= 0.20


def _build_room_shell(
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    z0: float,
    z1: float,
    step: float,
    rng: np.random.Generator,
) -> np.ndarray:
    floor = _sample_plane_grid((x0, x1), (y0, y1), (z0, z0), step, rng, noise_m=0.002)
    ceil = _sample_plane_grid((x0, x1), (y0, y1), (z1, z1), step, rng, noise_m=0.002)
    w_left = _sample_plane_grid((x0, x0), (y0, y1), (z0, z1), step, rng, noise_m=0.002)
    w_right = _sample_plane_grid((x1, x1), (y0, y1), (z0, z1), step, rng, noise_m=0.002)
    w_back = _sample_plane_grid((x0, x1), (y1, y1), (z0, z1), step, rng, noise_m=0.002)
    return np.vstack((floor, ceil, w_left, w_right, w_back))


def test_t2_u4_reflection_aperture_corridor_and_bypass(tmp_path: Path) -> None:
    rng = np.random.default_rng(19)
    step = 0.04
    origin = np.array([2.5, 2.0, 1.4], dtype=np.float64)

    # Experiment 5A: Front room (x in [0, 5], y in [0, 4], z in [0, 2.8]) + wall at y=0
    # hosting a mirror (x in [0.5, 1.7]), doorway (x in [2.3, 3.2]), and window (x in [3.8, 4.7]).
    front_shell = _build_room_shell(0.0, 5.0, 0.0, 4.0, 0.0, 2.8, step, rng)
    # Asymmetric bookshelf in front room so reflected virtual room has distinct geometry.
    shelf = _sample_plane_grid((0.4, 1.8), (3.5, 3.5), (0.4, 2.2), step, rng, noise_m=0.002)
    wall_y0 = _sample_plane_grid((0.0, 5.0), (0.0, 0.0), (0.0, 2.8), step, rng, noise_m=0.002)
    # Cut openings in wall y=0 for doorway & window (mirror glass has sparse/no returns).
    in_door = (wall_y0[:, 0] >= 2.3) & (wall_y0[:, 0] <= 3.2) & (wall_y0[:, 2] <= 2.1)
    in_win = (
        (wall_y0[:, 0] >= 3.8)
        & (wall_y0[:, 0] <= 4.7)
        & (wall_y0[:, 2] >= 0.9)
        & (wall_y0[:, 2] <= 2.1)
    )
    wall_y0 = wall_y0[~(in_door | in_win)]

    # Virtual mirror reflection of front_shell + shelf across y=0 clipped to mirror rays.
    front_all = np.vstack((front_shell, shelf))
    refl_cand = front_all.copy()
    refl_cand[:, 1] *= -1.0
    t_hit = -origin[1] / (refl_cand[:, 1] - origin[1])
    x_hit = origin[0] + t_hit * (refl_cand[:, 0] - origin[0])
    z_hit = origin[2] + t_hit * (refl_cand[:, 2] - origin[2])
    through_mirror = (
        (refl_cand[:, 1] < -0.15)
        & (x_hit >= 0.55)
        & (x_hit <= 1.65)
        & (z_hit >= 0.85)
        & (z_hit <= 2.05)
    )
    virtual_pts = refl_cand[through_mirror]

    # Real adjoining room seen through open doorway (asymmetric back wall at y=-2.5).
    adj_wall = _sample_plane_grid((2.0, 3.6), (-2.5, -2.5), (0.0, 2.8), step, rng, noise_m=0.002)
    adj_side = _sample_plane_grid((2.0, 2.0), (-2.5, -0.3), (0.0, 2.8), step, rng, noise_m=0.002)
    # Real exterior facade seen through window at y=-6.0.
    ext_facade = _sample_plane_grid((3.5, 5.5), (-6.0, -6.0), (0.0, 3.5), step, rng, noise_m=0.002)

    real_pts = np.vstack((front_shell, shelf, wall_y0, adj_wall, adj_side, ext_facade))
    scene_pts = np.vstack((real_pts, virtual_pts))
    is_gt_virtual = np.zeros(len(scene_pts), dtype=bool)
    is_gt_virtual[len(real_pts) :] = True

    rfilter = StreamingReflectionFilter(origin, config=ReflectionConfig(), station_id=0)
    chunk = PointChunk(station_id=0, chunk_index=0, xyz=scene_pts)
    rfilter.accumulate_chunk(chunk)
    apertures = rfilter.finalize_planes()
    assert len(apertures) >= 1

    pred_virtual = rfilter.filter_chunk(chunk)
    tp = int(np.sum(pred_virtual & is_gt_virtual))
    fp = int(np.sum(pred_virtual & (~is_gt_virtual)))
    fn = int(np.sum((~pred_virtual) & is_gt_virtual))
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    assert precision >= 0.98, f"mirror precision {precision:.3f} < 0.98 (fp={fp})"
    assert recall >= 0.80, f"mirror recall {recall:.3f} < 0.80 (fn={fn})"
    assert fp == 0

    # Experiment 5B: Symmetric corridor with floor-touching doorway + asymmetric desk -> 0 FP.
    corr_origin = np.array([2.0, 2.0, 1.4], dtype=np.float64)
    room_front = _build_room_shell(0.0, 4.0, 0.0, 4.0, 0.0, 2.8, step, rng)
    room_back_raw = _build_room_shell(0.0, 4.0, -4.0, 0.0, 0.0, 2.8, step, rng)
    # Asymmetric desk in the adjoining room (not present in front room).
    desk_top = _sample_plane_grid((1.1, 2.9), (-2.2, -1.0), (0.75, 0.75), step, rng, noise_m=0.002)
    desk_front = _sample_plane_grid((1.1, 2.9), (-1.0, -1.0), (0.0, 1.15), step, rng, noise_m=0.002)
    desk_back = _sample_plane_grid((1.1, 2.9), (-2.2, -2.2), (0.0, 1.15), step, rng, noise_m=0.002)
    desk_side = _sample_plane_grid((1.1, 1.1), (-2.2, -1.0), (0.0, 1.15), step, rng, noise_m=0.002)
    behind_all = np.vstack((room_back_raw, desk_top, desk_front, desk_back, desk_side))
    t_door = -corr_origin[1] / (behind_all[:, 1] - corr_origin[1])
    x_door = corr_origin[0] + t_door * (behind_all[:, 0] - corr_origin[0])
    z_door = corr_origin[2] + t_door * (behind_all[:, 2] - corr_origin[2])
    vis_door = (
        (behind_all[:, 1] < -0.05)
        & (x_door >= 1.2)
        & (x_door <= 2.8)
        & (z_door >= 0.0)
        & (z_door <= 2.1)
    )
    corr_wall = _sample_plane_grid((0.0, 4.0), (0.0, 0.0), (0.0, 2.8), step, rng, noise_m=0.002)
    corr_door = (corr_wall[:, 0] >= 1.2) & (corr_wall[:, 0] <= 2.8) & (corr_wall[:, 2] <= 2.1)
    corr_pts = np.vstack((room_front, behind_all[vis_door], corr_wall[~corr_door]))

    corr_filter = StreamingReflectionFilter(corr_origin, config=ReflectionConfig(), station_id=0)
    corr_chunk = PointChunk(station_id=0, chunk_index=0, xyz=corr_pts)
    corr_filter.accumulate_chunk(corr_chunk)
    corr_aps = corr_filter.finalize_planes()
    corr_pred = corr_filter.filter_chunk(corr_chunk)
    assert len(corr_aps) == 0
    assert int(corr_pred.sum()) == 0

    # Mirror-free station skips Pass 2 (0 apertures).
    clean_filter = StreamingReflectionFilter(origin, config=ReflectionConfig(), station_id=0)
    clean_filter.accumulate_chunk(PointChunk(station_id=0, chunk_index=0, xyz=front_shell))
    assert len(clean_filter.finalize_planes()) == 0

    # Topology bypass via run_reflection_gate on unified_merged E57.
    from conftest import SyntheticField, SyntheticScan, write_synthetic_e57

    e57_path = tmp_path / "unified.e57"
    write_synthetic_e57(
        e57_path,
        scans=[
            SyntheticScan(
                fields=[
                    SyntheticField("cartesianX", "Float", front_shell[:200, 0]),
                    SyntheticField("cartesianY", "Float", front_shell[:200, 1]),
                    SyntheticField("cartesianZ", "Float", front_shell[:200, 2]),
                ]
            )
        ],
    )
    with E57Stream(e57_path) as stream:
        report, active = run_reflection_gate(stream)
    assert report.executed is False
    assert report.skipped_reason == "TOPOLOGY_UNSTRUCTURED"
    assert active == {}


def test_t2_u5_reflection_panorama_seed() -> None:
    rng = np.random.default_rng(23)
    step = 0.04
    origin = np.array([2.0, 2.0, 1.4], dtype=np.float64)
    front_shell = _build_room_shell(0.0, 4.0, 0.0, 4.0, 0.0, 2.8, step, rng)
    # Wall at y=0 with frameless mirror opening at x in [1.0, 2.2], z in [0.7, 2.1]
    # and exterior window opening at x in [2.8, 3.6], z in [0.8, 2.0].
    wall_y0 = _sample_plane_grid((0.0, 4.0), (0.0, 0.0), (0.0, 2.8), step, rng, noise_m=0.002)
    in_m = (
        (wall_y0[:, 0] >= 1.0)
        & (wall_y0[:, 0] <= 2.2)
        & (wall_y0[:, 2] >= 0.7)
        & (wall_y0[:, 2] <= 2.1)
    )
    in_w = (
        (wall_y0[:, 0] >= 2.8)
        & (wall_y0[:, 0] <= 3.6)
        & (wall_y0[:, 2] >= 0.8)
        & (wall_y0[:, 2] <= 2.0)
    )
    wall_y0 = wall_y0[~(in_m | in_w)]

    # Sparse virtual points behind mirror (~30% reflected + noise so unseeded ratio sits ~0.26).
    refl = front_shell.copy()
    refl[:, 1] *= -1.0
    t_h = -origin[1] / (refl[:, 1] - origin[1])
    xh = origin[0] + t_h * (refl[:, 0] - origin[0])
    zh = origin[2] + t_h * (refl[:, 2] - origin[2])
    thru = (refl[:, 1] < -0.15) & (xh >= 1.05) & (xh <= 2.15) & (zh >= 0.75) & (zh <= 2.05)
    virtual_pts = refl[thru]

    # Outdoor facade seen through window (false window seed must delete 0 of these).
    outdoor = _sample_plane_grid((2.6, 4.0), (-5.5, -5.5), (0.0, 3.0), step, rng, noise_m=0.002)

    real_pts = np.vstack((front_shell, wall_y0, outdoor))
    all_pts = np.vstack((real_pts, virtual_pts))

    # Build perimeter rays around mirror box and around exterior window box.
    mirror_corners = np.array(
        [[1.0, 0.0, 0.7], [2.2, 0.0, 0.7], [2.2, 0.0, 2.1], [1.0, 0.0, 2.1]], dtype=np.float64
    )
    mirror_rays = mirror_corners - origin[None, :]
    mirror_rays /= np.linalg.norm(mirror_rays, axis=1, keepdims=True)
    seed_mirror = MirrorSeed(
        image_id=0,
        station_id=0,
        camera_origin_world=origin.copy(),
        boundary_rays_world=mirror_rays,
        label="mirror",
        confidence=0.92,
    )

    win_corners = np.array(
        [[2.8, 0.0, 0.8], [3.6, 0.0, 0.8], [3.6, 0.0, 2.0], [2.8, 0.0, 2.0]], dtype=np.float64
    )
    win_rays = win_corners - origin[None, :]
    win_rays /= np.linalg.norm(win_rays, axis=1, keepdims=True)
    seed_false_window = MirrorSeed(
        image_id=1,
        station_id=0,
        camera_origin_world=origin.copy(),
        boundary_rays_world=win_rays,
        label="mirror",
        confidence=0.70,
    )

    rfilter = StreamingReflectionFilter(
        origin,
        config=ReflectionConfig(),
        mirror_seeds=(seed_mirror, seed_false_window),
        station_id=0,
    )
    chunk = PointChunk(station_id=0, chunk_index=0, xyz=all_pts)
    rfilter.accumulate_chunk(chunk)
    apertures = rfilter.finalize_planes()
    assert any(ap.panorama_seeded for ap in apertures)

    pred = rfilter.filter_chunk(chunk)
    outdoor_start = len(front_shell) + len(wall_y0)
    outdoor_end = len(real_pts)
    assert int(pred[outdoor_start:outdoor_end].sum()) == 0
    mirror_recall = float(np.mean(pred[len(real_pts) :]))
    assert mirror_recall >= 0.80, f"seeded mirror recall {mirror_recall:.3f} < 0.80"


def test_t2_u6_level_isolation_duplex_cafe_and_open_ceiling() -> None:
    rng = np.random.default_rng(31)
    step = 0.06

    # --- 1) Synthetic Duplex + Mezzanine + Double-Height Atrium ---
    # L1 floor at z=0.00 across x in [0, 10], y in [0, 6].
    # West half (x in [0, 5]) has mezzanine soffit at z=2.80 and L2 floor at z=3.10.
    # Entire space has top roof ceiling at z=5.90 (so east half x in [5, 10] is a 5.90 m atrium).
    dup_parts = [
        _sample_plane_grid((0.0, 10.0), (0.0, 6.0), (0.0, 0.0), step, rng, noise_m=0.002),
        _sample_plane_grid((0.0, 5.0), (0.0, 6.0), (2.80, 2.80), step, rng, noise_m=0.002),
        _sample_plane_grid((0.0, 5.0), (0.0, 6.0), (3.10, 3.10), step, rng, noise_m=0.002),
        _sample_plane_grid((0.0, 10.0), (0.0, 6.0), (5.90, 5.90), step, rng, noise_m=0.002),
        # Perimeter walls
        _sample_plane_grid((0.0, 10.0), (0.0, 0.0), (0.0, 5.90), step, rng, noise_m=0.002),
        _sample_plane_grid((0.0, 10.0), (6.0, 6.0), (0.0, 5.90), step, rng, noise_m=0.002),
        _sample_plane_grid((0.0, 0.0), (0.0, 6.0), (0.0, 5.90), step, rng, noise_m=0.002),
        _sample_plane_grid((10.0, 10.0), (0.0, 6.0), (0.0, 5.90), step, rng, noise_m=0.002),
    ]
    dup_pts = np.vstack(dup_parts)
    core_dup = StreamingVoxelCore(voxel_m=0.03)
    core_dup.accumulate_chunk(PointChunk(station_id=0, chunk_index=0, xyz=dup_pts))
    vf_dup = core_dup.finalize(_make_manifest())
    dup_levels = isolate_levels(vf_dup, _make_manifest(), LevelIsolationConfig())

    assert len(dup_levels) == 2
    l1, l2 = dup_levels
    zf_w, zc_w, _ = query_level_heights(l1, np.array([[2.5, 3.0]]))
    zf_e, zc_e, _ = query_level_heights(l1, np.array([[7.5, 3.0]]))
    zf_u, zc_u, _ = query_level_heights(l2, np.array([[2.5, 3.0]]))
    assert abs(float(zf_w[0]) - 0.00) <= 0.02
    assert abs(float(zc_w[0]) - 2.80) <= 0.02
    assert abs(float(zf_e[0]) - 0.00) <= 0.02
    assert abs(float(zc_e[0]) - 5.90) <= 0.02
    assert abs(float(zf_u[0]) - 3.10) <= 0.02
    assert abs(float(zc_u[0]) - 5.90) <= 0.02

    # --- 2) Commercial Cafe (3 dropped ceilings, +18 cm step, loggia, street, 12 m facade) ---
    cafe_zones = [
        # Main hall: x in [0, 8], y in [0, 6], floor 0.00, ceil 4.10
        _sample_plane_grid((0.0, 8.0), (0.0, 6.0), (0.00, 0.00), step, rng, noise_m=0.002),
        _sample_plane_grid((0.0, 8.0), (0.0, 6.0), (4.10, 4.10), step, rng, noise_m=0.002),
        # Dining drop ceiling: x in [8, 12], y in [0, 6], floor 0.00, ceil 3.20
        _sample_plane_grid((8.0, 12.0), (0.0, 6.0), (0.00, 0.00), step, rng, noise_m=0.002),
        _sample_plane_grid((8.0, 12.0), (0.0, 6.0), (3.20, 3.20), step, rng, noise_m=0.002),
        # Stepped kitchen: x in [12, 16], y in [0, 6], floor +0.18, ceil 2.65
        _sample_plane_grid((12.0, 16.0), (0.0, 6.0), (0.18, 0.18), step, rng, noise_m=0.002),
        _sample_plane_grid((12.0, 16.0), (0.0, 6.0), (2.65, 2.65), step, rng, noise_m=0.002),
        # Small 8 m^2 covered loggia: x in [2, 6], y in [6, 8], floor 0.00, ceil 2.85
        _sample_plane_grid((2.0, 6.0), (6.0, 8.0), (0.00, 0.00), step, rng, noise_m=0.002),
        _sample_plane_grid((2.0, 6.0), (6.0, 8.0), (2.85, 2.85), step, rng, noise_m=0.002),
        # Interior perimeter walls
        _sample_plane_grid((0.0, 16.0), (0.0, 0.0), (0.0, 4.10), step, rng, noise_m=0.002),
        _sample_plane_grid((0.0, 16.0), (6.0, 6.0), (0.0, 4.10), step, rng, noise_m=0.002),
        _sample_plane_grid((0.0, 0.0), (0.0, 6.0), (0.0, 4.10), step, rng, noise_m=0.002),
        _sample_plane_grid((16.0, 16.0), (0.0, 6.0), (0.18, 2.65), step, rng, noise_m=0.002),
    ]
    # Exterior street at y in [-8, -1.5], z = -0.25 (open sky, no ceiling)
    street = _sample_plane_grid((0.0, 16.0), (-8.0, -1.5), (-0.25, -0.25), step, rng, noise_m=0.002)
    # Stray 12 m opposite-street facade at y = -9.0, z in [0, 12]
    facade = _sample_plane_grid((0.0, 16.0), (-9.0, -9.0), (0.0, 12.0), 0.10, rng, noise_m=0.003)

    cafe_cams = (
        (2.0, 3.0, 1.5),
        (6.0, 3.0, 1.5),
        (10.0, 3.0, 1.5),
        (14.0, 3.0, 1.6),
        (4.0, 7.0, 1.5),
        (4.0, 2.0, 1.5),
    )
    cafe_manifest = _make_manifest(topology=ScanTopology.HYBRID_PANORAMAS, camera_centers=cafe_cams)
    cafe_pts = np.vstack((*cafe_zones, street, facade))
    core_cafe = StreamingVoxelCore(voxel_m=0.03)
    core_cafe.accumulate_chunk(PointChunk(station_id=0, chunk_index=0, xyz=cafe_pts))
    vf_cafe = core_cafe.finalize(cafe_manifest)
    cafe_levels = isolate_levels(vf_cafe, cafe_manifest, LevelIsolationConfig())

    assert len(cafe_levels) == 1
    env = cafe_levels[0]
    assert env.seeded_by_cameras is True
    assert len(env.camera_origins_xy) == 6
    assert env.alpha_boundary_xy is not None and len(env.alpha_boundary_xy) > 0

    in_hull = interior_voxel_mask(vf_cafe, cafe_levels)
    vx, vy, vz = vf_cafe.xyz[:, 0], vf_cafe.xyz[:, 1], vf_cafe.xyz[:, 2]
    main_int = (vx >= 0.2) & (vx <= 15.8) & (vy >= 0.2) & (vy <= 5.8) & (vz >= -0.05)
    loggia_int = (vx >= 2.1) & (vx <= 5.9) & (vy >= 6.1) & (vy <= 7.9)
    street_vox = (vy <= -1.4) & (vy >= -8.1) & (vz < -0.1)
    facade_vox = vy <= -8.5

    assert float(np.mean(in_hull[main_int])) == 1.0
    assert float(np.mean(in_hull[loggia_int])) >= 0.98
    assert (1.0 - float(np.mean(in_hull[street_vox]))) >= 0.94
    assert (1.0 - float(np.mean(in_hull[facade_vox]))) == 1.0

    # Check all 4 zone floor/ceiling elevations within <= 1.0 cm.
    probe_xy = np.array([[4.0, 3.0], [10.0, 3.0], [14.0, 3.0], [4.0, 7.0]])
    zf, zc, in_bev = query_level_heights(env, probe_xy)
    assert np.all(in_bev)
    expected_fl = np.array([0.00, 0.00, 0.18, 0.00])
    expected_cl = np.array([4.10, 3.20, 2.65, 2.85])
    assert float(np.max(np.abs(zf - expected_fl))) <= 0.01
    assert float(np.max(np.abs(zc - expected_cl))) <= 0.01

    # --- 3) Open-ceiling warehouse triggers OPEN_CEILING_FALLBACK ---
    wh_pts = np.vstack(
        (
            _sample_plane_grid((0.0, 8.0), (0.0, 6.0), (0.0, 0.0), step, rng, noise_m=0.002),
            _sample_plane_grid((0.0, 8.0), (0.0, 0.0), (0.0, 5.0), step, rng, noise_m=0.002),
            _sample_plane_grid((0.0, 8.0), (6.0, 6.0), (0.0, 5.0), step, rng, noise_m=0.002),
        )
    )
    core_wh = StreamingVoxelCore(voxel_m=0.03)
    core_wh.accumulate_chunk(PointChunk(station_id=0, chunk_index=0, xyz=wh_pts))
    vf_wh = core_wh.finalize(_make_manifest())
    wh_levels = isolate_levels(vf_wh, _make_manifest(), LevelIsolationConfig())
    assert len(wh_levels) == 1
    assert any(w.code == "OPEN_CEILING_FALLBACK" for w in wh_levels[0].warnings)


def test_t2_u7_plannet_8ch_distribution_parity() -> None:
    from laserscanverter.perception.bev_raster import StreamingBEVRasterizer

    rng = np.random.default_rng(77)
    step = 0.04
    shell = _build_room_shell(0.0, 5.0, 0.0, 4.0, 0.0, 2.8, step, rng)
    wall_y0 = _sample_plane_grid((0.0, 5.0), (0.0, 0.0), (0.0, 2.8), step, rng, noise_m=0.002)
    # Interior furniture clutter (sofa + table) that must remain intact for PlanNet channels 0..7.
    sofa = rng.uniform([1.0, 1.5, 0.2], [2.5, 2.3, 0.9], size=(4_000, 3))
    table = rng.uniform([3.0, 1.2, 0.6], [4.2, 2.2, 1.2], size=(3_000, 3))
    non_virtual_pts = np.vstack((shell, wall_y0, sofa, table))

    manifest = _make_manifest()
    core = StreamingVoxelCore(voxel_m=0.03)
    chunk = PointChunk(station_id=0, chunk_index=0, xyz=non_virtual_pts)
    core.accumulate_chunk(chunk)
    vf = core.finalize(manifest)
    levels = isolate_levels(vf, manifest, LevelIsolationConfig())
    env = levels[0]

    # Rasterize clutter-intact non_virtual_xyz in 1 batch vs 4 streamed chunks.
    r_full = StreamingBEVRasterizer(env)
    r_full.accumulate_chunk(chunk)
    bev_full = r_full.finalize(voxel_field=vf)

    r_stream = StreamingBEVRasterizer(env)
    for idx, part in enumerate(np.array_split(non_virtual_pts, 4)):
        r_stream.accumulate_chunk(PointChunk(station_id=0, chunk_index=idx, xyz=part))
    bev_stream = r_stream.finalize(voxel_field=vf)

    assert float(np.max(np.abs(bev_full.tensor - bev_stream.tensor))) < 1e-6
    for ch_idx in range(8):
        mass_full = float(bev_full.tensor[ch_idx].sum())
        mass_stream = float(bev_stream.tensor[ch_idx].sum())
        if mass_full > 0.0:
            assert abs(mass_full - mass_stream) / mass_full < 1e-6


def test_t2_u8_per_level_clamping_pruning_and_oriented_normals() -> None:
    rng = np.random.default_rng(88)
    step = 0.06

    # 1) Duplex with blind-spot hole in L2 floor at x in [2.0, 2.8], y in [2.5, 3.3]
    # and an open-sided double-height east atrium x in [5.0, 10.0].
    fl_l1 = _sample_plane_grid((0.0, 10.0), (0.0, 6.0), (0.0, 0.0), step, rng, noise_m=0.002)
    soffit = _sample_plane_grid((0.0, 5.0), (0.0, 6.0), (2.80, 2.80), step, rng, noise_m=0.002)
    in_hole_sof = (
        (soffit[:, 0] >= 1.9)
        & (soffit[:, 0] <= 2.9)
        & (soffit[:, 1] >= 2.4)
        & (soffit[:, 1] <= 3.4)
    )
    soffit = soffit[~in_hole_sof]
    fl_l2 = _sample_plane_grid((0.0, 5.0), (0.0, 6.0), (3.10, 3.10), step, rng, noise_m=0.002)
    in_hole_l2 = (
        (fl_l2[:, 0] >= 2.0) & (fl_l2[:, 0] <= 2.8) & (fl_l2[:, 1] >= 2.5) & (fl_l2[:, 1] <= 3.3)
    )
    fl_l2 = fl_l2[~in_hole_l2]
    roof = _sample_plane_grid((0.0, 10.0), (0.0, 6.0), (5.90, 5.90), step, rng, noise_m=0.002)
    walls_dup = np.vstack(
        (
            _sample_plane_grid((0.0, 10.0), (0.0, 0.0), (0.0, 5.90), step, rng, noise_m=0.002),
            _sample_plane_grid((0.0, 10.0), (6.0, 6.0), (0.0, 5.90), step, rng, noise_m=0.002),
            _sample_plane_grid((0.0, 0.0), (0.0, 6.0), (0.0, 5.90), step, rng, noise_m=0.002),
            _sample_plane_grid((10.0, 10.0), (0.0, 6.0), (0.0, 5.90), step, rng, noise_m=0.002),
        )
    )
    core_dup = StreamingVoxelCore(voxel_m=0.03)
    core_dup.accumulate_chunk(
        PointChunk(
            station_id=0, chunk_index=0, xyz=np.vstack((fl_l1, soffit, fl_l2, roof, walls_dup))
        )
    )
    vf_dup = core_dup.finalize(_make_manifest())
    dup_levels = isolate_levels(vf_dup, _make_manifest(), LevelIsolationConfig())
    assert len(dup_levels) == 2
    d_l1, d_l2 = dup_levels
    assert int(d_l1.interior_hull_mask.sum()) > int(d_l2.interior_hull_mask.sum()) * 1.4
    _, zc_hole, _ = query_level_heights(d_l1, np.array([[2.4, 2.9]]))
    _, zc_atrium, _ = query_level_heights(d_l1, np.array([[7.5, 3.0]]))
    assert float(zc_hole[0]) <= 3.00 + 1e-3
    assert abs(float(zc_atrium[0]) - 5.90) <= 0.02

    # 2) Ghost upper story (< 10 m^2) above 80 m^2 primary floor is pruned.
    main_shell = _build_room_shell(0.0, 10.0, 0.0, 8.0, 0.0, 2.90, step, rng)
    main_front = _sample_plane_grid((0.0, 10.0), (0.0, 0.0), (0.0, 2.90), step, rng, noise_m=0.002)
    ghost_fl = _sample_plane_grid((0.5, 2.5), (0.5, 2.5), (3.15, 3.15), step, rng, noise_m=0.002)
    ghost_cl = _sample_plane_grid((0.5, 2.5), (0.5, 2.5), (5.80, 5.80), step, rng, noise_m=0.002)
    ghost_walls = _sample_plane_grid((0.5, 0.5), (0.5, 2.5), (3.15, 5.80), step, rng, noise_m=0.002)
    core_ghost = StreamingVoxelCore(voxel_m=0.03)
    core_ghost.accumulate_chunk(
        PointChunk(
            station_id=0,
            chunk_index=0,
            xyz=np.vstack((main_shell, main_front, ghost_fl, ghost_cl, ghost_walls)),
        )
    )
    vf_ghost = core_ghost.finalize(_make_manifest())
    ghost_levels = isolate_levels(vf_ghost, _make_manifest(), LevelIsolationConfig())
    assert len(ghost_levels) == 1

    # 3) Oriented surface normals prevent a downward (-Z) ceiling at 2.95 m becoming L2 floor.
    step_ori = 0.025
    fl_pts = _sample_plane_grid((0.0, 8.0), (0.0, 6.0), (0.0, 0.0), step_ori, rng, noise_m=0.002)
    cl_mid = _sample_plane_grid((0.0, 8.0), (0.0, 6.0), (2.95, 2.95), step_ori, rng, noise_m=0.002)
    cl_top = _sample_plane_grid((0.0, 8.0), (0.0, 6.0), (5.90, 5.90), step_ori, rng, noise_m=0.002)
    w_x0 = _sample_plane_grid((0.0, 0.0), (0.0, 6.0), (0.0, 5.90), step_ori, rng, noise_m=0.002)
    w_x8 = _sample_plane_grid((8.0, 8.0), (0.0, 6.0), (0.0, 5.90), step_ori, rng, noise_m=0.002)
    w_y0 = _sample_plane_grid((0.0, 8.0), (0.0, 0.0), (0.0, 5.90), step_ori, rng, noise_m=0.002)
    w_y6 = _sample_plane_grid((0.0, 8.0), (6.0, 6.0), (0.0, 5.90), step_ori, rng, noise_m=0.002)
    ori_xyz = np.vstack((fl_pts, cl_mid, cl_top, w_x0, w_x8, w_y0, w_y6))
    ori_n = np.vstack(
        (
            np.tile([0.0, 0.0, 1.0], (len(fl_pts), 1)),
            np.tile([0.0, 0.0, -1.0], (len(cl_mid), 1)),
            np.tile([0.0, 0.0, -1.0], (len(cl_top), 1)),
            np.tile([1.0, 0.0, 0.0], (len(w_x0), 1)),
            np.tile([-1.0, 0.0, 0.0], (len(w_x8), 1)),
            np.tile([0.0, 1.0, 0.0], (len(w_y0), 1)),
            np.tile([0.0, -1.0, 0.0], (len(w_y6), 1)),
        )
    ).astype(np.float32)
    ori_manifest = _make_manifest(has_normals=True, normals_semantic="surface")
    core_ori = StreamingVoxelCore(voxel_m=0.03)
    core_ori.accumulate_chunk(PointChunk(station_id=0, chunk_index=0, xyz=ori_xyz, normals=ori_n))
    vf_ori = core_ori.finalize(ori_manifest)
    assert vf_ori.normal_source is NormalSource.PRECOMPUTED_VERIFIED
    ori_levels = isolate_levels(vf_ori, ori_manifest, LevelIsolationConfig())
    assert len(ori_levels) == 1


def test_t2_u9_incoherent_upper_pergola_pruned_flat_duplex_kept() -> None:
    rng = np.random.default_rng(77)
    step = 0.04

    # 1) Ground story (10 m x 8 m, z=0..2.85 m) + incoherent outdoor slatted pergola upper tier
    # (floor spread across 3.10 m and 3.85 m; sparse overhead louvers across 5.15 m and 6.40 m).
    g_fl = _sample_plane_grid((0.0, 10.0), (0.0, 8.0), (0.0, 0.0), step, rng, noise_m=0.002)
    g_cl = _sample_plane_grid((0.0, 10.0), (0.0, 8.0), (2.85, 2.85), step, rng, noise_m=0.002)
    p_fl_lo = _sample_plane_grid((0.5, 5.5), (0.5, 7.5), (3.10, 3.10), step, rng, noise_m=0.002)
    p_fl_hi = _sample_plane_grid((5.5, 9.5), (0.5, 7.5), (3.85, 3.85), step, rng, noise_m=0.002)
    p_cl_lo = _sample_plane_grid((0.5, 5.5), (0.5, 7.5), (5.15, 5.15), step, rng, noise_m=0.002)
    p_cl_hi = _sample_plane_grid((5.5, 9.5), (0.5, 7.5), (6.40, 6.40), step, rng, noise_m=0.002)
    perim_walls = np.vstack(
        (
            _sample_plane_grid((0.0, 10.0), (0.0, 0.0), (0.0, 5.15), step, rng, noise_m=0.002),
            _sample_plane_grid((0.0, 10.0), (8.0, 8.0), (0.0, 5.15), step, rng, noise_m=0.002),
            _sample_plane_grid((0.0, 0.0), (0.0, 8.0), (0.0, 5.15), step, rng, noise_m=0.002),
            _sample_plane_grid((10.0, 10.0), (0.0, 8.0), (0.0, 5.15), step, rng, noise_m=0.002),
        )
    )
    core_perg = StreamingVoxelCore(voxel_m=0.03)
    core_perg.accumulate_chunk(
        PointChunk(
            station_id=0,
            chunk_index=0,
            xyz=np.vstack((g_fl, g_cl, p_fl_lo, p_fl_hi, p_cl_lo, p_cl_hi, perim_walls)),
        )
    )
    vf_perg = core_perg.finalize(_make_manifest())
    perg_levels = isolate_levels(vf_perg, _make_manifest(), LevelIsolationConfig())
    assert len(perg_levels) == 1
    assert perg_levels[0].level_id == 0

    # 2) Clean flat duplex (L1 z=0..2.85 m, L2 z=3.10..5.85 m) keeps both stories sequentially.
    d_l1_fl = _sample_plane_grid((0.0, 10.0), (0.0, 8.0), (0.0, 0.0), step, rng, noise_m=0.002)
    d_l1_cl = _sample_plane_grid((0.0, 10.0), (0.0, 8.0), (2.85, 2.85), step, rng, noise_m=0.002)
    d_l2_fl = _sample_plane_grid((0.0, 10.0), (0.0, 8.0), (3.10, 3.10), step, rng, noise_m=0.002)
    d_l2_cl = _sample_plane_grid((0.0, 10.0), (0.0, 8.0), (5.85, 5.85), step, rng, noise_m=0.002)
    d_walls = np.vstack(
        (
            _sample_plane_grid((0.0, 10.0), (0.0, 0.0), (0.0, 5.85), step, rng, noise_m=0.002),
            _sample_plane_grid((0.0, 10.0), (8.0, 8.0), (0.0, 5.85), step, rng, noise_m=0.002),
            _sample_plane_grid((0.0, 0.0), (0.0, 8.0), (0.0, 5.85), step, rng, noise_m=0.002),
            _sample_plane_grid((10.0, 10.0), (0.0, 8.0), (0.0, 5.85), step, rng, noise_m=0.002),
        )
    )
    core_dup = StreamingVoxelCore(voxel_m=0.03)
    core_dup.accumulate_chunk(
        PointChunk(
            station_id=0,
            chunk_index=0,
            xyz=np.vstack((d_l1_fl, d_l1_cl, d_l2_fl, d_l2_cl, d_walls)),
        )
    )
    vf_dup = core_dup.finalize(_make_manifest())
    dup_levels = isolate_levels(vf_dup, _make_manifest(), LevelIsolationConfig())
    assert len(dup_levels) == 2
    assert [lvl.level_id for lvl in dup_levels] == [0, 1]


@pytest.mark.slow
def test_t2_s1_memory_stress_and_adaptive_4cm_guard() -> None:
    # Bounded-voxel streaming stress test exercising the adaptive 3 cm -> 4 cm re-binning guard.
    rng = np.random.default_rng(101)
    cfg = VoxelCoreConfig(
        compact_threshold=150_000,
        max_voxels_at_3cm=120_000,
        adaptive_voxel_m=0.04,
    )
    manifest = _make_manifest()
    tracemalloc.start()
    try:
        core = StreamingVoxelCore(voxel_m=0.03, config=cfg)
        # Generate a 12 m x 12 m floor (~160k unique 3 cm voxels) streamed in 4 chunks.
        xs = np.arange(0.0, 12.0, 0.03)
        ys = np.arange(0.0, 12.0, 0.03)
        gx, gy = np.meshgrid(xs, ys, indexing="ij")
        base_pts = np.column_stack((gx.ravel(), gy.ravel(), np.zeros(gx.size, dtype=np.float64)))
        splits = np.array_split(base_pts, 4)
        for idx, part in enumerate(splits):
            jittered = part + rng.normal(0.0, 0.002, size=part.shape)
            core.accumulate_chunk(PointChunk(station_id=0, chunk_index=idx, xyz=jittered))
        vf = core.finalize(manifest)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert vf.voxel_m == 0.04
    assert any(w.code == "ADAPTIVE_VOXEL_RESIZE_4CM" for w in vf.warnings)
    assert len(vf.xyz) < 120_000
    assert peak_bytes < 280_000_000


def test_t2_u10_upper_floor_perimeter_collar_clamps_l1_wall_keeps_atrium() -> None:
    rng = np.random.default_rng(110)
    step = 0.06
    fl_l1 = _sample_plane_grid((0.0, 10.0), (0.0, 6.0), (0.0, 0.0), step, rng, noise_m=0.002)
    soffit = _sample_plane_grid((0.5, 5.0), (0.5, 5.5), (2.80, 2.80), step, rng, noise_m=0.002)
    # L2 floor begins at x=0.55 (0.50 m inside x=0.05 perimeter wall, within 1 hf_cell collar).
    fl_l2 = _sample_plane_grid((0.55, 5.0), (0.5, 5.5), (3.10, 3.10), step, rng, noise_m=0.002)
    roof = _sample_plane_grid((0.0, 10.0), (0.0, 6.0), (5.90, 5.90), step, rng, noise_m=0.002)
    walls_box = np.vstack(
        (
            _sample_plane_grid((0.0, 10.0), (0.0, 0.0), (0.0, 5.90), step, rng, noise_m=0.002),
            _sample_plane_grid((0.0, 10.0), (6.0, 6.0), (0.0, 5.90), step, rng, noise_m=0.002),
            _sample_plane_grid((0.1, 0.1), (0.0, 6.0), (0.0, 5.90), step, rng, noise_m=0.002),
            _sample_plane_grid((10.0, 10.0), (0.0, 6.0), (0.0, 5.90), step, rng, noise_m=0.002),
        )
    )
    core = StreamingVoxelCore(voxel_m=0.03)
    core.accumulate_chunk(
        PointChunk(
            station_id=0,
            chunk_index=0,
            xyz=np.vstack((fl_l1, soffit, fl_l2, roof, walls_box)),
        )
    )
    vf = core.finalize(_make_manifest())
    levels = isolate_levels(vf, _make_manifest(), LevelIsolationConfig())
    assert len(levels) == 2
    lvl_ground, _ = levels
    _, zc_collar, _ = query_level_heights(lvl_ground, np.array([[0.25, 3.0]]))
    _, zc_atrium, _ = query_level_heights(lvl_ground, np.array([[8.0, 3.0]]))
    assert float(zc_collar[0]) <= 3.05
    assert abs(float(zc_atrium[0]) - 5.90) <= 0.15


def test_t2_u11_story_base_nms_prevents_sub_story_split() -> None:
    """Secondary horizontal slab 0.87 m above L2 floor must not split L2 into bogus L2+L3."""
    rng = np.random.default_rng(111)
    step = 0.08
    # L1: floor at -1.35 m, ceiling at 1.20 m
    fl_l1 = _sample_plane_grid((0.0, 8.0), (0.0, 6.0), (-1.35, -1.35), step, rng, noise_m=0.002)
    cl_l1 = _sample_plane_grid((0.0, 8.0), (0.0, 6.0), (1.20, 1.20), step, rng, noise_m=0.002)
    # Landing/porch at 0.20 m (within 1.80 m of both L1 and L2 — previously broke single-linkage)
    landing = _sample_plane_grid((0.0, 2.5), (0.0, 2.5), (0.20, 0.20), step, rng, noise_m=0.002)
    # L2: real floor at 1.83 m, tabletop/counter slab at 2.70 m (0.87 m above L2), ceiling at 4.56 m
    fl_l2 = _sample_plane_grid((0.0, 8.0), (0.0, 6.0), (1.83, 1.83), step, rng, noise_m=0.002)
    counter_l2 = _sample_plane_grid((0.5, 5.5), (0.5, 4.5), (2.70, 2.70), step, rng, noise_m=0.002)
    cl_l2 = _sample_plane_grid((0.0, 8.0), (0.0, 6.0), (4.56, 4.56), step, rng, noise_m=0.002)
    walls_box = np.vstack(
        (
            _sample_plane_grid((0.0, 8.0), (0.0, 0.0), (-1.35, 4.56), step, rng, noise_m=0.002),
            _sample_plane_grid((0.0, 8.0), (6.0, 6.0), (-1.35, 4.56), step, rng, noise_m=0.002),
            _sample_plane_grid((0.0, 0.0), (0.0, 6.0), (-1.35, 4.56), step, rng, noise_m=0.002),
            _sample_plane_grid((8.0, 8.0), (0.0, 6.0), (-1.35, 4.56), step, rng, noise_m=0.002),
        )
    )
    core = StreamingVoxelCore(voxel_m=0.03)
    core.accumulate_chunk(
        PointChunk(
            station_id=0,
            chunk_index=0,
            xyz=np.vstack((fl_l1, cl_l1, landing, fl_l2, counter_l2, cl_l2, walls_box)),
        )
    )
    manifest = _make_manifest(
        camera_centers=(
            (4.0, 3.0, -0.10),
            (2.0, 3.0, 3.05),
            (5.0, 3.0, 3.10),
        )
    )
    vf = core.finalize(manifest)
    levels = isolate_levels(vf, manifest, LevelIsolationConfig())
    assert len(levels) == 2
    l1, l2 = levels
    assert abs(l1.z_floor_median_m - (-1.35)) <= 0.10
    assert abs(l2.z_floor_median_m - 1.83) <= 0.10
    assert abs(l2.z_ceil_median_m - 4.56) <= 0.15
    assert (l2.z_ceil_median_m - l2.z_floor_median_m) >= 2.50


def test_t2_r1_real_scan_4012() -> None:
    path = _require_real_e57("4012_Mikluhi-Maklaya-3-793.e57")
    tracemalloc.start()
    t0 = time.perf_counter()
    try:
        with E57Stream(path, chunk_size=2_000_000) as stream:
            report, active = run_reflection_gate(stream)
            assert report.executed is False
            assert report.skipped_reason == "TOPOLOGY_UNSTRUCTURED"
            assert active == {}

            core = StreamingVoxelCore(
                voxel_m=0.03, local_origin_shift=stream.manifest.coord_frame.local_origin_shift
            )
            for chunk in stream.iter_all_chunks(need_normals=True, reuse_buffers=True):
                core.accumulate_chunk(chunk)
            vf = core.finalize(stream.manifest)
            levels = isolate_levels(vf, stream.manifest)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    elapsed_s = time.perf_counter() - t0
    assert elapsed_s > 0.0
    assert len(levels) >= 1
    assert sum(len(lvl.camera_origins_xy) for lvl in levels) == 14
    assert peak_bytes > 0


def test_t2_r2_real_scan_barklaya() -> None:
    path = _require_real_e57("Barklaya_14_42.e57")
    tracemalloc.start()
    t0 = time.perf_counter()
    try:
        with E57Stream(path, chunk_size=2_000_000) as stream:
            report, _ = run_reflection_gate(stream)
            assert report.executed is False
            core = StreamingVoxelCore(
                voxel_m=0.03, local_origin_shift=stream.manifest.coord_frame.local_origin_shift
            )
            for chunk in stream.iter_all_chunks(need_normals=True, reuse_buffers=True):
                core.accumulate_chunk(chunk)
            vf = core.finalize(stream.manifest)
            levels = isolate_levels(vf, stream.manifest)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    elapsed_s = time.perf_counter() - t0
    assert elapsed_s > 0.0
    assert len(levels) == 2
    assert peak_bytes > 0


def test_t2_r3_real_scan_kzn_eclair() -> None:
    path = _require_real_e57("kzn_eclair_200826_0_3mm.e57")
    tracemalloc.start()
    t0 = time.perf_counter()
    try:
        with E57Stream(path, chunk_size=2_000_000) as stream:
            report, _ = run_reflection_gate(stream)
            assert report.executed is False
            core = StreamingVoxelCore(
                voxel_m=0.03, local_origin_shift=stream.manifest.coord_frame.local_origin_shift
            )
            for chunk in stream.iter_all_chunks(need_normals=True, reuse_buffers=True):
                core.accumulate_chunk(chunk)
            vf = core.finalize(stream.manifest)
            levels = isolate_levels(vf, stream.manifest)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    elapsed_s = time.perf_counter() - t0
    assert elapsed_s > 0.0
    assert vf.normal_audit.had_precomputed_normals is True
    assert vf.normal_audit.median_pca_angle_deg is not None
    assert vf.normal_audit.median_pca_angle_deg < 10.0
    assert len(levels) >= 1
    assert peak_bytes > 0
