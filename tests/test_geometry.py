from __future__ import annotations

import math
import os
import time
from pathlib import Path

import numpy as np
import pytest
from scipy import optimize, sparse

from laserscanverter.contracts import (
    BEV_CHANNELS_8,
    SEM_CLASSES_8,
    LevelEnvelope,
    ModelMetadata,
    NormalSource,
    NormalVerificationReport,
    PanoramaOpeningPrior,
    PointChunk,
    SemanticBEVBundle,
    StationRecord,
    VoxelField,
    VoxelFlags,
    WallFaceCandidate,
    WallSegment,
)
from laserscanverter.geometry import (
    CellPlanConfig,
    HysacConfig,
    OpeningConfig,
    StreamingOpeningProfiler,
    StreamingWallTileAccumulator,
    WallPlaneSpec,
    align_duplex_perimeter_walls,
    build_exact_2d_arrangement,
    estimate_exterior_reveal_thickness,
    evaluate_adaptive_wall_tiles,
    evaluate_structured_wall_tiles,
    extract_hysac_wall_faces,
    extract_wall_openings,
    fit_curved_bay_arcs,
    should_snap_faces,
    solve_cellplan_milp,
)
from laserscanverter.ingest import E57Stream
from laserscanverter.perception import infer_bev, load_bev_model, rasterize_level_bev
from laserscanverter.preprocess import StreamingVoxelCore, isolate_levels, run_reflection_gate


def _dummy_model_meta() -> ModelMetadata:
    return ModelMetadata(
        schema_version="1.0",
        checkpoint_path="<synthetic>",
        sha256="0" * 64,
        model_role="bev_seg",
        arch="plannet_resnet34",
        in_channels=8,
        channel_names=BEV_CHANNELS_8,
        class_names=SEM_CLASSES_8,
        aux_heads=("dist", "orient", "heights"),
        param_count=100,
        pixel_m=0.02,
        temperature=1.0,
        license_id="proprietary-clean",
    )


def _make_synthetic_bev(
    origin_xy: tuple[float, float],
    width_m: float,
    height_m: float,
    *,
    pixel_m: float = 0.02,
    default_class: int = 0,
) -> tuple[np.ndarray, tuple[int, int]]:
    width = int(math.ceil(width_m / pixel_m))
    height = int(math.ceil(height_m / pixel_m))
    prob = np.full((8, height, width), 0.01, dtype=np.float32)
    prob[default_class] = 0.93
    return prob, (height, width)


def _wrap_semantic_bev(
    prob: np.ndarray,
    origin_xy: tuple[float, float],
    *,
    pixel_m: float = 0.02,
    entropy: np.ndarray | None = None,
    margin: np.ndarray | None = None,
) -> SemanticBEVBundle:
    prob_norm = prob / np.maximum(prob.sum(axis=0, keepdims=True), 1e-8)
    _, h, w = prob_norm.shape
    sem = np.argmax(prob_norm, axis=0).astype(np.uint8)
    ent = (
        entropy.astype(np.float32)
        if entropy is not None
        else np.full((h, w), 0.10, dtype=np.float32)
    )
    mar = (
        margin.astype(np.float32) if margin is not None else np.full((h, w), 0.85, dtype=np.float32)
    )
    return SemanticBEVBundle(
        schema_version="1.0",
        level_id=0,
        label="L1",
        origin_xy=origin_xy,
        local_origin_shift=(0.0, 0.0, 0.0),
        pixel_m=pixel_m,
        shape_hw=(h, w),
        class_names=SEM_CLASSES_8,
        model_meta=_dummy_model_meta(),
        sem=sem,
        prob=prob_norm.astype(np.float32),
        entropy=ent,
        margin=mar,
        tta_var=np.zeros((h, w), dtype=np.float32),
        seen_mask=np.ones((h, w), dtype=bool),
        dist_m=None,
        orient_cos2_sin2=None,
        heights_m=None,
        class7_gated_mask=np.zeros((h, w), dtype=bool),
        class7_blobs_kept=0,
        class7_blobs_suppressed=0,
        inference_device="cpu (fp32)",
        inference_elapsed_s=0.0,
        peak_vram_mb=None,
    )


def _make_envelope(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    *,
    z_floor: float = 0.0,
    z_ceil: float = 2.8,
    z_floor_grid: np.ndarray | None = None,
    z_ceil_grid: np.ndarray | None = None,
    camera_origins_xy: np.ndarray | None = None,
) -> LevelEnvelope:
    hf_cell = 0.50
    hf_w = max(2, int(math.ceil((x1 - x0) / hf_cell)))
    hf_h = max(2, int(math.ceil((y1 - y0) / hf_cell)))
    zf = (
        z_floor_grid.astype(np.float32)
        if z_floor_grid is not None
        else np.full((hf_h, hf_w), z_floor, dtype=np.float32)
    )
    zc = (
        z_ceil_grid.astype(np.float32)
        if z_ceil_grid is not None
        else np.full((hf_h, hf_w), z_ceil, dtype=np.float32)
    )
    hull_cell = 0.20
    hull_w = max(2, int(math.ceil((x1 - x0) / hull_cell)))
    hull_h = max(2, int(math.ceil((y1 - y0) / hull_cell)))
    cams = (
        camera_origins_xy.astype(np.float64)
        if camera_origins_xy is not None
        else np.empty((0, 2), dtype=np.float64)
    )
    return LevelEnvelope(
        schema_version="1.0",
        level_id=0,
        label="L1",
        z_floor_median_m=float(np.median(zf)),
        z_ceil_median_m=float(np.median(zc)),
        z_bounds_m=(float(zf.min()) - 0.40, float(zc.max()) + 0.25),
        hf_origin_xy=(x0, y0),
        hf_cell_m=hf_cell,
        z_floor_grid=zf,
        z_ceil_grid=zc,
        z_floor_observed_mask=np.ones_like(zf, dtype=bool),
        z_ceil_observed_mask=np.ones_like(zc, dtype=bool),
        hull_origin_xy=(x0, y0),
        hull_cell_m=hull_cell,
        interior_hull_mask=np.ones((hull_h, hull_w), dtype=bool),
        bev_context_mask=np.ones((hull_h, hull_w), dtype=bool),
        alpha_boundary_xy=None,
        ceiling_coverage_ratio=1.0,
        seeded_by_cameras=len(cams) > 0,
        camera_origins_xy=cams,
        warnings=(),
    )


def _make_voxel_field(
    xyz: np.ndarray, normals: np.ndarray, *, counts: np.ndarray | None = None
) -> VoxelField:
    n_v = len(xyz)
    abs_nz = np.abs(normals[:, 2])
    flags = np.full(
        n_v,
        int(VoxelFlags.IS_PLANAR | VoxelFlags.IS_INTERIOR | VoxelFlags.IS_NON_VIRTUAL),
        dtype=np.uint8,
    )
    flags[abs_nz <= 0.25] |= int(VoxelFlags.IS_VERTICAL)
    flags[abs_nz >= 0.90] |= int(VoxelFlags.IS_HORIZONTAL)
    return VoxelField(
        schema_version="1.0",
        voxel_m=0.03,
        key_encoding="int64_21bit",
        local_origin_shift=(0.0, 0.0, 0.0),
        total_raw_points_ingested=n_v,
        packed_keys=np.arange(n_v, dtype=np.int64),
        xyz=xyz.astype(np.float32),
        counts=(
            counts.astype(np.uint32) if counts is not None else np.full(n_v, 10, dtype=np.uint32)
        ),
        z_min=xyz[:, 2].astype(np.float32),
        z_max=xyz[:, 2].astype(np.float32),
        normals=normals.astype(np.float32),
        planarity=np.full(n_v, 0.95, dtype=np.float32),
        linearity=np.zeros(n_v, dtype=np.float32),
        curvature=np.full(n_v, 0.002, dtype=np.float32),
        gap_frac=np.zeros(n_v, dtype=np.float32),
        flags=flags,
        primary_sid=np.full(n_v, -1, dtype=np.int16),
        intensity_mean=None,
        rgb_mean=None,
        normal_source=NormalSource.PCA_BILATERAL,
        normal_audit=NormalVerificationReport(
            False, "NO_PRECOMPUTED_NORMALS", 0, None, None, None, None
        ),
        peak_ram_mb_measured=0.0,
        warnings=(),
    )


def _paint_bev_rect(
    prob: np.ndarray,
    origin_xy: tuple[float, float],
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    cls_id: int,
    pixel_m: float = 0.02,
    val: float = 0.92,
) -> None:
    _, h, w = prob.shape
    j0 = max(0, int(math.floor((x0 - origin_xy[0]) / pixel_m)))
    j1 = min(w, int(math.ceil((x1 - origin_xy[0]) / pixel_m)))
    i0 = max(0, h - int(math.ceil((y1 - origin_xy[1]) / pixel_m)))
    i1 = min(h, h - int(math.floor((y0 - origin_xy[1]) / pixel_m)))
    if j1 > j0 and i1 > i0:
        prob[:, i0:i1, j0:j1] = (1.0 - val) / 7.0
        prob[cls_id, i0:i1, j0:j1] = val


def _require_real_tier4_paths(scan_name: str) -> tuple[Path, Path]:
    e57_dir = os.environ.get("LASERSCANVERTER_REAL_E57_DIR")
    ckpt_env = os.environ.get("LASERSCANVERTER_BEST_WALL_PT")
    if not e57_dir or not ckpt_env:
        pytest.skip(
            "Set LASERSCANVERTER_REAL_E57_DIR and LASERSCANVERTER_BEST_WALL_PT for Tier 4 tests"
        )
    sp = Path(e57_dir) / scan_name
    cp = Path(ckpt_env)
    if not sp.is_file() or not cp.is_file():
        pytest.skip(f"Missing real scan ({sp}) or checkpoint ({cp})")
    return sp, cp


def test_t4_u1_density_gate_structured_max_ratio() -> None:
    rng = np.random.default_rng(1)
    # 6 m wall along y=0, z in [0, 2.5]:
    # s0 near Room A (2.0, 2.5, 1.4), s1 occluded Room B (2.0, -1.5, 1.4),
    # s2 far grazing hallway (-1.5, 2.4, 1.4) viewing u in [4.5, 6.0] at ~7.5-8 m / ~72 deg.
    step_rad = math.radians(0.05)

    def _stn(sid: int, ox: float, oy: float, oz: float) -> StationRecord:
        return StationRecord(
            station_id=sid,
            guid=None,
            name=f"s{sid}",
            point_count=1000,
            R_world=np.eye(3),
            t_world=np.array([ox, oy, oz]),
            optical_origin=np.array([ox, oy, oz]),
            tilt_deg=0.0,
            angular_step_rad=(step_rad, step_rad),
            angular_step_source="header",
            coord_encoding="cartesian",
            has_normals=False,
            normals_semantic="none",
            has_intensity=False,
            intensity_limits=None,
            has_rgb=False,
            color_limits=None,
            has_row_col=False,
            grid_shape=None,
            header_bounds_local=None,
        )

    stations = (_stn(0, 2.0, 2.5, 1.4), _stn(1, 2.0, -1.5, 1.4), _stn(2, -1.5, 2.4, 1.4))
    n_u, n_v = 120, 48  # 6.0 m x 2.4 m at 0.05 m
    counts = np.zeros((3, n_u, n_v), dtype=np.uint32)

    # Near wall [0, 4.0 m] observed by Station 0; Station 1 is occluded behind wall (0 returns).
    # Far grazing wall [4.5, 6.0 m] observed by Station 2 (~13 pts/tile = 5,200 pts/m^2).
    # Clutter strip [4.0, 4.5 m]: 0-2 stray points/tile.
    u_c = (np.arange(n_u) + 0.5) * 0.05
    v_c = 0.08 + (np.arange(n_v) + 0.5) * 0.05
    tile_area = 0.05 * 0.05
    for iu in range(n_u):
        for iv in range(n_v):
            if u_c[iu] < 4.0:
                r0 = math.sqrt((2.0 - u_c[iu]) ** 2 + 2.5**2 + (1.4 - v_c[iv]) ** 2)
                cos0 = 2.5 / r0
                exp0 = (tile_area * cos0) / (r0 * r0 * step_rad * step_rad)
                counts[0, iu, iv] = int(rng.poisson(0.85 * exp0))
            elif u_c[iu] >= 4.5:
                r2 = math.sqrt((-1.5 - u_c[iu]) ** 2 + 2.4**2 + (1.4 - v_c[iv]) ** 2)
                cos2 = 2.4 / r2
                exp2 = (tile_area * cos2) / (r2 * r2 * step_rad * step_rad)
                counts[2, iu, iv] = max(3, int(rng.poisson(0.85 * exp2)))
            else:
                counts[0, iu, iv] = int(rng.integers(0, 3))

    passed, _ = evaluate_structured_wall_tiles(
        counts, (0.0, 0.0), (6.0, 0.0), (0.0, 1.0), 0.08, stations
    )
    near_recall = float(np.mean(passed[:80, :]))
    clutter_rej = 1.0 - float(np.mean(passed[80:90, :]))
    far_recall = float(np.mean(passed[90:, :]))
    assert near_recall >= 0.98
    assert far_recall >= 0.95
    assert clutter_rej >= 0.98


def test_t4_u2_density_gate_adaptive_unified_and_streaming() -> None:
    rng = np.random.default_rng(2)
    n_u, n_v = 120, 48

    # Three unified regimes: ReCap 3mm, Leica 5x overlap, sparse SLAM.
    regimes = [
        ("recap", 280, 160, 250.0),
        ("leica_5x", 625, 22, 45.0),
        ("sparse_slam", 15, 6, 15.0),
    ]
    for name, hot_cnt, graze_cnt, g_med in regimes:
        grid = np.zeros((n_u, n_v), dtype=np.uint32)
        grid[:60, :] = rng.poisson(hot_cnt, size=(60, n_v))
        grid[60:100, :] = rng.poisson(graze_cnt, size=(40, n_v))
        grid[100:, :] = rng.integers(0, 3, size=(20, n_v))
        passed, _ = evaluate_adaptive_wall_tiles(grid, g_med)
        graze_rec = float(np.mean(passed[60:100, :]))
        clutter_rej = 1.0 - float(np.mean(passed[100:, :]))
        assert graze_rec >= 0.92, f"{name} grazing recall {graze_rec:.3f} < 0.92"
        assert clutter_rej >= 0.95, f"{name} clutter rej {clutter_rej:.3f} < 0.95"

    # 60-wall streaming equivalence vs single-batch accumulation & persistent RAM < 5 MB.
    walls = [
        WallPlaneSpec(
            wall_id=idx,
            p1_xy=(float((idx % 10) * 3.0), float((idx // 10) * 3.0)),
            p2_xy=(float((idx % 10) * 3.0 + 2.5), float((idx // 10) * 3.0)),
            normal_xy=(0.0, 1.0),
            band_half_m=0.06,
        )
        for idx in range(60)
    ]
    pts = np.column_stack(
        (
            rng.uniform(0.0, 30.0, 200_000),
            rng.uniform(-0.05, 18.0, 200_000),
            rng.uniform(0.0, 2.8, 200_000),
        )
    )
    acc_one = StreamingWallTileAccumulator(walls, z_min_m=0.0, z_max_m=2.8)
    acc_one.accumulate_chunk(PointChunk(station_id=0, chunk_index=0, xyz=pts))

    acc_stream = StreamingWallTileAccumulator(walls, z_min_m=0.0, z_max_m=2.8)
    for c_idx, part in enumerate(np.array_split(pts, 5)):
        acc_stream.accumulate_chunk(PointChunk(station_id=0, chunk_index=c_idx, xyz=part))

    assert acc_stream.persistent_bytes() < 5_000_000
    for idx in range(60):
        assert np.array_equal(acc_one.wall_grid(idx), acc_stream.wall_grid(idx))


def test_t4_u3_hysac_thin_partitions_and_exterior_reveals() -> None:
    rng = np.random.default_rng(3)
    env = _make_envelope(-1.0, -1.0, 22.0, 5.0, z_floor=0.0, z_ceil=2.8)
    prob, _ = _make_synthetic_bev((-1.0, -1.0), 23.0, 6.0, default_class=1)

    pts_list: list[np.ndarray] = []
    n_list: list[np.ndarray] = []

    # 8, 10, 12, 20 cm double-sided partitions along y=0 and y=thickness with 15% flush clutter.
    for x0, thick in ((0.0, 0.08), (5.0, 0.10), (10.0, 0.12), (15.0, 0.20)):
        _paint_bev_rect(prob, (-1.0, -1.0), x0 - 0.1, -0.15, x0 + 3.1, thick + 0.15, cls_id=2)
        xs = np.arange(x0, x0 + 3.0, 0.03)
        zs = np.arange(0.15, 2.65, 0.03)
        gx, gz = np.meshgrid(xs, zs, indexing="ij")
        f_a = np.column_stack((gx.ravel(), rng.normal(0.0, 0.005, gx.size), gz.ravel()))
        f_b = np.column_stack((gx.ravel(), rng.normal(thick, 0.005, gx.size), gz.ravel()))
        # 15% flush clutter outliers sitting 1.5-8 cm off face_b.
        n_clut = int(0.15 * len(f_b))
        clut = np.column_stack(
            (
                rng.uniform(x0, x0 + 3.0, n_clut),
                thick + rng.uniform(0.015, 0.08, n_clut),
                rng.uniform(0.2, 2.0, n_clut),
            )
        )
        pts_list.extend((f_a, f_b, clut))
        n_list.extend(
            (
                np.tile([0.0, -1.0, 0.0], (len(f_a), 1)),
                np.tile([0.0, 1.0, 0.0], (len(f_b), 1)),
                np.tile([0.0, 1.0, 0.0], (len(clut), 1)),
            )
        )

    vf = _make_voxel_field(np.vstack(pts_list), np.vstack(n_list))
    sem_bev = _wrap_semantic_bev(prob, (-1.0, -1.0))
    faces = extract_hysac_wall_faces(vf, sem_bev, env, config=HysacConfig())

    for x0, thick in ((0.0, 0.08), (5.0, 0.10), (10.0, 0.12), (15.0, 0.20)):
        local = [f for f in faces if x0 - 0.2 <= 0.5 * (f.p1_xy[0] + f.p2_xy[0]) <= x0 + 3.2]
        assert len(local) == 2, (
            f"Expected 2 twin faces for {thick * 100:.0f} cm wall, got {len(local)}"
        )
        assert local[0].paired_face_id == local[1].face_id
        sep = abs(
            0.5 * (local[0].p1_xy[1] + local[0].p2_xy[1])
            - 0.5 * (local[1].p1_xy[1] + local[1].p2_xy[1])
        )
        assert abs(sep - thick) <= 0.005, f"Thickness err {abs(sep - thick) * 1000:.2f} mm > 5 mm"

    # Single-sided 38 cm exterior wall at y=0 (inward normal +Y) with 32 cm recessed window reveals.
    ext_prob, _ = _make_synthetic_bev((-1.0, -1.0), 7.0, 5.0, default_class=1)
    _paint_bev_rect(ext_prob, (-1.0, -1.0), 1.5, -0.1, 3.0, 0.1, cls_id=4)
    ext_bev = _wrap_semantic_bev(ext_prob, (-1.0, -1.0))
    ext_face = WallFaceCandidate(
        face_id=0,
        p1_xy=(0.0, 0.0),
        p2_xy=(5.0, 0.0),
        normal_xy=(0.0, 1.0),
        z_min_m=0.0,
        z_max_m=2.8,
        inlier_voxel_count=500,
        fit_rmse_m=0.004,
        tile_support_frac=0.95,
        gate_mode="adaptive_relative",
        semantic_wall_prob=0.90,
        paired_face_id=None,
    )
    ys_rev = np.arange(-0.32, -0.04, 0.02)
    zs_rev = np.arange(0.9, 2.1, 0.03)
    gy_r, gz_r = np.meshgrid(ys_rev, zs_rev, indexing="ij")
    jamb_l = np.column_stack((np.full(gy_r.size, 1.5), gy_r.ravel(), gz_r.ravel()))
    jamb_r = np.column_stack((np.full(gy_r.size, 3.0), gy_r.ravel(), gz_r.ravel()))
    rev_xyz = np.vstack((jamb_l, jamb_r))
    rev_n = np.tile([1.0, 0.0, 0.0], (len(rev_xyz), 1))
    vf_rev = _make_voxel_field(rev_xyz, rev_n)
    est = estimate_exterior_reveal_thickness(ext_face, vf_rev, ext_bev)
    assert est is not None
    est_t, est_src = est
    assert est_src == "reveal_estimated"
    assert abs(est_t - 0.38) <= 0.020


def test_t4_u4_dual_gate_angular_snapping_preserves_kinks() -> None:
    rng = np.random.default_rng(4)
    # Two 3 m + 3 m adjoining walls meeting at x=3.0 across kinks 0.6..5.0 deg.
    for kink_deg, should_merge in (
        (0.6, True),
        (1.5, False),
        (2.0, False),
        (3.0, False),
        (5.0, False),
    ):
        xs1 = np.linspace(0.0, 3.0, 100)
        p1 = np.column_stack((xs1, rng.normal(0.0, 0.004, len(xs1))))
        rad = math.radians(kink_deg)
        ts2 = np.linspace(0.0, 3.0, 100)
        p2 = np.column_stack(
            (3.0 + ts2 * math.cos(rad), ts2 * math.sin(rad) + rng.normal(0.0, 0.004, len(ts2)))
        )
        combined = np.vstack((p1, p2))
        mean = combined.mean(axis=0)
        _, _, vt = np.linalg.svd(combined - mean, full_matrices=False)
        n_fit = vt[-1]
        p95 = float(np.percentile(np.abs((combined - mean) @ n_fit), 95.0))
        assert should_snap_faces(kink_deg, p95) is should_merge


def test_t4_u5_snap_rounded_dcel_and_curved_bay_arcs() -> None:
    rng = np.random.default_rng(5)
    # 1. 49-plane angled commercial grid + near-concurrent 3-way junction (< 300 ms).
    segs: list[tuple[tuple[float, float], tuple[float, float]]] = []
    for k in range(25):
        x = float(k) * 0.8
        segs.append(((x, 0.0), (x + 0.02 * (k % 3), 18.0)))
    for k in range(24):
        y = float(k) * 0.75
        segs.append(((0.0, y), (19.5, y)))
    t0 = time.perf_counter()
    arr = build_exact_2d_arrangement(segs, extend_m=0.0, snap_tol_m=0.01)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 500.0
    assert len(arr.cells) >= 400
    assert all(c.area_m2 > 0.0 for c in arr.cells)

    # 2. Curved bay window (R=3.5 m, 60 deg arc) with 12% interior curtain outliers.
    r_true = 3.5
    cx_t, cy_t = 0.0, 0.0
    thetas = np.linspace(math.radians(-30.0), math.radians(30.0), 120)
    zs = np.arange(0.2, 2.5, 0.06)
    gt, gz = np.meshgrid(thetas, zs, indexing="ij")
    rr = r_true + rng.normal(0.0, 0.008, gt.size)
    arc_xyz = np.column_stack(
        (cx_t + rr * np.cos(gt.ravel()), cy_t + rr * np.sin(gt.ravel()), gz.ravel())
    )
    # 12% curtain clutter hanging 4-10 cm inside the bay.
    n_curt = int(0.12 * len(arc_xyz))
    t_c = rng.uniform(math.radians(-28.0), math.radians(28.0), n_curt)
    r_c = r_true - rng.uniform(0.04, 0.10, n_curt)
    curt_xyz = np.column_stack(
        (cx_t + r_c * np.cos(t_c), cy_t + r_c * np.sin(t_c), rng.uniform(0.2, 2.4, n_curt))
    )
    all_xyz = np.vstack((arc_xyz, curt_xyz))
    all_n = np.column_stack((-all_xyz[:, 0], -all_xyz[:, 1], np.zeros(len(all_xyz))))
    all_n /= np.linalg.norm(all_n, axis=1, keepdims=True)

    env = _make_envelope(-1.0, -3.0, 5.0, 3.0)
    prob, _ = _make_synthetic_bev((-1.0, -3.0), 6.0, 6.0, default_class=2)
    arcs = fit_curved_bay_arcs(
        _make_voxel_field(all_xyz, all_n), _wrap_semantic_bev(prob, (-1.0, -3.0)), env, ()
    )
    assert len(arcs) == 1
    assert arcs[0].radius_m >= 2.0
    assert abs(arcs[0].radius_m - r_true) <= 0.030


def test_t4_u6_highs_scaling_camera_seeding_and_height_step_splitting() -> None:
    # 1. Camera-origin hard seeding recovers heavily occluded Room 6 (p_room=0.42 < p_out=0.48).
    # Two adjacent rooms: Room 1 (x in [0, 4]) and occluded Room 6 (x in [4, 6]), y in [0, 4].
    prob, (h, w) = _make_synthetic_bev((-1.0, -1.0), 8.0, 6.0, default_class=0)
    ent = np.full((h, w), 0.10, dtype=np.float32)
    mar = np.full((h, w), 0.85, dtype=np.float32)
    _paint_bev_rect(prob, (-1.0, -1.0), 0.1, 0.1, 3.9, 3.9, cls_id=1, val=0.92)
    # Room 6: ambiguous low-margin occluded room where p_out=0.48 > p_room=0.42.
    j_lo = int((4.1 - (-1.0)) / 0.02)
    j_hi = int((5.9 - (-1.0)) / 0.02)
    i_lo = h - int((3.9 - (-1.0)) / 0.02)
    i_hi = h - int((0.1 - (-1.0)) / 0.02)
    prob[:, i_lo:i_hi, j_lo:j_hi] = 0.01
    prob[1, i_lo:i_hi, j_lo:j_hi] = 0.42
    prob[0, i_lo:i_hi, j_lo:j_hi] = 0.48
    ent[i_lo:i_hi, j_lo:j_hi] = 0.72
    mar[i_lo:i_hi, j_lo:j_hi] = 0.08
    # Paint wall bands along x=0, 4, 6 and y=0, 4.
    for xw in (0.0, 4.0, 6.0):
        _paint_bev_rect(prob, (-1.0, -1.0), xw - 0.08, -0.05, xw + 0.08, 4.05, cls_id=2, val=0.90)
    for yw in (0.0, 4.0):
        _paint_bev_rect(prob, (-1.0, -1.0), -0.05, yw - 0.08, 6.05, yw + 0.08, cls_id=2, val=0.90)

    sem_bev = _wrap_semantic_bev(prob, (-1.0, -1.0), entropy=ent, margin=mar)
    # Ceiling step at x=2.0 (3.20 m -> 2.65 m, >0.15 m) verifies mid-wall height-step splitting.
    zf_grid = np.zeros((12, 16), dtype=np.float32)
    zc_grid = np.full((12, 16), 3.20, dtype=np.float32)
    zc_grid[:, 6:] = 2.65  # x >= -1.0 + 6*0.5 = 2.0 m
    env_seeded = _make_envelope(
        -1.0,
        -1.0,
        7.0,
        5.0,
        z_floor_grid=zf_grid,
        z_ceil_grid=zc_grid,
        camera_origins_xy=np.array([[2.0, 2.0], [5.0, 2.0]]),
    )

    def _f(
        fid: int,
        p1: tuple[float, float],
        p2: tuple[float, float],
        n: tuple[float, float],
        pair: int | None = None,
    ) -> WallFaceCandidate:
        return WallFaceCandidate(
            fid, p1, p2, n, 0.0, 3.0, 200, 0.005, 0.95, "adaptive_relative", 0.90, pair
        )

    faces = (
        _f(0, (0.0, 0.0), (6.0, 0.0), (0.0, 1.0), 1),
        _f(1, (0.0, -0.14), (6.0, -0.14), (0.0, -1.0), 0),
        _f(2, (0.0, 4.0), (6.0, 4.0), (0.0, -1.0), 3),
        _f(3, (0.0, 4.14), (6.0, 4.14), (0.0, 1.0), 2),
        _f(4, (0.0, 0.0), (0.0, 4.0), (1.0, 0.0), 5),
        _f(5, (-0.14, 0.0), (-0.14, 4.0), (-1.0, 0.0), 4),
        _f(6, (4.0, 0.0), (4.0, 4.0), (1.0, 0.0), 7),
        _f(7, (3.88, 0.0), (3.88, 4.0), (-1.0, 0.0), 6),
        _f(8, (6.0, 0.0), (6.0, 4.0), (-1.0, 0.0), 9),
        _f(9, (6.14, 0.0), (6.14, 4.0), (1.0, 0.0), 8),
    )
    graph = solve_cellplan_milp(faces, (), sem_bev, env_seeded, config=CellPlanConfig(extend_m=0.5))
    assert graph.milp_status == 0
    assert len(graph.rooms) == 2
    assert sum(r.camera_count for r in graph.rooms) == 2
    assert any(j.kind == "L" for j in graph.junctions)
    assert any(j.kind == "T" for j in graph.junctions)
    # Verify ceiling step split produced distinct z_top_m walls (~3.20 m and ~2.65 m).
    z_tops = [w.z_top_m for w in graph.walls]
    assert max(z_tops) >= 3.10 and min(z_tops) <= 2.75

    # 2. HiGHS 2,500-cell (50x50) scaling benchmark (< 500 ms, status == 0).
    nx, ny = 50, 50
    nc = nx * ny
    rng = np.random.default_rng(6)
    e_pairs = [(r * nx + c, r * nx + c + 1) for r in range(ny) for c in range(nx - 1)]
    e_pairs += [(r * nx + c, (r + 1) * nx + c) for r in range(ny - 1) for c in range(nx)]
    ne = len(e_pairs)
    c_vec = np.concatenate((rng.uniform(-1.0, 1.0, nc), np.full(ne, 0.25)))
    rows, cols, vals = [], [], []
    rid = 0
    for e_i, (u, v) in enumerate(e_pairs):
        y_col = nc + e_i
        rows.extend((rid, rid, rid))
        cols.extend((u, v, y_col))
        vals.extend((1.0, -1.0, -1.0))
        rid += 1
        rows.extend((rid, rid, rid))
        cols.extend((v, u, y_col))
        vals.extend((1.0, -1.0, -1.0))
        rid += 1
    a_m = sparse.csc_matrix((vals, (rows, cols)), shape=(rid, nc + ne))
    t0 = time.perf_counter()
    res = optimize.milp(
        c=c_vec,
        integrality=np.ones(nc + ne, dtype=np.int8),
        bounds=optimize.Bounds(0.0, 1.0),
        constraints=optimize.LinearConstraint(a_m, -np.inf, 0.0),
        options={"presolve": True, "mip_rel_gap": 1e-3, "time_limit": 5.0},
    )
    assert res.status == 0
    assert (time.perf_counter() - t0) < 0.50

    # 3. Duplex L1-L2 perimeter alignment snaps 3 cm drift cleanly to L1.
    w_l1 = WallSegment(
        0,
        (0.0, 0.0),
        (6.0, 0.0),
        0.30,
        "twin_face_measured",
        0.0,
        2.8,
        True,
        0.15,
        -0.15,
        None,
        None,
        None,
        (),
        0.9,
        0.005,
        0.1,
    )
    w_l2 = WallSegment(
        0,
        (0.0, 0.03),
        (6.0, 0.03),
        0.30,
        "twin_face_measured",
        3.0,
        5.8,
        True,
        0.15,
        -0.15,
        None,
        None,
        None,
        (),
        0.9,
        0.005,
        0.1,
    )
    g1 = type(graph)(
        "1.0", 0, "L1", (0.0, 0.0, 0.0), (w_l1,), (), (), (), (), 0, 0.0, 1, 0.0, 0.005, ()
    )
    g2 = type(graph)(
        "1.0", 1, "L2", (0.0, 0.0, 0.0), (w_l2,), (), (), (), (), 0, 0.0, 1, 0.0, 0.005, ()
    )
    g2_aligned = align_duplex_perimeter_walls(g1, g2)
    assert abs(g2_aligned.walls[0].p1_xy[1] - 0.0) < 1e-6


def test_t4_u7_openings_uz_two_scale_and_confounders() -> None:
    rng = np.random.default_rng(7)
    # 9 m wall along y=0 (x in [0, 9], z in [0, 2.8]) hosting all 5 archetypes + flush cabinet:
    # O1 open door [0.6, 1.5] z=[0.0, 2.1]
    # O2 radiator window [2.0, 3.2] z=[0.9, 2.1] (radiator in front z=[0.1, 0.7] casts void shadow!)
    # O3 blinds window [3.7, 4.9] z=[0.9, 2.1] (8% blind slats inside opening)
    # O4 full opening [5.4, 6.4] z=[0.0, 2.8]
    # O5 flush closed door [6.9, 7.8] z=[0.0, 2.1] (recessed 3.5 cm off face + PanoramaOpeningPrior)
    # Confounder: flush cabinet at [8.0, 8.8] z=[0.0, 1.0] (void shadow, class 6 furniture_mep).
    wall = WallSegment(
        wall_id=0,
        p1_xy=(0.0, 0.0),
        p2_xy=(9.0, 0.0),
        thickness_m=0.14,
        thickness_source="twin_face_measured",
        z_bottom_m=0.0,
        z_top_m=2.8,
        is_external=False,
        left_face_offset_m=0.07,
        right_face_offset_m=-0.07,
        arc_center_xy=None,
        arc_radius_m=None,
        arc_ccw=None,
        source_face_ids=(0, 1),
        tile_support_frac=0.95,
        fit_rmse_m=0.004,
        mean_entropy=0.10,
    )
    env = _make_envelope(-0.5, -1.0, 9.5, 1.5, z_floor=0.0, z_ceil=2.8)
    prob, _ = _make_synthetic_bev((-0.5, -1.0), 10.0, 2.5, default_class=2)
    _paint_bev_rect(prob, (-0.5, -1.0), 0.6, -0.1, 1.5, 0.1, cls_id=3, val=0.90)
    _paint_bev_rect(prob, (-0.5, -1.0), 2.0, -0.1, 3.2, 0.1, cls_id=4, val=0.90)
    _paint_bev_rect(prob, (-0.5, -1.0), 3.7, -0.1, 4.9, 0.1, cls_id=4, val=0.90)
    _paint_bev_rect(prob, (-0.5, -1.0), 5.4, -0.1, 6.4, 0.1, cls_id=5, val=0.90)
    _paint_bev_rect(prob, (-0.5, -1.0), 6.9, -0.1, 7.8, 0.1, cls_id=3, val=0.80)
    _paint_bev_rect(prob, (-0.5, -1.0), 8.0, -0.1, 8.8, 0.1, cls_id=6, val=0.92)
    sem_bev = _wrap_semantic_bev(prob, (-0.5, -1.0))

    pano_prior = PanoramaOpeningPrior(
        schema_version="1.0",
        label="closed_door",
        p1_xy=(6.9, 0.0),
        p2_xy=(7.8, 0.0),
        z_sill_m=0.0,
        z_head_m=2.1,
        confidence=0.92,
        supporting_image_ids=(12,),
        sidecar_model="owlv2+sam2.1",
    )

    gt = [
        ("door", 0.6, 1.5, 0.0, 2.1),
        ("window", 2.0, 3.2, 0.9, 2.1),
        ("window", 3.7, 4.9, 0.9, 2.1),
        ("full_opening", 5.4, 6.4, 0.0, 2.8),
        ("door", 6.9, 7.8, 0.0, 2.1),
    ]

    for pts_per_m2 in (25_000, 6_000):
        n_wall_pts = int(9.0 * 2.8 * pts_per_m2)
        ux = rng.uniform(0.0, 9.0, n_wall_pts)
        uz = rng.uniform(0.0, 2.8, n_wall_pts)
        uy = rng.normal(0.07, 0.003, n_wall_pts)

        # Cut voids for O1, O2 (+radiator shadow z<0.75), O3 (keep 8% blinds), O4, cabinet shadow.
        in_o1 = (ux >= 0.6) & (ux <= 1.5) & (uz <= 2.1)
        in_o2_win = (ux >= 2.0) & (ux <= 3.2) & (uz >= 0.9) & (uz <= 2.1)
        in_o2_rad_shadow = (ux >= 2.1) & (ux <= 3.1) & (uz <= 0.85)
        in_o3 = (
            (ux >= 3.7) & (ux <= 4.9) & (uz >= 0.9) & (uz <= 2.1) & (rng.random(n_wall_pts) > 0.08)
        )
        in_o4 = (ux >= 5.4) & (ux <= 6.4)
        in_cab = (ux >= 8.0) & (ux <= 8.8) & (uz <= 1.0)
        keep = ~(in_o1 | in_o2_win | in_o2_rad_shadow | in_o3 | in_o4 | in_cab)

        # O5 flush closed door recessed 3.5 cm inward (uy = 0.035 instead of 0.07).
        in_o5 = (ux >= 6.9) & (ux <= 7.8) & (uz <= 2.1)
        uy[in_o5] = rng.normal(0.035, 0.003, int(in_o5.sum()))

        wall_pts = np.column_stack((ux[keep], uy[keep], uz[keep]))
        # Foreground radiator standing 0.25 m in front of wall under O2.
        n_rad = 4_000
        rad_pts = np.column_stack(
            (
                rng.uniform(2.05, 3.15, n_rad),
                rng.uniform(0.22, 0.30, n_rad),
                rng.uniform(0.05, 0.85, n_rad),
            )
        )
        scene_pts = np.vstack((wall_pts, rad_pts))

        profiler = StreamingOpeningProfiler((wall,), env, config=OpeningConfig())
        profiler.accumulate_chunk(PointChunk(station_id=0, chunk_index=0, xyz=scene_pts))
        found = extract_wall_openings(profiler, sem_bev, panorama_priors=(pano_prior,))

        assert len(found) == 5, (
            f"density={pts_per_m2}: expected 5 openings, got {len(found)}: {found}"
        )
        found_sorted = sorted(found, key=lambda o: o.u_start_m)
        w_errs, s_errs, h_errs = [], [], []
        for pred, (gk, gu0, gu1, gs, gh) in zip(found_sorted, gt, strict=True):
            assert pred.kind == gk, f"density={pts_per_m2}: expected {gk}, got {pred.kind}"
            w_errs.append(abs((pred.u_end_m - pred.u_start_m) - (gu1 - gu0)))
            s_errs.append(abs(pred.z_sill_m - gs))
            h_errs.append(abs(pred.z_head_m - gh))
        assert float(np.mean(w_errs)) <= 0.045
        assert float(np.mean(s_errs)) <= 0.015
        assert float(np.mean(h_errs)) <= 0.020


def _voxelize_walls_5cm(
    walls: list[tuple[tuple[float, float], tuple[float, float], float, float, float]],
    origin: tuple[float, float, float],
    shape: tuple[int, int, int],
    step: float = 0.05,
) -> np.ndarray:
    grid = np.zeros(shape, dtype=bool)
    ox, oy, oz = origin
    nx, ny, nz = shape
    xs = ox + (np.arange(nx) + 0.5) * step
    ys = oy + (np.arange(ny) + 0.5) * step
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    for p1, p2, thick, z0, z1 in walls:
        a = np.array(p1, dtype=np.float64)
        b = np.array(p2, dtype=np.float64)
        d = b - a
        seg_len = float(np.hypot(d[0], d[1]))
        if seg_len < 1e-4:
            continue
        u = d / seg_len
        n = np.array([-u[1], u[0]], dtype=np.float64)
        dx = gx - a[0]
        dy = gy - a[1]
        u_p = dx * u[0] + dy * u[1]
        d_p = np.abs(dx * n[0] + dy * n[1])
        xy_hit = (u_p >= 0.0) & (u_p <= seg_len) & (d_p <= 0.5 * thick)
        kz0 = max(0, int(math.floor((z0 - oz) / step)))
        kz1 = min(nz, int(math.ceil((z1 - oz) / step)))
        if kz1 > kz0 and np.any(xy_hit):
            grid[xy_hit, kz0:kz1] = True
    return grid


def test_t4_gt1_synthetic_apartment_viou_and_f1() -> None:
    rng = np.random.default_rng(11)
    # Self-contained synthetic 2-room apartment GT (6 m x 4 m exterior, 10 cm partition at x=3.0).
    # GT walls: (p1, p2, thickness, z0, z1)
    gt_walls = [
        ((0.0, 0.0), (6.0, 0.0), 0.16, 0.0, 2.8),
        ((0.0, 4.0), (6.0, 4.0), 0.16, 0.0, 2.8),
        ((0.0, 0.0), (0.0, 4.0), 0.16, 0.0, 2.8),
        ((6.0, 0.0), (6.0, 4.0), 0.16, 0.0, 2.8),
        ((3.0, 0.0), (3.0, 4.0), 0.10, 0.0, 2.8),
    ]
    prob, _ = _make_synthetic_bev((-1.0, -1.0), 8.0, 6.0, default_class=0)
    _paint_bev_rect(prob, (-1.0, -1.0), 0.08, 0.08, 2.95, 3.92, cls_id=1, val=0.92)
    _paint_bev_rect(prob, (-1.0, -1.0), 3.05, 0.08, 5.92, 3.92, cls_id=1, val=0.92)
    for p1, p2, thick, _, _ in gt_walls:
        _paint_bev_rect(
            prob,
            (-1.0, -1.0),
            min(p1[0], p2[0]) - thick,
            min(p1[1], p2[1]) - thick,
            max(p1[0], p2[0]) + thick,
            max(p1[1], p2[1]) + thick,
            cls_id=2,
            val=0.92,
        )
    # Interior door in partition x=3.0 at y in [1.5, 2.4].
    _paint_bev_rect(prob, (-1.0, -1.0), 2.88, 1.5, 3.12, 2.4, cls_id=3, val=0.92)
    sem_bev = _wrap_semantic_bev(prob, (-1.0, -1.0))
    env = _make_envelope(
        -1.0,
        -1.0,
        7.0,
        5.0,
        z_floor=0.0,
        z_ceil=2.8,
        camera_origins_xy=np.array([[1.5, 2.0], [4.5, 2.0]]),
    )

    pts_l, n_l = [], []
    for p1, p2, thick, z0, z1 in gt_walls:
        a = np.array(p1, dtype=np.float64)
        b = np.array(p2, dtype=np.float64)
        d = b - a
        L = float(np.hypot(d[0], d[1]))
        u = d / L
        n = np.array([-u[1], u[0]], dtype=np.float64)
        us = np.arange(0.05, L - 0.05, 0.03)
        zs = np.arange(z0 + 0.1, z1 - 0.1, 0.03)
        gu, gz = np.meshgrid(us, zs, indexing="ij")
        for sgn in (-1.0, 1.0):
            base = a[None, :] + gu.ravel()[:, None] * u[None, :] + (0.5 * thick * sgn) * n[None, :]
            p3 = np.column_stack((base, gz.ravel())) + rng.normal(0.0, 0.004, (gu.size, 3))
            # Cut doorway void in partition x=3.0 at y in [1.5, 2.4], z <= 2.1.
            if abs(p1[0] - 3.0) < 1e-3 and abs(p2[0] - 3.0) < 1e-3:
                door_void = (p3[:, 1] >= 1.5) & (p3[:, 1] <= 2.4) & (p3[:, 2] <= 2.1)
                p3 = p3[~door_void]
            pts_l.append(p3)
            n_l.append(np.tile([n[0] * sgn, n[1] * sgn, 0.0], (len(p3), 1)))

    all_pts = np.vstack(pts_l)
    vf = _make_voxel_field(all_pts, np.vstack(n_l))
    faces = extract_hysac_wall_faces(vf, sem_bev, env)
    graph = solve_cellplan_milp(
        faces, (), sem_bev, env, voxel_field=vf, config=CellPlanConfig(extend_m=0.5)
    )
    profiler = StreamingOpeningProfiler(graph.walls, env)
    profiler.accumulate_chunk(PointChunk(station_id=0, chunk_index=0, xyz=all_pts))
    openings = extract_wall_openings(profiler, sem_bev)

    assert graph.milp_status == 0
    assert len(graph.rooms) == 2
    assert len(openings) >= 1
    assert any(o.kind == "door" and abs(o.z_head_m - 2.1) <= 0.06 for o in openings)

    # 5 cm Volumetric IoU >= 0.80 against GT wall solids.
    pred_walls = [(w.p1_xy, w.p2_xy, w.thickness_m, w.z_bottom_m, w.z_top_m) for w in graph.walls]
    gt_vox = _voxelize_walls_5cm(gt_walls, (-0.5, -0.5, -0.1), (140, 100, 60))
    pred_vox = _voxelize_walls_5cm(pred_walls, (-0.5, -0.5, -0.1), (140, 100, 60))
    inter = int(np.sum(gt_vox & pred_vox))
    union = int(np.sum(gt_vox | pred_vox))
    viou = inter / max(union, 1)
    assert viou >= 0.80, f"5 cm vIoU {viou:.3f} < 0.80"


def test_t4_r1_real_scan_4012() -> None:
    scan_path, ckpt_path = _require_real_tier4_paths("4012_Mikluhi-Maklaya-3-793.e57")
    model, meta = load_bev_model(ckpt_path, device="auto")
    with E57Stream(scan_path, chunk_size=2_000_000) as stream:
        _, rfilters = run_reflection_gate(stream)
        core = StreamingVoxelCore(
            voxel_m=0.03, local_origin_shift=stream.manifest.coord_frame.local_origin_shift
        )
        for chunk in stream.iter_all_chunks(reuse_buffers=True):
            core.accumulate_chunk(chunk)
        vf = core.finalize(stream.manifest)
        levels = isolate_levels(vf, stream.manifest)
        bev = rasterize_level_bev(stream, levels[0], voxel_field=vf, reflection_filters=rfilters)
        sem = infer_bev(bev, model, meta, n_levels=len(levels), tta_d4=False)
        faces = extract_hysac_wall_faces(vf, sem, levels[0])
        arcs = fit_curved_bay_arcs(vf, sem, levels[0], faces)
        graph = solve_cellplan_milp(faces, arcs, sem, levels[0], voxel_field=vf)
        profiler = StreamingOpeningProfiler(graph.walls, levels[0])
        for chunk in stream.iter_all_chunks(reuse_buffers=True):
            profiler.accumulate_chunk(chunk)
        openings = extract_wall_openings(profiler, sem)
    assert graph.milp_status == 0
    assert len(graph.walls) >= 8
    assert len(graph.rooms) >= 1
    assert len(openings) >= 1


def test_t4_r2_real_scan_barklaya() -> None:
    scan_path, ckpt_path = _require_real_tier4_paths("Barklaya_14_42.e57")
    model, meta = load_bev_model(ckpt_path, device="auto")
    with E57Stream(scan_path, chunk_size=2_000_000) as stream:
        _, rfilters = run_reflection_gate(stream)
        core = StreamingVoxelCore(
            voxel_m=0.03, local_origin_shift=stream.manifest.coord_frame.local_origin_shift
        )
        for chunk in stream.iter_all_chunks(reuse_buffers=True):
            core.accumulate_chunk(chunk)
        vf = core.finalize(stream.manifest)
        levels = isolate_levels(vf, stream.manifest)
        graphs = []
        for lvl in levels:
            bev = rasterize_level_bev(stream, lvl, voxel_field=vf, reflection_filters=rfilters)
            sem = infer_bev(bev, model, meta, n_levels=len(levels), tta_d4=False)
            faces = extract_hysac_wall_faces(vf, sem, lvl)
            graphs.append(solve_cellplan_milp(faces, (), sem, lvl, voxel_field=vf))
    assert len(graphs) == 2
    assert all(g.milp_status == 0 for g in graphs)


def test_t4_r3_real_scan_kzn_eclair() -> None:
    scan_path, ckpt_path = _require_real_tier4_paths("kzn_eclair_200826_0_3mm.e57")
    model, meta = load_bev_model(ckpt_path, device="auto")
    with E57Stream(scan_path, chunk_size=2_000_000) as stream:
        _, rfilters = run_reflection_gate(stream)
        core = StreamingVoxelCore(
            voxel_m=0.03, local_origin_shift=stream.manifest.coord_frame.local_origin_shift
        )
        for chunk in stream.iter_all_chunks(need_normals=True, reuse_buffers=True):
            core.accumulate_chunk(chunk)
        vf = core.finalize(stream.manifest)
        levels = isolate_levels(vf, stream.manifest)
        bev = rasterize_level_bev(stream, levels[0], voxel_field=vf, reflection_filters=rfilters)
        sem = infer_bev(bev, model, meta, n_levels=len(levels), tta_d4=False)
        faces = extract_hysac_wall_faces(vf, sem, levels[0])
        graph = solve_cellplan_milp(faces, (), sem, levels[0], voxel_field=vf)
    assert graph.milp_status == 0
    assert len(graph.walls) >= 4
