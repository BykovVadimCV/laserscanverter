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
    DensityGateConfig,
    HysacConfig,
    OpeningConfig,
    StreamingOpeningProfiler,
    StreamingWallTileAccumulator,
    WallPlaneSpec,
    align_duplex_perimeter_walls,
    build_exact_2d_arrangement,
    build_wall_valid_tile_mask,
    consolidate_wall_centerlines,
    estimate_exterior_reveal_thickness,
    evaluate_adaptive_wall_tiles,
    evaluate_structured_wall_tiles,
    extract_hysac_wall_faces,
    extract_wall_openings,
    fit_curved_bay_arcs,
    should_snap_faces,
    solve_cellplan_milp,
)
from laserscanverter.geometry.cellplan_milp import _extend_segments_to_first_crossing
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
    seen_mask: np.ndarray | None = None,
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
    seen = seen_mask.astype(bool) if seen_mask is not None else np.ones((h, w), dtype=bool)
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
        seen_mask=seen,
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
    assert graph.wall_id_remap
    for wall in graph.walls:
        assert wall.raw_wall_ids
        assert all(wall.wall_id in graph.wall_id_remap[i] for i in wall.raw_wall_ids)
    assert any(len(ids) > 1 for ids in graph.wall_id_remap)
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


def test_t4_u8_valid_tile_mask_excludes_slab_margins_and_openings() -> None:
    prob, _ = _make_synthetic_bev((-0.5, -0.5), 6.0, 1.0, default_class=2)
    # Paint a window opening along x in [2.0, 3.2].
    _paint_bev_rect(prob, (-0.5, -0.5), 2.0, -0.15, 3.2, 0.15, cls_id=4, val=0.88)
    sem_bev = _wrap_semantic_bev(prob, (-0.5, -0.5))

    hf_h, hf_w = 2, 12
    zf_grid = np.zeros((hf_h, hf_w), dtype=np.float32)
    zc_grid = np.full((hf_h, hf_w), 2.8, dtype=np.float32)
    zc_grid[:, 6:] = 3.5  # Right half (x >= 2.5 m) has higher ceiling.
    env = _make_envelope(-0.5, -0.5, 5.5, 0.5, z_floor_grid=zf_grid, z_ceil_grid=zc_grid)

    spec = WallPlaneSpec(
        wall_id=0, p1_xy=(0.0, 0.0), p2_xy=(5.0, 0.0), normal_xy=(0.0, 1.0), band_half_m=0.05
    )
    mask = build_wall_valid_tile_mask(spec, 0.0, 100, 80, env, sem_bev, config=DensityGateConfig())
    assert mask.shape == (100, 80)
    # Bottom floor margin (0.025 m < 0.15 m) excluded everywhere.
    assert not np.any(mask[:, 0])
    # Left half above z = 2.8 - 0.15 = 2.65 m (v >= 56 -> 2.825 m) excluded.
    assert not np.any(mask[:35, 56:])
    # Opening columns (x in [2.05, 3.15] -> u in 41..62) excluded.
    assert not np.any(mask[42:62, :])
    # Solid columns inside local [0.20, 2.55] are active.
    assert np.all(mask[10:35, 5:50])
    assert np.all(mask[70:90, 5:62])


def test_t4_u9_tilted_wall_continuity_and_wide_window_bridging() -> None:
    rng = np.random.default_rng(8)
    theta = math.radians(5.0)
    u_vec = np.array([math.cos(theta), math.sin(theta)], dtype=np.float64)
    n_vec = np.array([-u_vec[1], u_vec[0]], dtype=np.float64)

    us = np.arange(0.05, 5.95, 0.025)
    zs = np.arange(0.15, 2.65, 0.03)
    gu, gz = np.meshgrid(us, zs, indexing="ij")
    u_flat = gu.ravel()
    z_flat = gz.ravel()
    # Cut a 2.5 m full-height glazed opening across u in [1.8, 4.3].
    solid_keep = (u_flat < 1.8) | (u_flat > 4.3)
    u_kept = u_flat[solid_keep]
    z_kept = z_flat[solid_keep]
    xy = u_kept[:, None] * u_vec[None, :] + rng.normal(0.0, 0.002, (len(u_kept), 2))
    pts = np.column_stack((xy, z_kept))
    normals = np.tile([n_vec[0], n_vec[1], 0.0], (len(pts), 1))

    prob, _ = _make_synthetic_bev((-0.5, -0.5), 7.5, 2.0, default_class=1)
    # Paint narrow wall & window strips along the 5-degree tilted wall axis.
    for uk in np.linspace(0.0, 6.0, 300):
        c_xy = uk * u_vec
        cls = 4 if 1.75 <= uk <= 4.35 else 2
        _paint_bev_rect(
            prob,
            (-0.5, -0.5),
            float(c_xy[0]) - 0.08,
            float(c_xy[1]) - 0.08,
            float(c_xy[0]) + 0.08,
            float(c_xy[1]) + 0.08,
            cls_id=cls,
            val=0.90,
        )
    sem_bev = _wrap_semantic_bev(prob, (-0.5, -0.5))
    env = _make_envelope(-0.5, -0.5, 7.0, 1.5, z_floor=0.0, z_ceil=2.8)
    vf = _make_voxel_field(pts, normals)

    faces = extract_hysac_wall_faces(vf, sem_bev, env)
    assert len(faces) == 1
    span = math.hypot(faces[0].p2_xy[0] - faces[0].p1_xy[0], faces[0].p2_xy[1] - faces[0].p1_xy[1])
    assert span >= 5.7


def test_t4_u10_consolidate_one_to_many_twin_absorption_no_slivers() -> None:
    prob, _ = _make_synthetic_bev((-1.0, -1.0), 8.0, 3.0, default_class=1)
    sem_bev = _wrap_semantic_bev(prob, (-1.0, -1.0))

    f0 = WallFaceCandidate(
        0,
        (0.0, 0.0),
        (6.0, 0.0),
        (0.0, -1.0),
        0.0,
        2.8,
        400,
        0.004,
        0.90,
        "adaptive_relative",
        0.90,
        1,
    )
    f1 = WallFaceCandidate(
        1,
        (0.0, 0.12),
        (2.7, 0.12),
        (0.0, 1.0),
        0.0,
        2.8,
        180,
        0.005,
        0.85,
        "adaptive_relative",
        0.90,
        0,
    )
    f2 = WallFaceCandidate(
        2,
        (3.0, 0.12),
        (6.0, 0.12),
        (0.0, 1.0),
        0.0,
        2.8,
        190,
        0.005,
        0.85,
        "adaptive_relative",
        0.90,
        None,
    )
    # Near-duplicate parallel fragment that would create a wall-core sliver if kept separate.
    f3 = WallFaceCandidate(
        3,
        (0.5, 0.10),
        (3.2, 0.10),
        (0.0, 1.0),
        0.0,
        2.8,
        60,
        0.009,
        0.35,
        "adaptive_relative",
        0.85,
        None,
    )

    centerlines = consolidate_wall_centerlines((f0, f1, f2, f3), None, sem_bev)
    assert len(centerlines) == 1
    cl = centerlines[0]
    assert cl.thickness_source == "twin_face_measured"
    assert abs(cl.thickness_m - 0.12) <= 0.01
    span = math.hypot(cl.p2_xy[0] - cl.p1_xy[0], cl.p2_xy[1] - cl.p1_xy[1])
    assert span >= 5.9
    assert {0, 1, 2}.issubset(set(cl.source_face_ids))


def test_t4_u11_edge_costs_outer_clamp_and_unified_soft_anchor() -> None:
    prob, (h, w) = _make_synthetic_bev((-2.0, -2.0), 8.0, 8.0, default_class=0)
    seen = np.zeros((h, w), dtype=bool)
    # Mark strictly interior room [0, 4] x [0, 4] (+ 20 cm wall collar) as seen.
    j0 = int((-0.2 - (-2.0)) / 0.02)
    j1 = int((4.15 - (-2.0)) / 0.02)
    i0 = h - int((4.15 - (-2.0)) / 0.02)
    i1 = h - int((-0.2 - (-2.0)) / 0.02)
    seen[i0:i1, j0:j1] = True

    _paint_bev_rect(prob, (-2.0, -2.0), 0.1, 0.1, 3.9, 3.9, cls_id=1, val=0.88)
    # Perimeter walls (bottom y=0 is 38 cm exterior; left/right are solid walls).
    _paint_bev_rect(prob, (-2.0, -2.0), -0.05, -0.06, 4.05, 0.06, cls_id=2, val=0.88)
    _paint_bev_rect(prob, (-2.0, -2.0), -0.06, -0.05, 0.06, 4.05, cls_id=2, val=0.88)
    _paint_bev_rect(prob, (-2.0, -2.0), 3.94, -0.05, 4.06, 4.05, cls_id=2, val=0.88)
    _paint_bev_rect(prob, (-2.0, -2.0), -0.05, 3.94, 2.02, 4.06, cls_id=2, val=0.88)
    # Top-right bay [2.0, 4.0] at y=4.0 is an open doorway/window with zero HYSAC support.
    _paint_bev_rect(prob, (-2.0, -2.0), 2.02, 3.92, 3.98, 4.08, cls_id=3, val=0.65)
    # Cluttered middle partition x=2.0 and interior class-6 cabinet line at x=1.0.
    _paint_bev_rect(prob, (-2.0, -2.0), 1.94, 0.05, 2.06, 3.95, cls_id=2, val=0.65)
    _paint_bev_rect(prob, (-2.0, -2.0), 0.94, 0.10, 1.06, 3.90, cls_id=6, val=0.88)

    sem_bev = _wrap_semantic_bev(prob, (-2.0, -2.0), seen_mask=seen)
    # Empty camera_origins_xy simulates a unified_merged scan requiring soft anchors + outer clamp.
    env_unified = _make_envelope(-2.0, -2.0, 6.0, 6.0, camera_origins_xy=np.empty((0, 2)))

    # Bottom exterior face at y=0.0 shifts behind inner face to centerline y=-0.175.
    faces = (
        WallFaceCandidate(
            0,
            (0.0, 0.0),
            (4.0, 0.0),
            (0.0, 1.0),
            0.0,
            2.8,
            300,
            0.005,
            0.85,
            "adaptive_relative",
            0.85,
            None,
        ),
        WallFaceCandidate(
            1,
            (0.0, 4.0),
            (2.0, 4.0),
            (0.0, -1.0),
            0.0,
            2.8,
            200,
            0.005,
            0.85,
            "adaptive_relative",
            0.85,
            None,
        ),
        WallFaceCandidate(
            2,
            (0.0, 0.0),
            (0.0, 4.0),
            (1.0, 0.0),
            0.0,
            2.8,
            300,
            0.005,
            0.85,
            "adaptive_relative",
            0.85,
            3,
        ),
        WallFaceCandidate(
            3,
            (-0.16, 0.0),
            (-0.16, 4.0),
            (-1.0, 0.0),
            0.0,
            2.8,
            300,
            0.005,
            0.85,
            "adaptive_relative",
            0.85,
            2,
        ),
        WallFaceCandidate(
            4,
            (4.0, 0.0),
            (4.0, 4.0),
            (-1.0, 0.0),
            0.0,
            2.8,
            300,
            0.005,
            0.85,
            "adaptive_relative",
            0.85,
            5,
        ),
        WallFaceCandidate(
            5,
            (4.16, 0.0),
            (4.16, 4.0),
            (1.0, 0.0),
            0.0,
            2.8,
            300,
            0.005,
            0.85,
            "adaptive_relative",
            0.85,
            4,
        ),
        # Cluttered interior partition (moderate p_wall=0.65, low HYSAC=0.30).
        WallFaceCandidate(
            6,
            (1.94, 0.0),
            (1.94, 4.0),
            (-1.0, 0.0),
            0.0,
            2.8,
            120,
            0.010,
            0.30,
            "adaptive_relative",
            0.65,
            7,
        ),
        WallFaceCandidate(
            7,
            (2.06, 0.0),
            (2.06, 4.0),
            (1.0, 0.0),
            0.0,
            2.8,
            120,
            0.010,
            0.25,
            "adaptive_relative",
            0.65,
            6,
        ),
        # Flush cabinet line at x=1.0 (inside prob[6], low prob[2]).
        WallFaceCandidate(
            8,
            (0.95, 0.0),
            (0.95, 4.0),
            (-1.0, 0.0),
            0.0,
            2.8,
            100,
            0.010,
            0.30,
            "adaptive_relative",
            0.45,
            9,
        ),
        WallFaceCandidate(
            9,
            (1.05, 0.0),
            (1.05, 4.0),
            (1.0, 0.0),
            0.0,
            2.8,
            100,
            0.010,
            0.30,
            "adaptive_relative",
            0.45,
            8,
        ),
        # Outer unseen bbox stub enclosure extending over seen=False zone (x in [4.08, 5.5]).
        WallFaceCandidate(
            10,
            (5.5, -0.2),
            (5.5, 4.2),
            (-1.0, 0.0),
            0.0,
            2.8,
            80,
            0.01,
            0.80,
            "adaptive_relative",
            0.85,
            11,
        ),
        WallFaceCandidate(
            11,
            (5.64, -0.2),
            (5.64, 4.2),
            (1.0, 0.0),
            0.0,
            2.8,
            80,
            0.01,
            0.80,
            "adaptive_relative",
            0.85,
            10,
        ),
        WallFaceCandidate(
            12,
            (4.0, -0.175),
            (5.6, -0.175),
            (0.0, 1.0),
            0.0,
            2.8,
            80,
            0.01,
            0.80,
            "adaptive_relative",
            0.85,
            13,
        ),
        WallFaceCandidate(
            13,
            (4.0, -0.32),
            (5.6, -0.32),
            (0.0, -1.0),
            0.0,
            2.8,
            80,
            0.01,
            0.80,
            "adaptive_relative",
            0.85,
            12,
        ),
    )

    diag: list[tuple[tuple[float, float], tuple[float, float], float]] = []
    selection: dict[str, object] = {}
    graph = solve_cellplan_milp(
        faces,
        (),
        sem_bev,
        env_unified,
        config=CellPlanConfig(),
        edge_diagnostics=diag,
        selection_diagnostics=selection,
    )
    # The compact diagnostic is JSON-serializable and distinguishes inactive
    # semantic/geometry proposals from wall edges selected by the optimizer.
    import json

    decoded = json.loads(json.dumps(selection, allow_nan=False))
    assert len(decoded["edges"]) == len(diag)
    assert any(edge["selected_by_solver"] for edge in decoded["edges"])
    assert any(not edge["selected_after_cleanup"] for edge in decoded["edges"])
    assert all("source_face_ids" in edge for edge in decoded["edges"])
    assert graph.milp_status == 0
    assert len(graph.rooms) == 2
    assert 17.5 <= sum(r.area_m2 for r in graph.rooms) <= 19.0

    def _diag_cost(tx: float, ty: float, tol_x: float = 0.15, tol_y: float = 0.15) -> float:
        matches = [
            cost
            for p0, p1, cost in diag
            if abs(0.5 * (p0[0] + p1[0]) - tx) < tol_x and abs(0.5 * (p0[1] + p1[1]) - ty) < tol_y
        ]
        assert matches, f"missing diagnostic edge near ({tx}, {ty})"
        return float(matches[0])

    # Partition x=2.0, 35 cm wall y=-0.175, and zero-HYSAC doorway all get c_edge < 0.
    assert _diag_cost(2.0, 2.0) < 0.0
    assert _diag_cost(0.5, -0.175, tol_x=0.30, tol_y=0.05) < 0.0
    assert _diag_cost(3.0, 4.175, tol_x=0.30, tol_y=0.05) < 0.0
    # Cabinet line x=1.0 gets positive cost and stays OFF.
    assert _diag_cost(1.0, 2.0, tol_x=0.05, tol_y=0.50) > 0.0
    assert not any(
        abs(0.5 * (w.p1_xy[0] + w.p2_xy[0]) - 1.0) < 0.15 and abs(w.p1_xy[0] - w.p2_xy[0]) < 0.1
        for w in graph.walls
    )


def test_t4_u12_extend_segments_to_first_crossing_and_bridging() -> None:
    prob, _ = _make_synthetic_bev((-1.0, -3.0), 8.0, 8.0, default_class=1)
    # 3.0 m wide glazed opening between x=1.0 and x=4.0 at y=4.0.
    _paint_bev_rect(prob, (-1.0, -3.0), 1.0, 3.90, 4.0, 4.10, cls_id=4, val=0.88)
    # Furniture prob[6] filling a 1.5 m collinear gap at y=-2.0.
    _paint_bev_rect(prob, (-1.0, -3.0), 1.0, -2.10, 2.5, -1.90, cls_id=6, val=0.88)
    sem_bev = _wrap_semantic_bev(prob, (-1.0, -3.0))
    env = _make_envelope(-1.0, -3.0, 7.0, 5.0)
    cfg = CellPlanConfig()

    segs = (
        ((0.0, 0.0), (3.5, 0.0)),  # L-corner missing 0.5 m to x=4.0
        ((4.0, 0.4), (4.0, 3.6)),  # vertical wall meeting both y=0 and y=4
        ((0.0, 4.0), (1.0, 4.0)),  # left of 3.0 m glazed opening
        ((4.0, 4.0), (5.0, 4.0)),  # right of 3.0 m glazed opening
        ((0.0, -2.0), (1.0, -2.0)),  # collinear 1.5 m gap left
        ((2.5, -2.0), (4.0, -2.0)),  # collinear 1.5 m gap right
    )
    ext = _extend_segments_to_first_crossing(
        segs,
        [0.15] * len(segs),
        [None] * len(segs),
        sem_bev,
        env,
        cfg,
    )
    # Seg 0 stopped cleanly near crossing x=4.0 (not extending blindly by 0.80 m to 4.30 m).
    assert 3.98 <= ext[0][1][0] <= 4.05
    # Seg 2 bridged the 3.0 m glazed opening to reach x=4.0.
    assert ext[2][1][0] >= 3.85
    # Seg 4 bridged the 1.5 m collinear gap across class-6 occlusion to reach x=2.5.
    assert ext[4][1][0] >= 2.45


def test_t4_u13_reveal_rejects_crosswall_and_caps_thickness() -> None:
    from laserscanverter.geometry.hysac_fit import HysacConfig

    prob_cw, _ = _make_synthetic_bev((-1.0, -1.5), 6.0, 4.0, default_class=1)
    _paint_bev_rect(prob_cw, (-1.0, -1.5), 1.0, -0.1, 2.5, 0.1, cls_id=4, val=0.90)
    sem_bev = _wrap_semantic_bev(prob_cw, (-1.0, -1.5))

    gy_rev, gz_rev = np.meshgrid(np.linspace(-0.40, -0.05, 12), np.linspace(0.8, 2.0, 10))
    jamb_l = np.column_stack((np.full(gy_rev.size, 1.0), gy_rev.ravel(), gz_rev.ravel()))
    jamb_r = np.column_stack((np.full(gy_rev.size, 2.5), gy_rev.ravel(), gz_rev.ravel()))
    # Cross-wall continuing deeper than reveal_max_depth_m (-0.80..-0.47 m) at the same jamb u.
    gy_deep, gz_deep = np.meshgrid(np.linspace(-0.80, -0.47, 14), np.linspace(0.5, 2.2, 12))
    deep_cw = np.column_stack((np.full(gy_deep.size, 1.0), gy_deep.ravel(), gz_deep.ravel()))

    pts_cw = np.vstack((jamb_l, jamb_r, deep_cw))
    norms_cw = np.vstack(
        (
            np.tile([1.0, 0.0, 0.0], (len(jamb_l), 1)),
            np.tile([-1.0, 0.0, 0.0], (len(jamb_r), 1)),
            np.tile([1.0, 0.0, 0.0], (len(deep_cw), 1)),
        )
    )
    face = WallFaceCandidate(
        0,
        (0.0, 0.0),
        (4.0, 0.0),
        (0.0, 1.0),
        0.0,
        2.8,
        400,
        0.005,
        0.90,
        "adaptive_relative",
        0.9,
        None,
    )
    assert (
        estimate_exterior_reveal_thickness(
            face, _make_voxel_field(pts_cw, norms_cw), sem_bev, config=HysacConfig()
        )
        is None
    )

    # Without deep cross-wall continuation, 0.43 m jamb caps at reveal_max_thickness_m.
    gy_tall, gz_tall = np.meshgrid(np.linspace(-0.44, -0.05, 14), np.linspace(0.8, 2.0, 12))
    tall_l = np.column_stack((np.full(gy_tall.size, 1.0), gy_tall.ravel(), gz_tall.ravel()))
    tall_r = np.column_stack((np.full(gy_tall.size, 2.5), gy_tall.ravel(), gz_tall.ravel()))
    pts_ok = np.vstack((tall_l, tall_r))
    norms_ok = np.vstack(
        (
            np.tile([1.0, 0.0, 0.0], (len(tall_l), 1)),
            np.tile([-1.0, 0.0, 0.0], (len(tall_r), 1)),
        )
    )
    est = estimate_exterior_reveal_thickness(
        face, _make_voxel_field(pts_ok, norms_ok), sem_bev, config=HysacConfig()
    )
    assert est is not None
    assert est[1] == "reveal_estimated"
    assert est[0] <= HysacConfig().reveal_max_thickness_m + 1e-6


def test_t4_u14_consolidate_interior_thickness_union_and_kink_preservation() -> None:
    prob, _ = _make_synthetic_bev((-1.0, -1.5), 10.0, 8.0, default_class=1)
    # Outside strip below y=-0.05 for exterior perimeter wall reveal estimation.
    _paint_bev_rect(prob, (-1.0, -1.5), -0.9, -1.4, 8.9, -0.05, cls_id=0, val=0.92)
    _paint_bev_rect(prob, (-1.0, -1.5), 1.0, -0.1, 2.2, 0.1, cls_id=4, val=0.90)
    sem_bev = _wrap_semantic_bev(prob, (-1.0, -1.5))

    gy_r, gz_r = np.meshgrid(np.linspace(-0.34, -0.05, 12), np.linspace(0.8, 2.0, 10))
    jamb_l = np.column_stack((np.full(gy_r.size, 1.0), gy_r.ravel(), gz_r.ravel()))
    jamb_r = np.column_stack((np.full(gy_r.size, 2.2), gy_r.ravel(), gz_r.ravel()))
    vf_rev = _make_voxel_field(
        np.vstack((jamb_l, jamb_r)),
        np.vstack(
            (
                np.tile([1.0, 0.0, 0.0], (len(jamb_l), 1)),
                np.tile([-1.0, 0.0, 0.0], (len(jamb_r), 1)),
            )
        ),
    )

    ext_face = WallFaceCandidate(
        0,
        (0.0, 0.0),
        (6.0, 0.0),
        (0.0, 1.0),
        0.0,
        2.8,
        500,
        0.004,
        0.92,
        "adaptive_relative",
        0.9,
        None,
    )
    # Unpaired interior partition face at x=3.0 (normal +X, scanned room behind at x=2.70).
    int_face = WallFaceCandidate(
        1,
        (3.0, 0.5),
        (3.0, 5.5),
        (1.0, 0.0),
        0.0,
        2.8,
        400,
        0.004,
        0.88,
        "adaptive_relative",
        0.9,
        None,
    )
    # Two collinear doorway fragments at y=4.0 with 0.9 m doorway gap -> merged & union-extended.
    frag_a = WallFaceCandidate(
        2,
        (0.0, 4.0),
        (1.5, 4.0),
        (0.0, 1.0),
        0.0,
        2.8,
        200,
        0.004,
        0.90,
        "adaptive_relative",
        0.9,
        None,
    )
    frag_b = WallFaceCandidate(
        3,
        (2.4, 4.0),
        (4.0, 4.0),
        (0.0, 1.0),
        0.0,
        2.8,
        200,
        0.004,
        0.90,
        "adaptive_relative",
        0.9,
        None,
    )
    # 3.0 deg kink non-overlapping pair along y=2.0 -> must stay 2 separate centerlines.
    kink_a = WallFaceCandidate(
        4,
        (0.0, 2.0),
        (2.0, 2.0),
        (0.0, 1.0),
        0.0,
        2.8,
        200,
        0.004,
        0.90,
        "adaptive_relative",
        0.9,
        None,
    )
    rad3 = math.radians(3.0)
    kink_b = WallFaceCandidate(
        5,
        (2.4, 2.0),
        (2.4 + 2.0 * math.cos(rad3), 2.0 + 2.0 * math.sin(rad3)),
        (-math.sin(rad3), math.cos(rad3)),
        0.0,
        2.8,
        200,
        0.004,
        0.90,
        "adaptive_relative",
        0.9,
        None,
    )

    cls = consolidate_wall_centerlines(
        (ext_face, int_face, frag_a, frag_b, kink_a, kink_b),
        vf_rev,
        sem_bev,
        default_interior_thickness_m=0.12,
    )
    by_fid = {fid: cl for cl in cls for fid in cl.source_face_ids}
    assert by_fid[0].thickness_source == "reveal_estimated"
    assert abs(by_fid[1].thickness_m - 0.12) <= 1e-6
    assert by_fid[2] is by_fid[3]
    y4_span = math.hypot(
        by_fid[2].p2_xy[0] - by_fid[2].p1_xy[0], by_fid[2].p2_xy[1] - by_fid[2].p1_xy[1]
    )
    assert y4_span >= 3.95
    assert by_fid[4] is not by_fid[5]


def test_t4_u15_cellplan_drops_floating_edges_bridges_rail_and_step_jog() -> None:
    from laserscanverter.geometry.cellplan_milp import CellPlanConfig, _append_step_jog_connectors

    # 1) Floating spur stays OFF via y_e <= x_cl + x_cr while 4.6 m rail gap bridges & closes.
    prob, _ = _make_synthetic_bev((-2.0, -2.0), 12.0, 8.0, default_class=0)
    _paint_bev_rect(prob, (-2.0, -2.0), 0.12, 0.12, 7.88, 3.88, cls_id=1, val=0.92)
    _paint_bev_rect(prob, (-2.0, -2.0), -0.06, -0.06, 8.06, 0.06, cls_id=2, val=0.90)
    _paint_bev_rect(prob, (-2.0, -2.0), -0.06, 3.94, 1.56, 4.06, cls_id=2, val=0.90)
    _paint_bev_rect(prob, (-2.0, -2.0), 6.14, 3.94, 8.06, 4.06, cls_id=2, val=0.90)
    _paint_bev_rect(prob, (-2.0, -2.0), -0.06, 0.0, 0.06, 4.0, cls_id=2, val=0.90)
    _paint_bev_rect(prob, (-2.0, -2.0), 7.94, 0.0, 8.06, 4.0, cls_id=2, val=0.90)
    # Floating structure completely outside room in y in [-1.5, -0.8].
    _paint_bev_rect(prob, (-2.0, -2.0), 2.0, -1.3, 5.0, -1.1, cls_id=2, val=0.95)
    sem_bev = _wrap_semantic_bev(prob, (-2.0, -2.0))
    env = _make_envelope(-2.0, -2.0, 10.0, 6.0)

    faces = (
        WallFaceCandidate(
            0,
            (0.0, 0.0),
            (8.0, 0.0),
            (0.0, 1.0),
            0.0,
            2.8,
            400,
            0.005,
            0.90,
            "adaptive_relative",
            0.9,
            None,
        ),
        WallFaceCandidate(
            1,
            (0.0, 4.0),
            (1.5, 4.0),
            (0.0, -1.0),
            0.0,
            2.8,
            120,
            0.005,
            0.90,
            "adaptive_relative",
            0.9,
            None,
        ),
        WallFaceCandidate(
            2,
            (6.2, 4.0),
            (8.0, 4.0),
            (0.0, -1.0),
            0.0,
            2.8,
            120,
            0.005,
            0.90,
            "adaptive_relative",
            0.9,
            None,
        ),
        WallFaceCandidate(
            3,
            (0.0, 0.0),
            (0.0, 4.0),
            (1.0, 0.0),
            0.0,
            2.8,
            300,
            0.005,
            0.90,
            "adaptive_relative",
            0.9,
            None,
        ),
        WallFaceCandidate(
            4,
            (8.0, 0.0),
            (8.0, 4.0),
            (-1.0, 0.0),
            0.0,
            2.8,
            300,
            0.005,
            0.90,
            "adaptive_relative",
            0.9,
            None,
        ),
        WallFaceCandidate(
            5,
            (2.0, -1.2),
            (5.0, -1.2),
            (0.0, 1.0),
            0.0,
            2.8,
            250,
            0.005,
            0.90,
            "adaptive_relative",
            0.9,
            None,
        ),
    )
    graph = solve_cellplan_milp(faces, (), sem_bev, env, config=CellPlanConfig())
    assert graph.milp_status == 0
    assert len(graph.rooms) == 1
    assert 25.0 <= graph.rooms[0].area_m2 <= 38.0
    assert all(0.5 * (w.p1_xy[1] + w.p2_xy[1]) >= -0.30 for w in graph.walls)

    # 2) _append_step_jog_connectors adds 0.02 m overshoot connector and deduplicates within 0.15 m.
    segs_jog = [((0.0, 0.0), (2.0, 0.0)), ((2.15, 0.35), (4.0, 0.35))]
    ext_jog, conns = _append_step_jog_connectors(
        segs_jog, [0.15, 0.15], [None, None], CellPlanConfig()
    )
    assert len(conns) == 1
    assert len(ext_jog) == 3
    c_p1, c_p2 = ext_jog[2]
    expected_d = math.hypot(2.15 - 2.0, 0.35 - 0.0)
    assert abs(math.hypot(c_p2[0] - c_p1[0], c_p2[1] - c_p1[1]) - (expected_d + 0.04)) <= 1e-6


def test_t4_u16_openings_uz_room_heights_strip_sem_and_ext_phys_window() -> None:
    from laserscanverter.geometry.openings_uz import OpeningConfig

    rng = np.random.default_rng(88)
    wall = WallSegment(
        wall_id=0,
        p1_xy=(0.0, 0.0),
        p2_xy=(5.5, 0.0),
        thickness_m=0.35,
        thickness_source="reveal_estimated",
        z_bottom_m=0.0,
        z_top_m=2.7,
        is_external=True,
        left_face_offset_m=0.175,
        right_face_offset_m=-0.175,
        arc_center_xy=None,
        arc_radius_m=None,
        arc_ccw=None,
        source_face_ids=(0,),
        tile_support_frac=0.90,
        fit_rmse_m=0.005,
        mean_entropy=0.10,
    )
    # Build an envelope where centerline (y=0) reads elevated 0.65 m concrete window sill,
    # while interior_hull_mask room side (y >= 0.25) reads true room floor 0.00 m / ceil 2.70 m.
    env = _make_envelope(-1.0, -1.0, 7.0, 2.5, z_floor=0.0, z_ceil=2.7)
    hf_h, hf_w = env.z_floor_grid.shape
    hull_h, hull_w = env.interior_hull_mask.shape
    hull_mask = np.zeros((hull_h, hull_w), dtype=bool)
    for r_i in range(hull_h):
        y_w = env.hull_origin_xy[1] + (r_i + 0.5) * env.hull_cell_m
        if y_w >= 0.20:
            hull_mask[r_i, :] = True
    sill_floor = env.z_floor_grid.copy()
    for r_i in range(hf_h):
        y_w = env.hf_origin_xy[1] + (r_i + 0.5) * env.hf_cell_m
        if abs(y_w) <= 0.22:
            sill_floor[r_i, :] = 0.65
    from dataclasses import replace

    env = replace(env, z_floor_grid=sill_floor, interior_hull_mask=hull_mask)

    prob, _ = _make_synthetic_bev((-1.0, -1.0), 7.5, 3.5, default_class=2)
    # W1 in u=[0.5, 1.7] with semantic label shifted 0.14 m inside wall half-band (not on y=0).
    _paint_bev_rect(prob, (-1.0, -1.0), 0.5, 0.10, 1.7, 0.18, cls_id=4, val=0.88)
    # W2 in u=[2.3, 3.5] has NO semantic label (sem==wall); G3 in [4.0, 4.9] hits floor.
    sem_bev = _wrap_semantic_bev(prob, (-1.0, -1.0))

    n_pts = 45_000
    ux = rng.uniform(0.0, 5.5, n_pts)
    uz = rng.uniform(0.0, 2.7, n_pts)
    uy = rng.normal(0.16, 0.003, n_pts)
    w1_void = (ux >= 0.5) & (ux <= 1.7) & (uz >= 0.70) & (uz <= 2.10)
    w2_void = (ux >= 2.3) & (ux <= 3.5) & (uz >= 0.75) & (uz <= 2.15)
    g3_void = (ux >= 4.0) & (ux <= 4.9) & (uz <= 2.00)
    keep = ~(w1_void | w2_void | g3_void)
    xyz = np.column_stack((ux[keep], uy[keep], uz[keep]))

    cfg = OpeningConfig()
    profiler = StreamingOpeningProfiler((wall,), env, config=cfg)
    profiler.accumulate_chunk(PointChunk(station_id=0, chunk_index=0, xyz=xyz))
    openings = extract_wall_openings(profiler, sem_bev, config=cfg)

    assert len(openings) == 2
    assert all(op.kind == "window" for op in openings)
    assert abs(openings[0].u_start_m - 0.50) <= 0.10
    assert abs(openings[1].u_start_m - 2.30) <= 0.10
    assert openings[1].confidence >= cfg.ext_window_phys_conf - 1e-6


def test_t4_u17_twin_pair_validation_and_multi_depth_interior_probe() -> None:
    from laserscanverter.geometry.hysac_fit import HysacConfig, _pair_twin_faces

    cfg = HysacConfig()

    # 1a) 0.38 m exterior wall + balcony face with unseen outer side must NOT pair.
    prob_b, (hb, wb) = _make_synthetic_bev((-1.0, -2.0), 8.0, 5.0, default_class=0)
    seen_b = np.zeros((hb, wb), dtype=bool)
    i_lo = hb - int((3.0 - (-2.0)) / 0.02)
    i_hi = hb - int((-0.10 - (-2.0)) / 0.02)
    seen_b[i_lo:i_hi, :] = True
    _paint_bev_rect(prob_b, (-1.0, -2.0), -0.5, 0.05, 6.5, 2.9, cls_id=1, val=0.90)
    _paint_bev_rect(prob_b, (-1.0, -2.0), -0.5, -0.42, 6.5, 0.04, cls_id=2, val=0.90)
    sem_balc = _wrap_semantic_bev(prob_b, (-1.0, -2.0), seen_mask=seen_b)
    raw_balc = [
        {"p1_xy": (0.0, 0.0), "p2_xy": (4.0, 0.0), "normal_xy": (0.0, 1.0)},
        {"p1_xy": (0.0, -0.38), "p2_xy": (4.0, -0.38), "normal_xy": (0.0, -1.0)},
    ]
    assert _pair_twin_faces(raw_balc, sem_balc, cfg) == {}

    # 1b) 0.30 m hollow niche with room pixels in the middle must NOT pair.
    prob_n, _ = _make_synthetic_bev((-1.0, -1.0), 8.0, 4.0, default_class=1)
    sem_niche = _wrap_semantic_bev(prob_n, (-1.0, -1.0))
    raw_niche = [
        {"p1_xy": (0.0, 0.0), "p2_xy": (4.0, 0.0), "normal_xy": (0.0, -1.0)},
        {"p1_xy": (0.0, 0.30), "p2_xy": (4.0, 0.30), "normal_xy": (0.0, 1.0)},
    ]
    assert _pair_twin_faces(raw_niche, sem_niche, cfg) == {}

    # 1c) Double-sided 0.32 m interior masonry wall (solid core + rooms outside) MUST pair.
    prob_m, _ = _make_synthetic_bev((-1.0, -1.5), 8.0, 5.0, default_class=1)
    _paint_bev_rect(prob_m, (-1.0, -1.5), -0.2, -0.04, 5.2, 0.36, cls_id=2, val=0.90)
    sem_int = _wrap_semantic_bev(prob_m, (-1.0, -1.5))
    raw_int = [
        {"p1_xy": (0.0, 0.0), "p2_xy": (4.0, 0.0), "normal_xy": (0.0, -1.0)},
        {"p1_xy": (0.0, 0.32), "p2_xy": (4.0, 0.32), "normal_xy": (0.0, 1.0)},
    ]
    assert _pair_twin_faces(raw_int, sem_int, cfg) == {0: 1, 1: 0}

    # 2) Thick 0.40 m unpaired interior spine identified via multi-depth probe (0.30, 0.55, 0.80).
    prob_s, _ = _make_synthetic_bev((-1.0, -1.0), 8.0, 6.0, default_class=1)
    # Wall masonry spans x in [2.45, 3.05], so -0.30*n hits x=2.70 (wall), -0.80 hits x=2.20 (room).
    _paint_bev_rect(prob_s, (-1.0, -1.0), 2.45, 0.0, 3.05, 5.0, cls_id=2, val=0.92)
    sem_spine = _wrap_semantic_bev(prob_s, (-1.0, -1.0))
    spine_face = WallFaceCandidate(
        0,
        (3.0, 0.5),
        (3.0, 4.5),
        (1.0, 0.0),
        0.0,
        2.8,
        300,
        0.004,
        0.88,
        "adaptive_relative",
        0.9,
        None,
    )
    cls_spine = consolidate_wall_centerlines(
        (spine_face,), None, sem_spine, config=cfg, default_interior_thickness_m=0.12
    )
    assert len(cls_spine) == 1
    assert abs(cls_spine[0].thickness_m - 0.12) <= 1e-6


def test_t4_u18_ceil_rescue_admits_structural_wall_rejects_low_counter() -> None:
    from laserscanverter.geometry.hysac_fit import HysacConfig

    rng = np.random.default_rng(109)
    env = _make_envelope(-1.0, -1.0, 9.0, 5.0, z_floor=0.0, z_ceil=2.8)
    prob, _ = _make_synthetic_bev((-1.0, -1.0), 10.0, 6.0, default_class=6)
    sem_bev = _wrap_semantic_bev(prob, (-1.0, -1.0))

    # Full-height floor-to-ceiling partition at y=1.0 (0.05..2.75 m) mislabeled class 6.
    xs_w = np.arange(0.2, 3.2, 0.04)
    zs_w = np.arange(0.05, 2.75, 0.04)
    gx_w, gz_w = np.meshgrid(xs_w, zs_w, indexing="ij")
    wall_pts = np.column_stack((gx_w.ravel(), rng.normal(1.0, 0.003, gx_w.size), gz_w.ravel()))
    # 1.4 m tall counter at y=3.0 (0.05..1.40 m) also labeled class 6 -> must be rejected.
    xs_c = np.arange(0.2, 3.2, 0.04)
    zs_c = np.arange(0.05, 1.40, 0.04)
    gx_c, gz_c = np.meshgrid(xs_c, zs_c, indexing="ij")
    ctr_pts = np.column_stack((gx_c.ravel(), rng.normal(3.0, 0.003, gx_c.size), gz_c.ravel()))

    all_pts = np.vstack((wall_pts, ctr_pts))
    all_n = np.tile([0.0, 1.0, 0.0], (len(all_pts), 1))
    vf = _make_voxel_field(all_pts, all_n)
    faces = extract_hysac_wall_faces(vf, sem_bev, env, config=HysacConfig())

    assert len(faces) == 1
    assert abs(0.5 * (faces[0].p1_xy[1] + faces[0].p2_xy[1]) - 1.0) <= 0.05


def test_t4_u19_parallel_rail_guard_suppresses_sliver_extension() -> None:
    from laserscanverter.geometry.cellplan_milp import (
        CellPlanConfig,
        _extend_segments_to_first_crossing,
    )

    prob, (h, w) = _make_synthetic_bev((-1.0, -1.0), 8.0, 8.0, default_class=0)
    seen = np.zeros((h, w), dtype=bool)
    i_lo = h - int((6.0 - (-1.0)) / 0.02)
    i_hi = h - int((0.1 - (-1.0)) / 0.02)
    j_lo = int((0.4 - (-1.0)) / 0.02)
    j_hi = int((5.0 - (-1.0)) / 0.02)
    seen[i_lo:i_hi, j_lo:j_hi] = True
    _paint_bev_rect(prob, (-1.0, -1.0), 0.45, 0.2, 4.9, 5.9, cls_id=1, val=0.92)
    sem_bev = _wrap_semantic_bev(prob, (-1.0, -1.0), seen_mask=seen)
    env = _make_envelope(-1.0, -1.0, 7.0, 7.0)

    # Seg 0 stops at y=1.5 along x=0.0; main hall wall Seg 1 runs parallel at x=0.26 up to y=5.5.
    segs = (
        ((0.0, 0.5), (0.0, 1.5)),
        ((0.26, 0.5), (0.26, 5.5)),
    )
    ext = _extend_segments_to_first_crossing(
        segs, [0.25, 0.25], [None, None], sem_bev, env, CellPlanConfig()
    )
    assert ext[0][1][1] <= 1.55


def test_t4_u20_openings_uz_external_recessed_window_sem_wall() -> None:
    from laserscanverter.geometry.openings_uz import OpeningConfig

    rng = np.random.default_rng(111)
    wall = WallSegment(
        wall_id=0,
        p1_xy=(0.0, 0.0),
        p2_xy=(4.0, 0.0),
        thickness_m=0.30,
        thickness_source="reveal_estimated",
        z_bottom_m=0.0,
        z_top_m=2.7,
        is_external=True,
        left_face_offset_m=0.15,
        right_face_offset_m=-0.15,
        arc_center_xy=None,
        arc_radius_m=None,
        arc_ccw=None,
        source_face_ids=(0,),
        tile_support_frac=0.90,
        fit_rmse_m=0.005,
        mean_entropy=0.10,
    )
    env = _make_envelope(-1.0, -1.0, 6.0, 3.0, z_floor=0.0, z_ceil=2.7)
    prob, _ = _make_synthetic_bev((-1.0, -1.0), 7.0, 4.0, default_class=2)
    sem_bev = _wrap_semantic_bev(prob, (-1.0, -1.0))

    n_pts = 40_000
    ux = rng.uniform(0.0, 4.0, n_pts)
    uz = rng.uniform(0.0, 2.7, n_pts)
    uy = rng.normal(0.12, 0.003, n_pts)
    # Window in u=[1.2, 2.6], z=[0.85, 2.15] has dense glass points recessed 0.15 m behind d_face.
    win_pane = (ux >= 1.2) & (ux <= 2.6) & (uz >= 0.85) & (uz <= 2.15)
    uy[win_pane] = rng.normal(-0.03, 0.003, int(win_pane.sum()))
    xyz = np.column_stack((ux, uy, uz))

    cfg = OpeningConfig()
    profiler = StreamingOpeningProfiler((wall,), env, config=cfg)
    profiler.accumulate_chunk(PointChunk(station_id=0, chunk_index=0, xyz=xyz))
    openings = extract_wall_openings(profiler, sem_bev, config=cfg)

    assert len(openings) == 1
    assert openings[0].kind == "window"
    assert abs(openings[0].u_start_m - 1.20) <= 0.10
    assert abs(openings[0].u_end_m - 2.60) <= 0.10


def test_t4_u21_floating_window_pane_and_unseen_exterior_twin_rejected() -> None:
    from laserscanverter.geometry.hysac_fit import _pair_twin_faces

    rng = np.random.default_rng(112)
    env = _make_envelope(-1.0, -1.0, 6.0, 5.0, z_floor=0.0, z_ceil=2.8)
    prob, (hb, wb) = _make_synthetic_bev((-1.0, -1.0), 7.0, 6.0, default_class=1)
    _paint_bev_rect(prob, (-1.0, -1.0), 0.3, -0.1, 3.7, 0.1, cls_id=2, val=0.92)
    _paint_bev_rect(prob, (-1.0, -1.0), 0.3, 1.9, 3.7, 2.1, cls_id=2, val=0.90)
    sem_bev = _wrap_semantic_bev(prob, (-1.0, -1.0))

    # Full-height solid wall at y=0.0 vs floating glazing plane at y=2.0 (z in [0.75, 2.20]).
    xs = np.arange(0.5, 3.5, 0.04)
    zs_wall = np.arange(0.05, 2.75, 0.04)
    gx_w, gz_w = np.meshgrid(xs, zs_wall, indexing="ij")
    pts_wall = np.column_stack((gx_w.ravel(), rng.normal(0.0, 0.002, gx_w.size), gz_w.ravel()))

    zs_pane = np.arange(0.75, 2.20, 0.04)
    gx_p, gz_p = np.meshgrid(xs, zs_pane, indexing="ij")
    pts_pane = np.column_stack((gx_p.ravel(), rng.normal(2.0, 0.002, gx_p.size), gz_p.ravel()))

    pts_all = np.vstack((pts_wall, pts_pane))
    normals_all = np.tile([0.0, 1.0, 0.0], (len(pts_all), 1))
    faces = extract_hysac_wall_faces(
        _make_voxel_field(pts_all, normals_all), sem_bev, env, config=HysacConfig()
    )
    assert len(faces) == 1
    assert abs(0.5 * (faces[0].p1_xy[1] + faces[0].p2_xy[1])) <= 0.05

    # Two 0.07 m faces with unseen exterior (y <= -0.10) must NOT pair; scanned both sides pairs.
    seen_ext = np.zeros((hb, wb), dtype=bool)
    i_cut = hb - int((-0.08 - (-1.0)) / 0.02)
    seen_ext[:i_cut, :] = True
    sem_unseen_ext = _wrap_semantic_bev(prob, (-1.0, -1.0), seen_mask=seen_ext)
    raw_thin = [
        {"p1_xy": (0.5, 0.0), "p2_xy": (3.5, 0.0), "normal_xy": (0.0, 1.0)},
        {"p1_xy": (0.5, -0.07), "p2_xy": (3.5, -0.07), "normal_xy": (0.0, -1.0)},
    ]
    assert _pair_twin_faces(raw_thin, sem_unseen_ext, HysacConfig()) == {}

    prob_gt, _ = _make_synthetic_bev((-1.0, -1.0), 7.0, 6.0, default_class=0)
    _paint_bev_rect(prob_gt, (-1.0, -1.0), 0.3, 0.1, 3.7, 3.5, cls_id=1, val=0.92)
    sem_seen_both = _wrap_semantic_bev(prob_gt, (-1.0, -1.0))
    raw_paired = [
        {"p1_xy": (0.5, 0.0), "p2_xy": (3.5, 0.0), "normal_xy": (0.0, 1.0)},
        {"p1_xy": (0.5, -0.14), "p2_xy": (3.5, -0.14), "normal_xy": (0.0, -1.0)},
    ]
    assert _pair_twin_faces(raw_paired, sem_seen_both, HysacConfig()) == {0: 1, 1: 0}


def test_t4_u22_sliver_cleanup_sill_guard_and_bounding_wall_id_remap() -> None:
    from dataclasses import replace

    from laserscanverter.geometry.cellplan_milp import (
        _cleanup_sliver_components,
        _split_wall_at_height_steps,
    )

    prob, _ = _make_synthetic_bev((-1.0, -1.0), 9.0, 8.0, default_class=0)
    # Main room [0, 6] x [0, 4] and closed <0.95 m^2 pocket [5.5, 6.0] x [0.0, 1.3].
    _paint_bev_rect(prob, (-1.0, -1.0), -0.1, -0.1, 6.0, 4.1, cls_id=1, val=0.92)
    _paint_bev_rect(prob, (-1.0, -1.0), 5.45, -0.1, 6.05, 1.35, cls_id=2, val=0.92)
    _paint_bev_rect(prob, (-1.0, -1.0), -0.06, -0.06, 6.06, 0.06, cls_id=2, val=0.92)
    _paint_bev_rect(prob, (-1.0, -1.0), -0.06, 3.94, 6.06, 4.06, cls_id=2, val=0.92)
    _paint_bev_rect(prob, (-1.0, -1.0), -0.06, 0.0, 0.06, 4.0, cls_id=2, val=0.92)
    _paint_bev_rect(prob, (-1.0, -1.0), 5.94, 0.0, 6.06, 4.0, cls_id=2, val=0.92)
    _paint_bev_rect(prob, (-1.0, -1.0), 5.44, 0.0, 5.56, 1.35, cls_id=2, val=0.92)
    _paint_bev_rect(prob, (-1.0, -1.0), 5.44, 1.24, 6.06, 1.36, cls_id=2, val=0.92)
    _paint_bev_rect(prob, (-1.0, -1.0), 2.2, -0.10, 3.0, 0.10, cls_id=4, val=0.90)
    sem_bev = _wrap_semantic_bev(prob, (-1.0, -1.0))

    env = _make_envelope(
        -1.0,
        -1.0,
        8.0,
        7.0,
        z_floor=0.0,
        z_ceil=2.8,
        camera_origins_xy=np.array([[3.0, 2.0]], dtype=np.float64),
    )

    def _fc(
        fid: int, p1: tuple[float, float], p2: tuple[float, float], n: tuple[float, float]
    ) -> WallFaceCandidate:
        return WallFaceCandidate(
            fid, p1, p2, n, 0.0, 2.8, 250, 0.005, 0.92, "adaptive_relative", 0.90, None
        )

    faces = (
        _fc(0, (0.0, 0.0), (6.0, 0.0), (0.0, 1.0)),
        _fc(1, (0.0, 0.0), (0.0, 4.0), (1.0, 0.0)),
        _fc(2, (6.0, 0.0), (6.0, 4.0), (-1.0, 0.0)),
        _fc(3, (5.5, 0.0), (5.5, 1.3), (-1.0, 0.0)),
        _fc(4, (5.5, 1.3), (6.0, 1.3), (0.0, 1.0)),
        _fc(5, (0.0, 4.0), (6.0, 4.0), (0.0, -1.0)),
    )
    graph = solve_cellplan_milp(faces, (), sem_bev, env, config=CellPlanConfig(extend_m=0.4))
    assert graph.milp_status == 0
    assert len(graph.rooms) == 1
    assert all(rm.area_m2 >= 0.95 for rm in graph.rooms)
    valid_wids = {w.wall_id for w in graph.walls}
    for rm in graph.rooms:
        assert len(rm.bounding_wall_ids) > 0
        assert set(rm.bounding_wall_ids).issubset(valid_wids)

    # Open <0.95 m^2 alcove merges across low-cov doorway while closed <0.95 m^2 core drops.
    segs_arr = [
        ((0.0, 0.0), (6.0, 0.0)),
        ((0.0, 0.0), (0.0, 4.0)),
        ((6.0, 0.0), (6.0, 4.0)),
        ((0.0, 4.0), (6.0, 4.0)),
        ((1.0, 4.0), (1.0, 4.7)),
        ((2.2, 4.0), (2.2, 4.7)),
        ((1.0, 4.7), (2.2, 4.7)),
        ((5.5, 0.0), (5.5, 1.2)),
        ((5.5, 1.2), (6.0, 1.2)),
    ]
    arr = build_exact_2d_arrangement(segs_arr, extend_m=0.0)
    cells_on = np.ones(len(arr.cells), dtype=bool)
    edges_on = np.zeros(len(arr.edges), dtype=bool)
    edge_cov = np.zeros(len(arr.edges), dtype=np.float64)
    for edge in arr.edges:
        in_l = edge.cell_left >= 0
        in_r = edge.cell_right >= 0
        mx = 0.5 * (edge.p0_xy[0] + edge.p1_xy[0])
        my = 0.5 * (edge.p0_xy[1] + edge.p1_xy[1])
        is_doorway = abs(my - 4.0) < 0.05 and 1.0 < mx < 2.2
        is_core_div = (abs(mx - 5.5) < 0.05 and my < 1.2) or (abs(my - 1.2) < 0.05 and mx > 5.5)
        if in_l != in_r or is_doorway or is_core_div:
            edges_on[edge.edge_id] = True
            edge_cov[edge.edge_id] = 0.0 if is_doorway else 0.90
    cleaned_cells, cleaned_edges = _cleanup_sliver_components(
        arr, cells_on, edges_on, edge_cov, env, CellPlanConfig()
    )
    door_eids = [
        e.edge_id
        for e in arr.edges
        if abs(0.5 * (e.p0_xy[1] + e.p1_xy[1]) - 4.0) < 0.05
        and 1.0 < 0.5 * (e.p0_xy[0] + e.p1_xy[0]) < 2.2
    ]
    assert door_eids and all(not bool(cleaned_edges[eid]) for eid in door_eids)
    core_cids = [c.cell_id for c in arr.cells if c.centroid_xy[0] > 5.5 and c.centroid_xy[1] < 1.2]
    assert core_cids and all(not bool(cleaned_cells[cid]) for cid in core_cids)

    # Opening-column sill guard prevents window sill elevation from splitting a straight wall.
    zf_sill = env.z_floor_grid.copy()
    sill_wall = WallSegment(
        0,
        (0.0, 0.0),
        (6.0, 0.0),
        0.20,
        "reveal_estimated",
        0.0,
        2.8,
        True,
        0.10,
        -0.10,
        None,
        None,
        None,
        (0,),
        0.9,
        0.005,
        0.1,
    )
    for r_i in range(zf_sill.shape[0]):
        y_w = env.hf_origin_xy[1] + (r_i + 0.5) * env.hf_cell_m
        if abs(y_w) <= 0.60:
            for c_i in range(zf_sill.shape[1]):
                x_w = env.hf_origin_xy[0] + (c_i + 0.5) * env.hf_cell_m
                if 2.2 <= x_w <= 3.0:
                    zf_sill[r_i, c_i] = 0.65
    env_sill = replace(env, z_floor_grid=zf_sill)
    pieces = _split_wall_at_height_steps(sill_wall, env_sill, sem_bev, CellPlanConfig())
    assert len(pieces) == 1


def test_t4_u23_openings_uz_exterior_glass_not_fg_and_z_max_clamped() -> None:
    from dataclasses import replace

    rng = np.random.default_rng(113)
    env_base = _make_envelope(-1.0, -1.0, 7.0, 3.0, z_floor=0.0, z_ceil=2.7)
    hh, hw = env_base.interior_hull_mask.shape
    hull_in = np.zeros((hh, hw), dtype=bool)
    for r_i in range(hh):
        y_w = env_base.hull_origin_xy[1] + (r_i + 0.5) * env_base.hull_cell_m
        if y_w >= 0.15:
            hull_in[r_i, :] = True
    env = replace(env_base, interior_hull_mask=hull_in, z_bounds_m=(-0.20, 2.85))

    # Wall has z_top_m exceeding z_bounds_m[1] to verify profiler clamps above z_max_m.
    wall = WallSegment(
        0,
        (0.0, 0.0),
        (5.5, 0.0),
        0.30,
        "reveal_estimated",
        0.0,
        4.10,
        True,
        0.15,
        -0.15,
        None,
        None,
        None,
        (0,),
        0.90,
        0.005,
        0.10,
    )
    prob, _ = _make_synthetic_bev((-1.0, -1.0), 7.5, 4.0, default_class=2)
    _paint_bev_rect(prob, (-1.0, -1.0), 1.0, -0.15, 2.2, 0.15, cls_id=4, val=0.90)
    _paint_bev_rect(prob, (-1.0, -1.0), 3.3, -0.15, 4.3, 0.15, cls_id=6, val=0.92)
    sem_bev = _wrap_semantic_bev(prob, (-1.0, -1.0))

    n_pts = 45_000
    ux = rng.uniform(0.0, 5.5, n_pts)
    uz = rng.uniform(0.0, 2.75, n_pts)
    uy = rng.normal(0.0, 0.003, n_pts)
    win_void = (ux >= 1.0) & (ux <= 2.2) & (uz >= 0.90) & (uz <= 2.15)
    rad_void = (ux >= 3.3) & (ux <= 4.3) & (uz >= 0.05) & (uz <= 1.10)
    pts_wall = np.column_stack(
        (ux[~(win_void | rad_void)], uy[~(win_void | rad_void)], uz[~(win_void | rad_void)])
    )
    # Exterior glass mullions outside hull at y=-0.35 m behind window must NOT become fg_occ.
    ext_glass = np.column_stack(
        (
            rng.uniform(1.05, 2.15, 1_800),
            rng.normal(-0.35, 0.003, 1_800),
            rng.uniform(0.95, 2.10, 1_800),
        )
    )
    # Interior radiator inside hull at y=+0.35 m in front of [3.3, 4.3] MUST suppress false opening.
    int_rad = np.column_stack(
        (
            rng.uniform(3.32, 4.28, 2_500),
            rng.normal(0.35, 0.003, 2_500),
            rng.uniform(0.10, 1.05, 2_500),
        )
    )

    profiler = StreamingOpeningProfiler((wall,), env, config=OpeningConfig())
    profiler.accumulate_chunk(
        PointChunk(station_id=0, chunk_index=0, xyz=np.vstack((pts_wall, ext_glass, int_rad)))
    )
    openings = extract_wall_openings(profiler, sem_bev, config=OpeningConfig())
    assert len(openings) == 1
    assert openings[0].kind == "window"
    assert abs(openings[0].u_start_m - 1.00) <= 0.12
    assert openings[0].z_head_m <= 2.85 + 1e-6


def test_t4_u24_room_side_floating_pane_rejected_even_over_sill_cells() -> None:
    from dataclasses import replace

    rng = np.random.default_rng(114)
    env_base = _make_envelope(-1.0, -1.0, 6.0, 5.0, z_floor=0.0, z_ceil=2.8)
    zf_sill = env_base.z_floor_grid.copy()
    zc_lintel = env_base.z_ceil_grid.copy()
    for r_i in range(zf_sill.shape[0]):
        y_w = env_base.hf_origin_xy[1] + (r_i + 0.5) * env_base.hf_cell_m
        if 1.75 <= y_w <= 2.25:
            zf_sill[r_i, :] = 0.65
            zc_lintel[r_i, :] = 2.45
    env = replace(env_base, z_floor_grid=zf_sill, z_ceil_grid=zc_lintel)

    prob, _ = _make_synthetic_bev((-1.0, -1.0), 7.0, 6.0, default_class=1)
    _paint_bev_rect(prob, (-1.0, -1.0), 0.3, -0.1, 3.7, 0.1, cls_id=2, val=0.92)
    _paint_bev_rect(prob, (-1.0, -1.0), 0.3, 1.9, 3.7, 2.1, cls_id=4, val=0.92)
    sem_bev = _wrap_semantic_bev(prob, (-1.0, -1.0))

    xs = np.arange(0.5, 3.5, 0.04)
    zs_wall = np.arange(0.05, 2.75, 0.04)
    gx_w, gz_w = np.meshgrid(xs, zs_wall, indexing="ij")
    pts_wall = np.column_stack((gx_w.ravel(), rng.normal(0.0, 0.002, gx_w.size), gz_w.ravel()))

    zs_pane = np.arange(0.75, 2.20, 0.04)
    gx_p, gz_p = np.meshgrid(xs, zs_pane, indexing="ij")
    pts_pane = np.column_stack((gx_p.ravel(), rng.normal(2.0, 0.002, gx_p.size), gz_p.ravel()))

    pts_all = np.vstack((pts_wall, pts_pane))
    normals_all = np.tile([0.0, 1.0, 0.0], (len(pts_all), 1))
    faces = extract_hysac_wall_faces(
        _make_voxel_field(pts_all, normals_all), sem_bev, env, config=HysacConfig()
    )
    assert len(faces) == 1
    assert abs(0.5 * (faces[0].p1_xy[1] + faces[0].p2_xy[1])) <= 0.05


def test_t4_u25_zero_offset_parallel_guard_and_mixed_wall_opening_edge_cost() -> None:
    # Part 1: zero-offset skewed parallel neighbor blocks long stub march through its span.
    prob_p, _ = _make_synthetic_bev((-1.0, -1.0), 6.0, 7.0, default_class=1)
    _paint_bev_rect(prob_p, (-1.0, -1.0), 1.85, 0.0, 2.15, 4.6, cls_id=2, val=0.92)
    sem_p = _wrap_semantic_bev(prob_p, (-1.0, -1.0))
    env_p = _make_envelope(-1.0, -1.0, 5.0, 6.0)
    segs_p = (
        ((2.0, 0.2), (2.0, 0.5)),
        ((1.88, 1.0), (2.10, 4.5)),
    )
    ext_p = _extend_segments_to_first_crossing(
        segs_p, [0.12, 0.12], [None, None], sem_p, env_p, CellPlanConfig()
    )
    assert ext_p[0][1][1] <= 1.90

    # Part 2: per-u edge scoring keeps 50% wall + 50% opening partition ON and class-6 cabinet OFF.
    prob_m, _ = _make_synthetic_bev((-1.0, -1.0), 6.0, 6.0, default_class=0)
    _paint_bev_rect(prob_m, (-1.0, -1.0), 0.05, 0.05, 3.95, 3.95, cls_id=1, val=0.90)
    _paint_bev_rect(prob_m, (-1.0, -1.0), -0.06, -0.06, 4.06, 0.06, cls_id=2, val=0.92)
    _paint_bev_rect(prob_m, (-1.0, -1.0), -0.06, 3.94, 4.06, 4.06, cls_id=2, val=0.92)
    _paint_bev_rect(prob_m, (-1.0, -1.0), -0.06, 0.0, 0.06, 4.0, cls_id=2, val=0.92)
    _paint_bev_rect(prob_m, (-1.0, -1.0), 3.94, 0.0, 4.06, 4.0, cls_id=2, val=0.92)
    # Mixed middle partition at x=2.0: bottom [0, 2] solid wall (prob[2]=0.25), top [2, 4] opening.
    _paint_bev_rect(prob_m, (-1.0, -1.0), 1.94, 0.05, 2.06, 2.0, cls_id=2, val=0.25)
    _paint_bev_rect(prob_m, (-1.0, -1.0), 1.94, 2.0, 2.06, 3.95, cls_id=3, val=0.60)
    # Flush class-6 cabinet at x=1.0 (zero wall/open sem, low HYSAC).
    _paint_bev_rect(prob_m, (-1.0, -1.0), 0.94, 0.1, 1.06, 3.9, cls_id=6, val=0.90)
    sem_m = _wrap_semantic_bev(prob_m, (-1.0, -1.0))
    env_m = _make_envelope(-1.0, -1.0, 5.0, 5.0, camera_origins_xy=np.empty((0, 2)))

    def _mf(
        fid: int,
        p1: tuple[float, float],
        p2: tuple[float, float],
        n: tuple[float, float],
        sup: float = 0.90,
    ) -> WallFaceCandidate:
        return WallFaceCandidate(
            fid, p1, p2, n, 0.0, 2.8, 200, 0.005, sup, "adaptive_relative", 0.90, None
        )

    faces_m = (
        _mf(0, (0.0, 0.0), (4.0, 0.0), (0.0, 1.0)),
        _mf(1, (0.0, 4.0), (4.0, 4.0), (0.0, -1.0)),
        _mf(2, (0.0, 0.0), (0.0, 4.0), (1.0, 0.0)),
        _mf(3, (4.0, 0.0), (4.0, 4.0), (-1.0, 0.0)),
        _mf(4, (2.0, 0.0), (2.0, 2.0), (-1.0, 0.0), sup=0.65),
        _mf(5, (1.0, 0.0), (1.0, 4.0), (-1.0, 0.0), sup=0.30),
    )
    diag: list[tuple[tuple[float, float], tuple[float, float], float]] = []
    graph_m = solve_cellplan_milp(faces_m, (), sem_m, env_m, edge_diagnostics=diag)
    assert graph_m.milp_status == 0
    assert len(graph_m.rooms) == 2
    mid_costs = [
        cost
        for ep0, ep1, cost in diag
        if abs(0.5 * (ep0[0] + ep1[0]) - 2.0) < 0.20 and abs(ep0[0] - ep1[0]) < 0.05
    ]
    cab_costs = [
        cost
        for ep0, ep1, cost in diag
        if abs(0.5 * (ep0[0] + ep1[0]) - 1.0) < 0.20 and abs(ep0[0] - ep1[0]) < 0.05
    ]
    assert mid_costs and min(mid_costs) < 0.0
    assert cab_costs and min(cab_costs) > 0.0


def test_t4_u26_hysac_residual_peel_recovers_stepped_wall_without_ghost_shells() -> None:
    rng = np.random.default_rng(115)
    env = _make_envelope(-1.0, -1.0, 9.0, 9.0, z_floor=0.0, z_ceil=2.8)
    prob, _ = _make_synthetic_bev((-1.0, -1.0), 10.0, 10.0, default_class=1)
    _paint_bev_rect(prob, (-1.0, -1.0), 4.80, -0.1, 5.15, 6.2, cls_id=2, val=0.92)
    sem_bev = _wrap_semantic_bev(prob, (-1.0, -1.0))

    # Wall A (primary, dominant) at x=4.93, y=[2.75, 6.00]
    ys_a = np.arange(2.75, 6.00, 0.04)
    zs_a = np.arange(0.05, 2.75, 0.04)
    gy_a, gz_a = np.meshgrid(ys_a, zs_a, indexing="ij")
    pts_a = np.column_stack((rng.normal(4.930, 0.002, gy_a.size), gy_a.ravel(), gz_a.ravel()))

    # Stepped Wall B at x=4.985 (0.055 m offset inside KDE peak merge zone), y=[0.00, 2.65]
    ys_b = np.arange(0.00, 2.65, 0.05)
    zs_b = np.arange(0.10, 2.70, 0.14)
    gy_b, gz_b = np.meshgrid(ys_b, zs_b, indexing="ij")
    pts_b = np.column_stack((rng.normal(4.985, 0.002, gy_b.size), gy_b.ravel(), gz_b.ravel()))

    pts_all = np.vstack((pts_a, pts_b))
    normals_all = np.tile([1.0, 0.0, 0.0], (len(pts_all), 1))
    faces = extract_hysac_wall_faces(
        _make_voxel_field(pts_all, normals_all), sem_bev, env, config=HysacConfig()
    )

    xs_mid = [0.5 * (f.p1_xy[0] + f.p2_xy[0]) for f in faces]
    ys_mid = [0.5 * (f.p1_xy[1] + f.p2_xy[1]) for f in faces]
    wall_a_faces = [
        (xm, ym, f) for xm, ym, f in zip(xs_mid, ys_mid, faces, strict=True) if ym >= 2.70
    ]
    wall_b_faces = [
        (xm, ym, f) for xm, ym, f in zip(xs_mid, ys_mid, faces, strict=True) if ym <= 2.68
    ]
    assert len(wall_a_faces) == 1
    assert len(wall_b_faces) == 1
    assert abs(wall_a_faces[0][0] - 4.930) <= 0.015
    assert abs(wall_b_faces[0][0] - 4.985) <= 0.015
    assert wall_a_faces[0][2].fit_rmse_m < 0.015
    assert wall_b_faces[0][2].fit_rmse_m < 0.015


def test_t4_u27_ceil_rescue_recovers_wall_under_sloped_soffit_and_shaft() -> None:
    rng = np.random.default_rng(116)
    env_base = _make_envelope(-1.0, -1.0, 9.0, 7.0, z_floor=0.0, z_ceil=2.65)
    zc_grid = env_base.z_ceil_grid.copy()
    for r_i in range(zc_grid.shape[0]):
        y_w = env_base.hf_origin_xy[1] + (r_i + 0.5) * env_base.hf_cell_m
        for c_i in range(zc_grid.shape[1]):
            x_w = env_base.hf_origin_xy[0] + (c_i + 0.5) * env_base.hf_cell_m
            if 4.4 <= x_w <= 5.6:
                if 0.0 <= y_w < 1.3:
                    zc_grid[r_i, c_i] = 1.80
                elif 1.3 <= y_w <= 2.7:
                    zc_grid[r_i, c_i] = 6.00
    from dataclasses import replace

    env = replace(
        env_base,
        z_ceil_grid=zc_grid,
        z_ceil_median_m=float(np.median(zc_grid)),
        z_bounds_m=(-0.25, 6.20),
    )
    prob, _ = _make_synthetic_bev((-1.0, -1.0), 10.0, 8.0, default_class=6)
    sem_bev = _wrap_semantic_bev(prob, (-1.0, -1.0))

    # Full-height stairwell wall (x=5.0, z=[0.05, 2.60]) reaching story ceiling under soffit.
    ys_s = np.arange(0.0, 2.55, 0.04)
    zs_s = np.arange(0.05, 2.62, 0.04)
    gy_s, gz_s = np.meshgrid(ys_s, zs_s, indexing="ij")
    pts_stair = np.column_stack((rng.normal(5.0, 0.002, gy_s.size), gy_s.ravel(), gz_s.ravel()))

    # Low clutter counter at x=2.0 (z in [0.05, 1.05]) must be rejected.
    zs_c = np.arange(0.05, 1.05, 0.04)
    gy_c, gz_c = np.meshgrid(ys_s, zs_c, indexing="ij")
    pts_ctr = np.column_stack((rng.normal(2.0, 0.002, gy_c.size), gy_c.ravel(), gz_c.ravel()))

    pts_all = np.vstack((pts_stair, pts_ctr))
    normals_all = np.tile([1.0, 0.0, 0.0], (len(pts_all), 1))
    faces = extract_hysac_wall_faces(
        _make_voxel_field(pts_all, normals_all), sem_bev, env, config=HysacConfig()
    )
    assert len(faces) == 1
    assert abs(0.5 * (faces[0].p1_xy[0] + faces[0].p2_xy[0]) - 5.0) <= 0.05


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


def _stage2_profile(case, *, external=False, probability=0.08, two_sided=False):
    from test_export import _make_wall

    wall = _make_wall(7, (0.0, 0.0), (4.0, 0.0), is_external=external, thickness_m=0.14)
    env = _make_envelope(-1.0, -1.0, 6.0, 3.0, z_floor=0.0, z_ceil=2.8)
    prob, _ = _make_synthetic_bev((-1.0, -1.0), 7.0, 4.0, default_class=2)
    # Anchor samples away from bin boundaries. The wall face is 70 mm from its axis.
    u, z = np.meshgrid(np.arange(0.01, 4.0, 0.02), np.arange(0.005, 2.8, 0.02))
    u, z = u.ravel(), z.ravel()
    depth = np.full_like(u, 0.07)
    panel = (u >= 1.50) & (u < 2.40) & (z < 2.10)
    keep = np.ones_like(u, dtype=bool)
    if case == "windows":
        _paint_bev_rect(prob, (-1.0, -1.0), 0.50, -0.2, 3.5, 0.2, 4)
        keep &= ~((((u > 0.50) & (u < 1.70)) | ((u > 2.10) & (u < 3.50))) & (z > 0.85) & (z < 2.10))
    else:
        _paint_bev_rect(prob, (-1.0, -1.0), 1.5, -0.2, 2.4, 0.2, 3, val=probability)
        if case in ("recess", "reverse", "protrusion"):
            depth[panel] = 0.105 if case == "protrusion" else 0.035
            if case == "reverse":
                depth *= -1
        elif case in ("low_clutter", "solid_sill", "raised", "low_protrusion"):
            threshold = 0.34 if case == "raised" else 0.20
            depth[panel & (z >= threshold)] = 0.105 if case == "low_protrusion" else 0.035
            if case != "solid_sill":
                depth[panel & (z < threshold)] = 0.32
        elif case == "cabinet":
            depth[panel & (z < 1.85)] = 0.32
            keep &= ~(panel & (z >= 1.85))
        elif case == "empty":
            keep[:] = False
        elif case == "blind":
            keep &= ~((u > 1.50) & (u < 2.40))
        elif case == "narrow":
            keep &= ~(panel & (u < 1.75))
        elif case == "partial":
            keep &= ~panel
            keep &= (u > 1.15) & (u < 2.75)
        elif case == "open":
            keep &= ~panel
    profiler = StreamingOpeningProfiler((wall,), env)
    points = np.column_stack([u, depth, z])[keep]
    if two_sided or case == "opposite_face":
        other = points.copy() if two_sided else np.column_stack([u, depth, z])[panel]
        other[:, 1] *= -1
        points = np.vstack((points, other))
    for i, part in enumerate(np.array_split(points, 3)):
        profiler.accumulate_chunk(PointChunk(0, i, part))
    return profiler, _wrap_semantic_bev(prob, (-1.0, -1.0))


@pytest.mark.parametrize(
    ("case", "prob", "source"),
    [
        ("open", 0.08, "density_drop"),
        ("recess", 0.16, "jamb_recess"),
        ("reverse", 0.16, "jamb_recess"),
    ],
)
def test_stage2_muted_door(case, prob, source):
    profiler, bev = _stage2_profile(case, probability=prob)
    result = extract_wall_openings(profiler, bev)
    assert len(result) == 1
    door = result[0]
    assert door.kind == "door" and door.source == source
    assert (door.u_start_m, door.u_end_m, door.z_sill_m, door.z_head_m) == pytest.approx(
        (1.50, 2.40, 0.0, 2.10), abs=0.05
    )
    logs = []
    assert extract_wall_openings(profiler, bev, candidate_log=logs) == result
    assert len(logs) == 1 and logs[0].outcome == "ACCEPTED"
    assert logs[0].opening_id == door.opening_id and logs[0].host_wall_id == 7
    assert door.needs_review


def test_stage2_adjacent_windows():
    profiler, bev = _stage2_profile("windows", external=True)
    result = extract_wall_openings(profiler, bev)
    assert [w.kind for w in result] == ["window", "window"]
    assert result[0].u_end_m == pytest.approx(1.70, abs=0.05)
    assert result[1].u_start_m == pytest.approx(2.10, abs=0.05)


@pytest.mark.parametrize(
    ("case", "prob", "reason"),
    [
        ("cabinet", 0.02, "REJECT_FG_OCCLUDED"),
        ("protrusion", 0.16, "REJECT_NOT_RECESSED"),
        ("blind", 0.08, "REJECT_FLOOR_GUARD"),
        ("narrow", 0.08, "REJECT_MIN_WIDTH"),
        ("partial", 0.08, "REJECT_LOW_SOLID_REF"),
        ("empty", 0.9, "REJECT_LOW_SOLID_REF"),
        ("solid", 0.9, "REJECT_NO_VOID_OR_RECESS"),
    ],
)
def test_stage2_false_door_guards(case, prob, reason):
    profile, bev = _stage2_profile(case, probability=prob)
    logs = []
    assert not extract_wall_openings(profile, bev, candidate_log=logs)
    assert reason in [r.rejection_code for r in logs]
    assert all(r.outcome == "REJECTED" and r.opening_id is None for r in logs)


def test_stage2_physical_thresholds_and_exterior():
    from laserscanverter.geometry.openings_uz import OpeningConfig

    profile, bev = _stage2_profile("open")
    logs = []
    assert not extract_wall_openings(
        profile, bev, candidate_log=logs, config=OpeningConfig(phys_door_min_solid_pts_6cm=10)
    )
    assert logs[0].rejection_code == "REJECT_LOW_SOLID_REF"
    exterior, bev = _stage2_profile("open", external=True)
    assert not extract_wall_openings(exterior, bev)


def test_stage2_thin_mullion_does_not_split():
    from laserscanverter.geometry.openings_uz import _split_window_piers

    cols = np.ones(100, dtype=bool)
    solid = np.zeros_like(cols)
    solid[48:52] = True
    _split_window_piers(cols, ~solid, solid, 8)
    assert cols.all()


def test_stage2_recovered_door_ifc_review(tmp_path):
    import json
    from dataclasses import replace

    pytest.importorskip("ifcopenshell")
    from test_export import _make_manifest
    from test_pipeline import _room_graph

    from laserscanverter.contracts import PipelineConfig
    from laserscanverter.export.qa_report import audit_ifc_file_only
    from laserscanverter.pipeline import _publish_artifact

    profile, bev = _stage2_profile("open")
    (door,) = extract_wall_openings(profile, bev)
    graph = _room_graph()
    host = replace(graph.walls[0], is_external=False)
    graph = replace(
        graph, walls=(host, *graph.walls[1:]), openings=(replace(door, host_wall_id=host.wall_id),)
    )
    artifact = _publish_artifact(
        PipelineConfig(tmp_path / "room.e57", tmp_path / "model.pt", tmp_path),
        (graph,),
        _make_manifest(),
        {},
        [],
        False,
        time.perf_counter(),
    )
    standalone = audit_ifc_file_only(artifact.ifc_path)
    assert standalone.qa_warnings == artifact.validation.qa_warnings == ("OPENING_REVIEW",)
    assert standalone.exit_code(True) == 2
    assert (
        json.loads(Path(artifact.qa_json_path).read_text())["openings"]["needs_review_count"] == 1
    )


def _stage3_wall(case, *, length=8.0, reverse=False):
    from dataclasses import replace

    from test_export import _make_wall

    env = _make_envelope(0.0, 0.0, length, 5.0, z_floor=0.0, z_ceil=3.20)
    row, col = np.indices(env.z_floor_grid.shape)
    x = (col + 0.5) * env.hf_cell_m
    y = (row + 0.5) * env.hf_cell_m
    f = env.z_floor_grid.copy()
    c = env.z_ceil_grid.copy()
    obs = env.z_floor_observed_mask.copy()
    prob, _ = _make_synthetic_bev((-1.0, -1.0), length + 2.0, 2.0, default_class=2)
    if case == "bench":
        f[
            (y < 0.55)
            & (((x >= 0.5) & (x < 2.0)) | ((x >= 3.0) & (x < 4.5)) | ((x >= 5.5) & (x < 7.0)))
        ] = 0.48
    elif case in ("no_depth", "weak_and_soffit"):
        f[(x >= length / 2)] = 0.48
        obs[(x >= length / 2) & (y >= 1.0)] = False
        if case == "weak_and_soffit":
            c[x >= length / 2] = 2.75
    elif case == "spike":
        c[:, 6] = 2.25
    elif case == "soffit":
        c[x >= length / 2] = 2.75
    elif case == "threshold":
        c[x >= length / 2] = 3.03
    elif case == "opening":
        c[x >= length / 2] = 2.75
        _paint_bev_rect(prob, (-1.0, -1.0), length / 2 - 0.40, -0.20, length / 2 + 0.50, 0.20, 3)
    if case in ("podium", "both", "exact"):
        f[(x >= length / 2) & (y < 2.5)] = 0.15 if case == "exact" else 0.18
    if case in ("slope", "both"):
        c[:] = 2.2 + 1.6 * x / length
    env = replace(
        env, z_floor_grid=f, z_ceil_grid=c, z_floor_observed_mask=obs, z_bounds_m=(-0.4, 4.1)
    )
    a, b = (0.0, 0.0), (length, 0.0)
    wall = _make_wall(7, b if reverse else a, a if reverse else b, z_top_m=3.2)
    return wall, env, _wrap_semantic_bev(prob, (-1.0, -1.0))


def _stage3_pieces(case, **kwargs):
    from laserscanverter.geometry.cellplan_milp import _split_wall_at_height_steps

    return _split_wall_at_height_steps(*_stage3_wall(case, **kwargs), CellPlanConfig())


@pytest.mark.parametrize("case", ["bench", "no_depth", "spike", "threshold"])
def test_stage3_ignore_clutter_and_unsupported_changes(case):
    (wall,) = _stage3_pieces(case)
    assert wall.z_bottom_m == pytest.approx(0.0, abs=0.01)
    assert not wall.has_sloped_ceiling
    if case != "threshold":
        assert wall.z_top_m == pytest.approx(3.2, abs=0.01)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(("case", "step"), [("podium", 0.18), ("exact", 0.15)])
def test_stage3_preserve_raised_floor_and_join(case, step, reverse):
    from dataclasses import replace

    from laserscanverter.geometry.cellplan_milp import _classify_wall_junctions

    a, b = _stage3_pieces(case, reverse=reverse)
    assert a.p2_xy == b.p1_xy
    assert a.p2_xy[0] == pytest.approx(4.0, abs=0.15)
    assert sorted([a.z_bottom_m, b.z_bottom_m]) == pytest.approx([0.0, step])
    (junction,) = _classify_wall_junctions([replace(a, wall_id=0), replace(b, wall_id=1)])
    assert (junction.end_a, junction.end_b) == ("ATEND", "ATSTART")


def test_stage3_soffit_and_slope():
    a, b = _stage3_pieces("soffit", length=6.0)
    assert a.p2_xy[0] == pytest.approx(3.0, abs=0.15)
    assert [a.z_top_m, b.z_top_m] == pytest.approx([3.2, 2.75])
    (sloped,) = _stage3_pieces("slope", length=6.0)
    assert sloped.has_sloped_ceiling and sloped.needs_review
    assert sloped.z_top_m == pytest.approx(3.8, abs=0.09)
    a, b = _stage3_pieces("both", length=6.0)
    assert a.has_sloped_ceiling and b.has_sloped_ceiling
    assert b.z_bottom_m == pytest.approx(0.18)


def test_stage3_shift_cut_to_jamb():
    a, b = _stage3_pieces("opening")
    assert a.p2_xy == b.p1_xy
    assert 3.45 <= a.p2_xy[0] <= 3.60 or 4.5 <= a.p2_xy[0] <= 4.65
    assert [a.z_top_m, b.z_top_m] == pytest.approx([3.2, 2.75])


def test_stage3_ceiling_step_does_not_create_a_floor_step():
    a, b = _stage3_pieces("weak_and_soffit")
    assert [a.z_bottom_m, b.z_bottom_m] == pytest.approx([0.0, 0.0])
    assert [a.z_top_m, b.z_top_m] == pytest.approx([3.2, 2.75])


def test_stage3_door_floor_ignores_shallow_clutter():
    from laserscanverter.preprocess.level_isolation import sample_wall_heights

    wall, env, _ = _stage3_wall("bench")
    xy = np.array([[1.0, 0.0], [2.5, 0.0]])
    profile = sample_wall_heights(env, xy, np.array([0.0, 1.0]), wall.thickness_m)
    np.testing.assert_allclose(profile.floor, [0.0, 0.0])
    assert profile.floor_step_depth_corroborated.tolist() == [False, True]
    profile_wall = StreamingOpeningProfiler((wall,), env)._compiled[0]
    np.testing.assert_allclose(profile_wall.z_floor_col, 0.0)


def test_stage3_slope_ifc_review(tmp_path):
    import json
    from dataclasses import replace

    from test_export import _make_manifest
    from test_pipeline import _room_graph

    from laserscanverter.contracts import PipelineConfig
    from laserscanverter.pipeline import _publish_artifact

    ifc = pytest.importorskip("ifcopenshell")
    from ifcopenshell.util.element import get_pset

    graph = _room_graph()
    (slope,) = _stage3_pieces("slope", length=5.0)
    graph = replace(graph, walls=(replace(slope, wall_id=0), *graph.walls[1:]))
    artifact = _publish_artifact(
        PipelineConfig(tmp_path / "room.e57", tmp_path / "model.pt", tmp_path),
        (graph,),
        _make_manifest(),
        {},
        [],
        False,
        time.perf_counter(),
    )
    model = ifc.open(artifact.ifc_path)
    props = [get_pset(w, "Pset_LaserScanverterQA") for w in model.by_type("IfcWall")]
    assert [p["WallID"] for p in props if p["HasSlopedCeiling"] and p["NeedsReview"]] == [0]
    assert artifact.validation.exit_code(True) == 2
    assert (
        json.loads(Path(artifact.qa_json_path).read_text())["walls"]["sloped_ceiling_wall_count"]
        == 1
    )


def test_stage4_snap_radius_and_chain_limit():
    from test_export import _make_wall

    from laserscanverter.geometry.cellplan_milp import _merge_collinear_walls, _radius_clusters

    cfg = CellPlanConfig()
    points = np.array([[0.0, 0.0], [0.02, 0.0], [0.04, 0.0]])
    assert len(_radius_clusters(points, 0.025)) == 2
    a = _make_wall(0, (-1.0, 0.0), (0.012, 0.0))
    b = _make_wall(1, (0.013, 0.0), (1.0, 0.0))
    assert len(_merge_collinear_walls([a, b], cfg)) == 1
    for start, end in [
        ((0.038, 0.0), (1.0, 0.0)),
        ((0.012, 0.0), (1.0, 0.05)),
        ((0.012, 0.0), (1.0, 1.0)),
    ]:
        assert len(_merge_collinear_walls([a, _make_wall(1, start, end)], cfg)) == 2


def test_stage4_keep_connected_and_supported_short_walls():
    from dataclasses import replace

    from test_export import _make_wall

    from laserscanverter.geometry.cellplan_milp import (
        _classify_wall_junctions,
        _prune_dangling_spurs,
    )

    cfg = CellPlanConfig()
    rails = [_make_wall(i, (-1.0, y), (1.0, y)) for i, y in enumerate((0.0, 0.24))]
    branch = _make_wall(2, (0.0, 0.0), (0.0, 0.24), is_external=False, thickness_m=0.1)
    weak = replace(branch, tile_support_frac=0.1)
    assert len(_prune_dangling_spurs([*rails, weak], cfg)) == 3
    assert _prune_dangling_spurs([rails[0], weak], cfg) == [rails[0]]
    divider = replace(weak, raw_wall_ids=(24,))
    assert _prune_dangling_spurs([rails[0], divider], cfg, {24}) == [rails[0], divider]
    assert len(_prune_dangling_spurs([rails[0], branch], cfg)) == 2
    assert [j.kind for j in _classify_wall_junctions([*rails, branch])] == ["T", "T"]
    cross = _make_wall(3, (0.0, -1.0), (0.0, 1.0))
    assert _classify_wall_junctions([rails[0], cross])[0].kind == "X"


def test_stage4_direct_thickness_only_and_independent_votes():
    from dataclasses import replace

    from test_export import _make_wall

    from laserscanverter.geometry.cellplan_milp import _propagate_wall_thickness

    measured = _make_wall(0, (0.0, 0.0), (1.0, 0.0), thickness_m=0.24)
    other = _make_wall(
        1, (0.0, 3.0), (1.0, 3.0), thickness_m=0.26, thickness_source="reveal_estimated"
    )
    near = _make_wall(2, (1.0, 0.0), (2.0, 0.0), thickness_source="prior_default")
    far = _make_wall(3, (2.0, 0.0), (3.0, 0.0), thickness_source="prior_default")
    cfg = CellPlanConfig()
    _, n, f = _propagate_wall_thickness([measured, near, far], cfg)
    assert (n.thickness_source, n.thickness_m, n.thickness_uncertainty_m) == (
        "neighbor_propagated",
        0.24,
        0.02,
    )
    assert n.needs_review and f == far
    for v in (
        replace(other, source_face_ids=(0,)),
        replace(other, thickness_m=0.5),
        replace(other, is_external=False),
    ):
        assert _propagate_wall_thickness([measured, v, far], cfg)[-1] == far
    f = _propagate_wall_thickness([measured, other, far], cfg)[-1]
    assert (f.thickness_source, f.thickness_m) == ("perimeter_consensus", 0.25)


@pytest.mark.parametrize(("distance", "count"), [(0.008, 1), (0.15, 2)])
def test_stage4_preserve_separate_measured_pairs(distance, count):
    from laserscanverter.geometry.hysac_fit import consolidate_wall_centerlines

    prob, _ = _make_synthetic_bev((-1.0, -1.0), 6.0, 3.0, default_class=2)
    faces = [
        WallFaceCandidate(
            i,
            (0.0, y),
            (4.0, y),
            (0.0, 1.0 if i % 2 else -1.0),
            0.0,
            2.8,
            250,
            0.005,
            0.92,
            "adaptive_relative",
            0.90,
            i ^ 1,
        )
        for i, y in enumerate((0.0, 0.12, distance, distance + 0.12))
    ]
    result = consolidate_wall_centerlines(faces, None, _wrap_semantic_bev(prob, (-1.0, -1.0)))
    assert len(result) == count
    assert {i for w in result for i in w.source_face_ids} == set(range(4))


def test_stage4_missing_wall_rejects_room():
    from laserscanverter.geometry.cellplan_milp import _trace_room_polygons

    corners = [(0.0, 0.0), (3.0, 0.0), (3.0, 2.0), (0.0, 2.0)]
    arr = build_exact_2d_arrangement(
        list(zip(corners, corners[1:] + corners[:1], strict=True)), extend_m=0.0
    )
    env = _make_envelope(-1.0, -1.0, 4.0, 3.0)
    args = (arr, np.ones(1, dtype=bool), np.ones(4, dtype=bool), [0.9], env)
    mapping = {i: (i,) for i in range(4)}
    (room,) = _trace_room_polygons(*args, mapping)
    assert room.area_m2 == pytest.approx(6.0)
    del mapping[0]
    diagnostics = []
    assert not _trace_room_polygons(*args, mapping, diagnostics)
    assert "missing wall" in diagnostics[0]


def test_stage4_visible_gap_between_unpaired_faces():
    from laserscanverter.geometry.hysac_fit import consolidate_wall_centerlines

    origin = (-1.0, -1.0)
    prob, _ = _make_synthetic_bev(origin, 6.0, 3.0, default_class=1)
    for y in (0.0, 0.12):
        _paint_bev_rect(prob, origin, 0.0, y - 0.025, 4.0, y + 0.025, cls_id=2, val=0.95)
    faces = [
        WallFaceCandidate(
            i,
            (0.0, y),
            (4.0, y),
            (0.0, 1.0 if i else -1.0),
            0.0,
            2.8,
            250,
            0.005,
            0.92,
            "adaptive_relative",
            0.90,
            None,
        )
        for i, y in enumerate((0.0, 0.12))
    ]
    result = consolidate_wall_centerlines(faces, None, _wrap_semantic_bev(prob, origin))
    assert len(result) == 2
    assert sorted(w.p1_xy[1] for w in result) == pytest.approx([-0.06, 0.18])


def test_stage4_consensus_excludes_ambiguous_faces_and_thin_facades():
    from dataclasses import replace

    from test_export import _make_wall

    from laserscanverter.geometry.cellplan_milp import _propagate_wall_thickness

    a = _make_wall(0, (0.0, 0.0), (1.0, 0.0), thickness_m=0.076)
    b = _make_wall(1, (0.0, 2.0), (1.0, 2.0), thickness_m=0.080)
    facade = _make_wall(
        2, (0.0, 4.0), (1.0, 4.0), thickness_m=0.35, thickness_source="prior_default"
    )
    cfg = CellPlanConfig()
    assert _propagate_wall_thickness([a, b, facade], cfg)[-1] == facade
    exterior = [replace(w, thickness_m=0.30) for w in (a, b)]
    shared = replace(exterior[0], wall_id=3, is_external=False)
    assert _propagate_wall_thickness([*exterior, shared, facade], cfg)[-1] == facade


def test_room_reassembly_preserves_touching_hole_and_all_walls():
    from shapely.geometry import Polygon

    from laserscanverter.geometry.cellplan_milp import _room_rings

    # The top wall and a triangular recess meet at a single junction.
    ring = np.array(
        [(0, 0), (6, 0), (6, 4), (3, 4), (4, 3), (2, 3), (3, 4), (0, 4), (0, 0)], dtype=float
    )
    edges = [ring[i : i + 2] for i in range(len(ring) - 1)]
    for lines in [edges, edges[::2] + edges[1::2], [edge[::-1] for edge in reversed(edges)]]:
        exterior, holes = _room_rings(lines, 23.0)
        room = Polygon(exterior, holes)
        assert room.is_valid and room.area == 23.0
        assert room.exterior.is_ccw and len(holes) == 1 and not room.interiors[0].is_ccw
    with pytest.raises(ValueError, match="cells cover"):
        _room_rings(edges, 24.0)
    with pytest.raises(ValueError, match="unaccounted"):
        _room_rings([*edges, np.array([(0, 0), (1, 1)])], 23.0)
    with pytest.raises(ValueError, match="one valid polygon"):
        _room_rings([*edges, *(edge + 10 for edge in edges)], 46.0)


def test_low_occlusion_recess_needs_independent_door_evidence():
    profiler, bev = _stage2_profile("low_clutter", probability=0.94)
    logs = []
    (door,) = extract_wall_openings(profiler, bev, candidate_log=logs)
    assert door.kind == "door" and door.needs_review and door.z_sill_m == pytest.approx(0.0)
    assert logs[0].needs_review
    for case, prob in [
        ("solid_sill", 0.94),
        ("raised", 0.94),
        ("low_protrusion", 0.94),
        ("low_clutter", 0.45),
    ]:
        profiler, bev = _stage2_profile(case, probability=prob)
        assert all(o.kind != "door" for o in extract_wall_openings(profiler, bev))


def test_thickness_requires_continuation_and_compatible_facade():
    from dataclasses import replace

    from test_export import _make_wall

    from laserscanverter.geometry.cellplan_milp import _propagate_wall_thickness

    w = _make_wall(0, (0.0, 0.0), (2.0, 0.0), thickness_source="prior_default", thickness_m=0.35)
    thin = _make_wall(1, (2.0, 0.0), (3.0, 0.0), thickness_m=0.08)
    reverse = _make_wall(2, (3.0, 0.0), (2.0, 0.0), thickness_m=0.28)
    overlap = replace(reverse, p1_xy=(1.0, 0.0))
    for other in (thin, overlap):
        assert _propagate_wall_thickness([w, other], CellPlanConfig())[0] == w
    assert _propagate_wall_thickness([w, reverse], CellPlanConfig())[0].thickness_m == 0.28


def test_short_fragment_merge_requires_same_fit_and_low_displacement():
    from dataclasses import replace

    from test_export import _make_wall

    from laserscanverter.geometry.cellplan_milp import _merge_collinear_walls

    wall = _make_wall(0, (0.0, 0.0), (2.0, 0.0))
    short = _make_wall(1, (2.0, 0.0), (2.08, 0.004))
    same = replace(short, source_face_ids=wall.source_face_ids)
    assert len(_merge_collinear_walls([wall, same], CellPlanConfig())) == 1
    for other in (short, replace(same, p2_xy=(2.14, 0.008)), replace(same, p2_xy=(2.6, 0.03))):
        assert len(_merge_collinear_walls([wall, other], CellPlanConfig())) == 2


def test_sparse_thickness_votes_require_agreement():
    from laserscanverter.geometry.hysac_fit import _thickness_consensus

    assert _thickness_consensus([0.24, 0.34]) is None
    assert _thickness_consensus([0.24, 0.25, 0.35]) is None
    assert _thickness_consensus([0.24, 0.30]) == pytest.approx(0.27)


def test_cluttered_door_stays_unexported_and_flagged():
    profiler, bev = _stage2_profile("cabinet", probability=0.97)
    logs = []
    assert not extract_wall_openings(profiler, bev, candidate_log=logs)
    assert any(c.rejection_code == "REJECT_FG_OCCLUDED" and c.needs_review for c in logs)


def test_two_sided_returns_do_not_cancel_recess_depth():
    profiler, bev = _stage2_profile("low_clutter", probability=0.94, two_sided=True)
    logs = []
    (door,) = extract_wall_openings(profiler, bev, candidate_log=logs)
    assert door.kind == "door" and door.needs_review
    assert logs[0].door_recovery_blockers == ()
    assert logs[0].pre_recovery_sill_m >= 0.12
    assert logs[0].inward_support_m >= 1.32
    # Both sides of a solid partition are observed over a door-shaped patch.
    # A signed average incorrectly places that patch on the centreline.
    profiler, bev = _stage2_profile("opposite_face", probability=0.94)
    assert not extract_wall_openings(profiler, bev)


def test_door_like_window_records_guard_failure_and_review():
    profiler, bev = _stage2_profile("solid_sill", probability=0.94)
    logs = []
    (window,) = extract_wall_openings(profiler, bev, candidate_log=logs)
    assert window.kind == "window" and window.needs_review
    assert "SOLID_SILL" in logs[0].door_recovery_blockers
    assert logs[0].mean_p_door > 0.75 and logs[0].base_face_frac >= 0.25
    assert logs[0].local_floor_m == pytest.approx(0.0)


def test_measured_rail_survives_disagreeing_default_rail():
    prob, _ = _make_synthetic_bev((-1.0, -1.0), 9.0, 4.0, default_class=0)
    faces = (
        WallFaceCandidate(
            0,
            (0.0, 0.0),
            (4.0, 0.0),
            (0.0, -1.0),
            0.0,
            2.8,
            300,
            0.005,
            0.9,
            "adaptive_relative",
            0.9,
            None,
        ),
        WallFaceCandidate(
            1,
            (4.6, 0.11),
            (6.6, 0.11),
            (0.0, -1.0),
            0.0,
            2.8,
            200,
            0.005,
            0.9,
            "adaptive_relative",
            0.9,
            2,
        ),
        WallFaceCandidate(
            2,
            (4.6, 0.37),
            (6.6, 0.37),
            (0.0, 1.0),
            0.0,
            2.8,
            200,
            0.005,
            0.9,
            "adaptive_relative",
            0.9,
            1,
        ),
    )
    result = consolidate_wall_centerlines(faces, None, _wrap_semantic_bev(prob, (-1.0, -1.0)))
    assert len(result) == 2
    measured = next(w for w in result if w.thickness_source == "twin_face_measured")
    assert measured.source_face_ids == (1, 2)
    assert measured.thickness_m == pytest.approx(0.26)
    assert measured.p1_xy[1] == pytest.approx(0.24)


def test_local_reveal_inference_stays_on_same_facade(monkeypatch):
    from laserscanverter.geometry import hysac_fit

    prob, _ = _make_synthetic_bev((-1.0, -1.0), 14.0, 5.0, default_class=0)
    faces = tuple(
        WallFaceCandidate(
            i,
            (x0, y),
            (x1, y),
            (0.0, -1.0),
            0.0,
            2.8,
            300,
            0.005,
            0.9,
            "adaptive_relative",
            0.9,
            None,
        )
        for i, (x0, x1, y) in enumerate(
            ((0.0, 1.0, 0.0), (1.2, 4.5, 0.0), (10.0, 12.0, 0.0), (0.0, 4.0, 2.0))
        )
    )
    monkeypatch.setattr(
        hysac_fit,
        "estimate_exterior_reveal_thickness",
        lambda face, *args, **kwargs: (0.29, "reveal_estimated") if face.face_id == 0 else None,
    )
    voxel_field = _make_voxel_field(np.zeros((1, 3)), np.array([[0.0, 1.0, 0.0]]))
    result = consolidate_wall_centerlines(
        faces, voxel_field, _wrap_semantic_bev(prob, (-1.0, -1.0))
    )
    by_face = {fid: w for w in result for fid in w.source_face_ids}
    assert by_face[1].thickness_m == pytest.approx(0.29)
    assert by_face[1].thickness_source == "neighbor_propagated"
    for idx in (2, 3):
        assert by_face[idx].thickness_source == "prior_default"
        assert by_face[idx].thickness_m == pytest.approx(0.35)


def test_short_inferred_continuation_merges_without_overstating_measurement():
    from dataclasses import replace

    from test_export import _make_wall

    from laserscanverter.geometry.cellplan_milp import _merge_collinear_walls

    wall = _make_wall(0, (0.0, 0.0), (2.0, 0.0))
    tail = replace(
        _make_wall(1, (2.0, 0.0), (2.2, 0.0), thickness_source="neighbor_propagated"),
        source_face_ids=wall.source_face_ids,
    )
    (merged,) = _merge_collinear_walls([wall, tail], CellPlanConfig())
    assert merged.p2_xy == tail.p2_xy and merged.needs_review
    for other in (
        replace(tail, source_face_ids=(7,)),
        replace(tail, p2_xy=(2.5, 0.0)),
        replace(tail, p2_xy=(2.2, 0.015)),
        replace(tail, thickness_m=0.23),
    ):
        assert len(_merge_collinear_walls([wall, other], CellPlanConfig())) == 2


def test_local_twin_fit_uses_overlapping_face_and_preserves_reference():
    from dataclasses import replace

    from test_export import _make_wall

    from laserscanverter.geometry.cellplan_milp import _local_twin_fit

    origin = (-1.0, -1.0)
    prob, _ = _make_synthetic_bev(origin, 6.0, 3.0, default_class=2)
    bev = _wrap_semantic_bev(prob, origin)

    def face(i, start, stop, y, normal, pair):
        return WallFaceCandidate(
            i,
            (start, y),
            (stop, y),
            (0.0, normal),
            0.0,
            2.8,
            500,
            0.004,
            0.91,
            "adaptive_relative",
            0.92,
            pair,
        )

    faces = {
        0: face(0, 0.0, 3.0, -0.04, -1.0, 1),
        1: face(1, 2.6, 3.0, 0.04, 1.0, 0),
        2: face(2, 0.0, 1.9, 0.16, 1.0, None),
    }
    wall = replace(
        _make_wall(0, (0.0, 0.0), (2.3, 0.0), thickness_m=0.08, is_external=False),
        source_face_ids=(0, 1, 2),
    )
    fitted = _local_twin_fit(wall, faces, bev)
    assert fitted.thickness_m == pytest.approx(0.2)
    assert fitted.body_offset_m == pytest.approx(0.06)
    assert fitted.source_face_ids == (0, 2)
    assert fitted.p1_xy == wall.p1_xy and fitted.p2_xy == wall.p2_xy
    profiler = StreamingOpeningProfiler((fitted,), _make_envelope(-1.0, -1.0, 5.0, 3.0))
    assert profiler._compiled[0].p1 == pytest.approx([0.0, 0.06])
    reverse = _local_twin_fit(replace(wall, p1_xy=wall.p2_xy, p2_xy=wall.p1_xy), faces, bev)
    assert reverse.body_offset_m == pytest.approx(-0.06)
    inherited = replace(wall, thickness_source="neighbor_propagated")
    for bad in (
        replace(faces[2], p2_xy=(0.5, 0.16)),
        replace(faces[2], normal_xy=(0.0, -1.0)),
        replace(faces[2], fit_rmse_m=0.04),
        replace(faces[2], tile_support_frac=0.3),
    ):
        assert _local_twin_fit(wall, {**faces, 2: bad}, bev) == inherited
    assert _local_twin_fit(wall, {**faces, 1: replace(faces[1], p1_xy=(0.0, 0.04))}, bev) == wall
    unseen = replace(bev, seen_mask=np.zeros_like(bev.seen_mask))
    assert _local_twin_fit(wall, faces, unseen) == inherited


def test_partition_labels_follow_open_paths():
    from laserscanverter.geometry.cellplan_milp import _room_components

    ring = [(0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0)]
    arr = build_exact_2d_arrangement(
        list(zip(ring, ring[1:] + ring[:1], strict=True))
        + [((1.0, 0.0), (1.0, 2.0)), ((0.0, 1.0), (2.0, 1.0))],
        extend_m=0.0,
    )
    active = np.ones(len(arr.cells), dtype=bool)
    edges = np.ones(len(arr.edges), dtype=bool)
    inside = [e for e in arr.edges if min(e.cell_left, e.cell_right) >= 0]
    assert len(inside) == 4
    link = inside[0]
    assert len(set(_room_components(arr, active, edges))) == 4
    for e in inside[1:]:
        edges[e.edge_id] = False
    labels = _room_components(arr, active, edges)
    assert labels[link.cell_left] == labels[link.cell_right]


def test_hysac_excludes_out_of_raster_voxels_before_height_lookup():
    env = _make_envelope(-1.0, -1.0, 6.0, 6.0)
    prob, _ = _make_synthetic_bev((0.0, 0.0), 3.0, 3.0, default_class=0)
    bev = _wrap_semantic_bev(prob, (0.0, 0.0))
    xyz = np.array([(x, 1.0, 1.0) for x in (-0.5, 0.5, 1.0, 1.5, 4.0)])
    field = _make_voxel_field(xyz, np.tile([0.0, 1.0, 0.0], (len(xyz), 1)))
    assert extract_hysac_wall_faces(field, bev, env) == ()


def test_closure_cost_preserves_supported_openings_and_short_joins():
    from laserscanverter.geometry.cellplan_milp import _closure_penalty

    blank = np.zeros(100)
    assert _closure_penalty(1.88, blank, blank) > 0
    assert _closure_penalty(0.24, blank, blank) == 0
    assert _closure_penalty(1.88, blank, np.ones(100)) == 0
    assert _closure_penalty(1.88, np.ones(100), blank) == 0


def test_pane_plane_rejects_sparse_and_mixed_returns():
    from laserscanverter.geometry.openings_uz import _pane_plane

    sums = np.full((20, 20), -0.6)
    counts = np.full((20, 20), 3)

    def fit():
        return _pane_plane((sums, counts), 0.1, 0, 2, 0, 2)

    assert fit() == pytest.approx(-0.20)
    sums[:10] = 0.45
    assert fit() is None
    counts[:16] = 0
    assert fit() is None


def test_floor_continuity_requires_opposite_sides_and_clear_headroom():
    from laserscanverter.geometry.openings_uz import _accumulate_passage, _clear_spans

    wall = WallSegment(
        0,
        (0.0, 0.0),
        (1.0, 0.0),
        0.35,
        "prior_default",
        0.0,
        2.8,
        True,
        0.175,
        -0.175,
        None,
        None,
        None,
        (),
        0.0,
        None,
        0.1,
        unsupported_closure=True,
    )
    grid = np.zeros((10, 8), dtype=np.int64)
    u, d, z = np.meshgrid(
        np.arange(0.05, 1, 0.1), [-0.23, -0.13, -0.04, 0.04, 0.13, 0.23], [0.0, 0.0, 2.8]
    )

    def add(mask):
        _accumulate_passage(grid, wall, u[mask], d[mask], z[mask])

    add(d < 0.175)
    assert _clear_spans(grid) == []
    add(d >= 0.175)
    assert np.array(_clear_spans(grid)) == pytest.approx(np.array([[0.1, 0.9]]))
    _accumulate_passage(grid, wall, np.array([0.45]), np.array([0.0]), np.array([1.0]))
    assert _clear_spans(grid) == []
    grid[:, 6:] = 0
    assert _clear_spans(grid) == []


def test_gate_trace_counts_only_in_frame_and_preserves_output():
    env = _make_envelope(-1.0, -1.0, 6.0, 6.0)
    prob, _ = _make_synthetic_bev((0.0, 0.0), 3.0, 3.0, default_class=0)
    bev = _wrap_semantic_bev(prob, (0.0, 0.0))
    xyz = np.array([(x, 1.0, 1.0) for x in (-0.5, 0.5, 1.0, 1.5, 4.0)])
    field = _make_voxel_field(xyz, np.tile([0.0, 1.0, 0.0], (len(xyz), 1)))
    trace = {}
    result = extract_hysac_wall_faces(field, bev, env, trace=trace)
    assert result == extract_hysac_wall_faces(field, bev, env)
    assert trace["vertical"].sum() == 3
    assert trace["semantic_gate"].sum() == trace["after_rescue"].sum() == 0
