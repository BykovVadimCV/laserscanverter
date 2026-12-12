from __future__ import annotations

import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from laserscanverter.contracts import (
    BEV_CHANNELS_8,
    BEV_CHANNELS_14,
    SEM_CLASSES_8,
    BEVRasterBundle,
    LevelEnvelope,
    ModelMetadata,
    PointChunk,
    VoxelField,
    VoxelFlags,
)
from laserscanverter.ingest import E57Stream
from laserscanverter.perception import (
    StreamingBEVRasterizer,
    apply_d4_forward,
    apply_d4_inverse_orient,
    apply_d4_inverse_scalar,
    build_plannet_resnet34,
    build_smp_unet_resnet,
    compute_tile_origins,
    describe_checkpoint,
    expand_plannet_channels,
    gate_class7_hallucinations,
    infer_bev,
    load_bev_model,
    make_hann_cola_window,
    rasterize_level_bev,
)
from laserscanverter.perception.bev_raster import (
    BAND_MARGIN_M,
    BELOW_DEPTH_M,
    DENSITY_REF,
    FLOOR_TOL_M,
    LOW_TOP_M,
    MID_TOP_M,
    PIXEL_M,
    Z_BIN_M,
)
from laserscanverter.perception.infer_bev import D4_VIEWS
from laserscanverter.preprocess import StreamingVoxelCore, isolate_levels, run_reflection_gate


def _make_flat_envelope(
    x0: float = 0.0,
    y0: float = 0.0,
    x1: float = 6.0,
    y1: float = 4.0,
    z_floor: float = 0.0,
    z_ceil: float = 2.7,
) -> LevelEnvelope:
    hf_cell = 0.50
    hf_w = int(math.ceil((x1 - x0) / hf_cell))
    hf_h = int(math.ceil((y1 - y0) / hf_cell))
    hull_cell = 0.20
    hull_w = int(math.ceil((x1 - x0) / hull_cell))
    hull_h = int(math.ceil((y1 - y0) / hull_cell))
    return LevelEnvelope(
        schema_version="1.0",
        level_id=0,
        label="L1",
        z_floor_median_m=z_floor,
        z_ceil_median_m=z_ceil,
        z_bounds_m=(z_floor - 0.40, z_ceil + 0.25),
        hf_origin_xy=(x0, y0),
        hf_cell_m=hf_cell,
        z_floor_grid=np.full((hf_h, hf_w), z_floor, dtype=np.float32),
        z_ceil_grid=np.full((hf_h, hf_w), z_ceil, dtype=np.float32),
        z_floor_observed_mask=np.ones((hf_h, hf_w), dtype=bool),
        z_ceil_observed_mask=np.ones((hf_h, hf_w), dtype=bool),
        hull_origin_xy=(x0, y0),
        hull_cell_m=hull_cell,
        interior_hull_mask=np.ones((hull_h, hull_w), dtype=bool),
        bev_context_mask=np.ones((hull_h, hull_w), dtype=bool),
        alpha_boundary_xy=None,
        ceiling_coverage_ratio=1.0,
        seeded_by_cameras=False,
        camera_origins_xy=np.empty((0, 2), dtype=np.float64),
        warnings=(),
    )


def _reference_netinput_scalar(
    pts: np.ndarray,
    origin_xy: tuple[float, float],
    shape_hw: tuple[int, int],
    z_floor: float,
    z_ceil: float,
) -> np.ndarray:
    """Exact reference implementation matching simscan/netinput.py scalar slicing."""
    height, width = shape_hw
    top = z_ceil - z_floor
    nz = max(1, int(math.floor((top - 2.0 * BAND_MARGIN_M) / Z_BIN_M)))
    vox = np.zeros(height * width * nz, dtype=np.uint16)
    fl = np.zeros(height * width, dtype=bool)
    cl = np.zeros(height * width, dtype=bool)
    bl = np.zeros(height * width, dtype=bool)
    cnt = np.zeros(height * width, dtype=np.int64)

    j = np.floor((pts[:, 0] - origin_xy[0]) / PIXEL_M).astype(np.int64)
    ii = height - 1 - np.floor((pts[:, 1] - origin_xy[1]) / PIXEL_M).astype(np.int64)
    ok = (ii >= 0) & (ii < height) & (j >= 0) & (j < width)
    h = pts[:, 2] - z_floor
    flat = ii * width + j
    fl[flat[ok & (np.abs(h) < FLOOR_TOL_M)]] = True
    cl[flat[ok & (np.abs(h - top) < FLOOR_TOL_M)]] = True
    bl[flat[ok & (h < -BAND_MARGIN_M) & (h > -BELOW_DEPTH_M)]] = True
    inner = ok & (h > FLOOR_TOL_M) & (h < top - FLOOR_TOL_M)
    cnt += np.bincount(flat[inner], minlength=height * width)
    k = np.floor((h - BAND_MARGIN_M) / Z_BIN_M).astype(np.int64)
    band = ok & (k >= 0) & (k < nz)
    np.add.at(vox, flat[band] * nz + k[band], 1)

    vox3 = vox.reshape(height, width, nz)
    occ = vox3 > 0
    zc = BAND_MARGIN_M + (np.arange(nz) + 0.5) * Z_BIN_M
    ch = np.zeros((8, height, width), dtype=np.float32)
    for c_idx, mask in enumerate(
        (zc < LOW_TOP_M, (zc >= LOW_TOP_M) & (zc < MID_TOP_M), zc >= MID_TOP_M)
    ):
        if mask.any():
            ch[c_idx] = occ[..., mask].mean(-1)
    ch[3] = fl.reshape(height, width)
    ch[4] = cl.reshape(height, width)
    ch[5] = np.clip(np.log1p(cnt.reshape(height, width)) / math.log1p(DENSITY_REF), 0.0, 1.0)
    up = np.zeros_like(occ)
    dn = np.zeros_like(occ)
    up[..., :-1] = occ[..., 1:]
    dn[..., 1:] = occ[..., :-1]
    vert = occ & up & dn
    tot = vox3.sum(-1, dtype=np.int64)
    ch[6] = np.where(tot > 0, (vox3 * vert).sum(-1, dtype=np.int64) / np.maximum(tot, 1), 0.0)
    ch[7] = bl.reshape(height, width)
    return ch


def _require_real_perception_paths(scan_name: str) -> tuple[Path, Path]:
    e57_dir = os.environ.get("LASERSCANVERTER_REAL_E57_DIR")
    ckpt_env = os.environ.get("LASERSCANVERTER_BEST_WALL_PT")
    if not e57_dir or not ckpt_env:
        pytest.skip(
            "Set LASERSCANVERTER_REAL_E57_DIR and LASERSCANVERTER_BEST_WALL_PT "
            "to run real-scan Tier 3 verification"
        )
    scan_path = Path(e57_dir) / scan_name
    ckpt_path = Path(ckpt_env)
    if not scan_path.is_file() or not ckpt_path.is_file():
        pytest.skip(f"Missing real scan ({scan_path}) or checkpoint ({ckpt_path})")
    return scan_path, ckpt_path


def test_t3_u1_lazy_torch_import_firewall() -> None:
    code = (
        "import sys; "
        "import laserscanverter.contracts; "
        "import laserscanverter.perception; "
        "import laserscanverter.perception.bev_raster; "
        "assert 'torch' not in sys.modules, 'torch eagerly imported'; "
        "assert 'segmentation_models_pytorch' not in sys.modules"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_t3_u2_bev_raster_flat_parity_and_stepped_slabs() -> None:
    rng = np.random.default_rng(101)
    env = _make_flat_envelope(0.0, 0.0, 6.0, 4.0, z_floor=0.0, z_ceil=2.7)
    pts = np.column_stack(
        (
            rng.uniform(0.2, 5.8, size=50_000),
            rng.uniform(0.2, 3.8, size=50_000),
            rng.uniform(-0.8, 2.72, size=50_000),
        )
    )
    # Add dense floor & ceiling points inside FLOOR_TOL_M = 0.03 m.
    fl_pts = np.column_stack(
        (
            rng.uniform(0.5, 5.5, 5_000),
            rng.uniform(0.5, 3.5, 5_000),
            rng.uniform(-0.02, 0.02, 5_000),
        )
    )
    cl_pts = np.column_stack(
        (rng.uniform(0.5, 5.5, 5_000), rng.uniform(0.5, 3.5, 5_000), rng.uniform(2.68, 2.72, 5_000))
    )
    all_pts = np.vstack((pts, fl_pts, cl_pts))

    r_single = StreamingBEVRasterizer(env, pad_m=0.0)
    r_single.accumulate_chunk(PointChunk(station_id=0, chunk_index=0, xyz=all_pts))
    bundle = r_single.finalize()

    ref = _reference_netinput_scalar(all_pts, bundle.origin_xy, bundle.shape_hw, 0.0, 2.7)
    assert float(np.max(np.abs(bundle.tensor - ref))) < 1e-6

    # 4-chunk streaming equivalence must be bit-exact.
    r_stream = StreamingBEVRasterizer(env, pad_m=0.0)
    for idx, part in enumerate(np.array_split(all_pts, 4)):
        r_stream.accumulate_chunk(PointChunk(station_id=0, chunk_index=idx, xyz=part))
    bundle_s = r_stream.finalize()
    assert np.array_equal(bundle.tensor, bundle_s.tensor)

    # Stepped floor (+0.18 m) & dropped ceiling (4.10 m west vs 2.65 m east) nearest-cell test.
    hf_w, hf_h = 12, 8  # 6 m x 4 m at 0.50 m
    z_fl = np.zeros((hf_h, hf_w), dtype=np.float32)
    z_fl[:, 6:] = 0.18
    z_cl = np.full((hf_h, hf_w), 4.10, dtype=np.float32)
    z_cl[:, 6:] = 2.65
    stepped_env = LevelEnvelope(
        schema_version="1.0",
        level_id=0,
        label="L1",
        z_floor_median_m=0.0,
        z_ceil_median_m=4.10,
        z_bounds_m=(-0.40, 4.35),
        hf_origin_xy=(0.0, 0.0),
        hf_cell_m=0.50,
        z_floor_grid=z_fl,
        z_ceil_grid=z_cl,
        z_floor_observed_mask=np.ones((hf_h, hf_w), dtype=bool),
        z_ceil_observed_mask=np.ones((hf_h, hf_w), dtype=bool),
        hull_origin_xy=(0.0, 0.0),
        hull_cell_m=0.20,
        interior_hull_mask=np.ones((20, 30), dtype=bool),
        bev_context_mask=np.ones((20, 30), dtype=bool),
        alpha_boundary_xy=None,
        ceiling_coverage_ratio=1.0,
        seeded_by_cameras=False,
        camera_origins_xy=np.empty((0, 2), dtype=np.float64),
        warnings=(),
    )
    # Stepped floor (+0.18 east) and ceilings (4.10 west, 2.65 east) right up to seam x=3.0.
    xs_w = np.arange(0.1, 2.99, 0.02)
    xs_e = np.arange(3.01, 5.90, 0.02)
    ys = np.arange(0.5, 3.5, 0.02)
    gx_e, gy_e = np.meshgrid(xs_e, ys, indexing="ij")
    step_floor_pts = np.column_stack((gx_e.ravel(), gy_e.ravel(), np.full(gx_e.size, 0.18)))
    ceil_e_pts = np.column_stack((gx_e.ravel(), gy_e.ravel(), np.full(gx_e.size, 2.65)))
    gx_w, gy_w = np.meshgrid(xs_w, ys, indexing="ij")
    ceil_w_pts = np.column_stack((gx_w.ravel(), gy_w.ravel(), np.full(gx_w.size, 4.10)))
    step_pts = np.vstack((step_floor_pts, ceil_e_pts, ceil_w_pts))

    r_step = StreamingBEVRasterizer(stepped_env, pad_m=0.0)
    r_step.accumulate_chunk(PointChunk(station_id=0, chunk_index=0, xyz=step_pts))
    step_bev = r_step.finalize()

    # Zero false occ_low mass from the +18 cm stepped kitchen floor!
    assert float(step_bev.tensor[0].sum()) == 0.0
    # Seam ceil_vis across x in [2.75, 3.25] remains high (no bilinear phantom mid-air blend).
    j_lo = int((2.75 - step_bev.origin_xy[0]) / PIXEL_M)
    j_hi = int((3.25 - step_bev.origin_xy[0]) / PIXEL_M)
    seam_ceil_vis = float(step_bev.tensor[4, 40:160, j_lo:j_hi].mean())
    assert seam_ceil_vis >= 0.85


def test_t3_u3_bev_14ch_voxel_projection() -> None:
    env = _make_flat_envelope(0.0, 0.0, 6.0, 4.0, z_floor=0.0, z_ceil=2.7)
    # Build a synthetic VoxelField with a vertical wall at y=1.0 (full height 0..2.68 m)
    # and a low counter at y=2.5 (height 0.15..0.90 m).
    xs = np.arange(0.5, 5.5, 0.03)
    zs_wall = np.arange(0.15, 2.68, 0.03)
    gx_w, gz_w = np.meshgrid(xs, zs_wall, indexing="ij")
    wall_xyz = np.column_stack((gx_w.ravel(), np.full(gx_w.size, 1.0), gz_w.ravel())).astype(
        np.float32
    )
    wall_n = np.tile(np.array([0.0, 1.0, 0.0], dtype=np.float32), (len(wall_xyz), 1))

    zs_cnt = np.arange(0.15, 0.90, 0.03)
    gx_c, gz_c = np.meshgrid(xs, zs_cnt, indexing="ij")
    cnt_xyz = np.column_stack((gx_c.ravel(), np.full(gx_c.size, 2.5), gz_c.ravel())).astype(
        np.float32
    )
    cnt_n = np.tile(np.array([0.0, 1.0, 0.0], dtype=np.float32), (len(cnt_xyz), 1))

    v_xyz = np.vstack((wall_xyz, cnt_xyz))
    v_n = np.vstack((wall_n, cnt_n))
    n_v = len(v_xyz)
    vf = VoxelField(
        schema_version="1.0",
        voxel_m=0.03,
        key_encoding="int64_21bit",
        local_origin_shift=(0.0, 0.0, 0.0),
        total_raw_points_ingested=n_v,
        packed_keys=np.arange(n_v, dtype=np.int64),
        xyz=v_xyz,
        counts=np.ones(n_v, dtype=np.uint32),
        z_min=v_xyz[:, 2],
        z_max=v_xyz[:, 2],
        normals=v_n,
        planarity=np.full(n_v, 0.92, dtype=np.float32),
        linearity=np.zeros(n_v, dtype=np.float32),
        curvature=np.full(n_v, 0.005, dtype=np.float32),
        gap_frac=np.zeros(n_v, dtype=np.float32),
        flags=np.full(n_v, int(VoxelFlags.IS_PLANAR | VoxelFlags.IS_VERTICAL), dtype=np.uint8),
        primary_sid=np.full(n_v, -1, dtype=np.int16),
        intensity_mean=None,
        rgb_mean=None,
        normal_source="pca_bilateral",  # type: ignore[arg-type]
        normal_audit=None,  # type: ignore[arg-type]
        peak_ram_mb_measured=0.0,
        warnings=(),
    )

    r14 = StreamingBEVRasterizer(env, channels=BEV_CHANNELS_14, pad_m=0.0)
    r14.accumulate_chunk(PointChunk(station_id=0, chunk_index=0, xyz=v_xyz.astype(np.float64)))
    bev14 = r14.finalize(voxel_field=vf)

    assert bev14.tensor.shape[0] == 14
    assert bev14.channel_names == BEV_CHANNELS_14
    # Wall row (y=1.0) has lintel_occ == 1.0, ceil_contact > 0.85; counter (y=2.5) has 0.0.
    wall_i = bev14.shape_hw[0] - 1 - int((1.0 - bev14.origin_xy[1]) / PIXEL_M)
    cnt_i = bev14.shape_hw[0] - 1 - int((2.5 - bev14.origin_xy[1]) / PIXEL_M)
    wall_cols = slice(40, 200)
    assert float(bev14.tensor[8, wall_i, wall_cols].max()) == 1.0  # lintel_occ
    assert float(bev14.tensor[13, wall_i, wall_cols].max()) > 0.85  # ceil_contact
    assert float(bev14.tensor[8, cnt_i, wall_cols].max()) == 0.0  # counter has no lintel
    assert float(bev14.tensor[13, cnt_i, wall_cols].max()) == 0.0  # counter has no ceil contact


def test_t3_u4_model_registry_dual_zero_init_smp_and_license(tmp_path: Path) -> None:
    import torch

    torch.manual_seed(0)
    model_8 = build_plannet_resnet34(in_channels=8, n_classes=8, width=32)
    model_8.eval()
    ckpt_8 = tmp_path / "plannet8.pt"
    torch.save({"model": model_8.state_dict()}, ckpt_8)

    meta_8 = describe_checkpoint(ckpt_8)
    assert meta_8.arch == "plannet_resnet34"
    assert meta_8.in_channels == 8
    assert meta_8.channel_names == BEV_CHANNELS_8
    assert meta_8.aux_heads == ("dist", "orient", "heights")

    loaded_8, _ = load_bev_model(ckpt_8, device="cpu")
    loaded_14, meta_14 = load_bev_model(ckpt_8, device="cpu", expand_to_14ch=True)
    assert meta_14.in_channels == 14
    assert meta_14.channel_names == BEV_CHANNELS_14
    assert meta_14.expanded_from_channels == 8

    x8 = torch.randn(1, 8, 64, 64)
    extra_6 = torch.randn(1, 6, 64, 64) * 5.0
    x14 = torch.cat([x8, extra_6], dim=1)
    with torch.inference_mode():
        y8 = loaded_8(x8)
        y14 = loaded_14(x14)

    max_diff = float((y8["sem"] - y14["sem"]).abs().max().item())
    assert max_diff <= 1e-5, f"dual zero-init logit diff {max_diff} > 1e-5"
    assert torch.equal(y8["sem"].argmax(dim=1), y14["sem"].argmax(dim=1))

    # Pure-Torch SmpUnetResNet34 strict=True round-trip without segmentation_models_pytorch.
    smp_ref = build_smp_unet_resnet("smp_unet_resnet34", in_channels=8, out_channels=13)
    smp_ref.eval()
    smp_path = tmp_path / "smp34.pt"
    torch.save({"state_dict": smp_ref.state_dict()}, smp_path)
    smp_loaded, smp_meta = load_bev_model(smp_path, device="cpu")
    assert smp_meta.arch == "smp_unet_resnet34"
    assert smp_meta.aux_heads == ("dist", "orient", "heights")
    with torch.inference_mode():
        out_ref = smp_ref(x8)["sem"]
        out_load = smp_loaded(x8)["sem"]
    assert torch.allclose(out_ref, out_load, atol=1e-6)

    # Blocked non-commercial license raises ValueError.
    nc_ckpt = tmp_path / "convnextv2_nc.pt"
    torch.save(
        {
            "state_dict": model_8.state_dict(),
            "laserscanverter_meta": {
                "arch": "plannet_resnet34",
                "in_channels": 8,
                "channel_names": list(BEV_CHANNELS_8),
                "license_id": "CC-BY-NC-4.0",
            },
        },
        nc_ckpt,
    )
    with pytest.raises(ValueError, match="Blocked non-commercial"):
        describe_checkpoint(nc_ckpt)

    # expand_plannet_channels rejects invalid target.
    with pytest.raises(ValueError):
        expand_plannet_channels(loaded_8, target_channels=8)


def test_t3_u5_exact_d4_vector_equivariance() -> None:
    # Verify exact double-angle (cos 2theta, sin 2theta) equivariance across 8 D4 views & 7 angles.
    angles_deg = (0.0, 22.5, 45.0, 67.5, 90.0, 112.5, 157.5)
    size = 32
    yy, xx = np.indices((size, size), dtype=np.float32)
    max_err = 0.0

    for deg in angles_deg:
        theta = math.radians(deg)
        c2 = math.cos(2.0 * theta)
        s2 = math.sin(2.0 * theta)
        orient = np.zeros((2, size, size), dtype=np.float32)
        orient[0] = c2 * (1.0 + 0.1 * np.sin(xx * 0.2))
        orient[1] = s2 * (1.0 + 0.1 * np.cos(yy * 0.2))
        # Build a 14-ch tensor carrying (c2, s2) at channels 11, 12 to test forward transform too.
        t14 = np.zeros((14, size, size), dtype=np.float32)
        t14[11] = orient[0]
        t14[12] = orient[1]

        for k, hflip in D4_VIEWS:
            fwd = apply_d4_forward(t14, k, hflip, cos2_sin2_indices=(11, 12))
            inv_orient = apply_d4_inverse_orient(fwd[11:13], k, hflip)
            err = float(np.max(np.abs(inv_orient - orient)))
            max_err = max(max_err, err)

            # Scalar round-trip check.
            inv_scalar = apply_d4_inverse_scalar(fwd[0:1], k, hflip)
            assert np.array_equal(inv_scalar, t14[0:1])

    assert max_err <= 1e-6, f"D4 vector round-trip error {max_err} > 1e-6"


def test_t3_u6_hann_cola_seam_continuity() -> None:
    size = 1024
    tile_px = 512
    overlap_px = 256
    win = make_hann_cola_window(tile_px)
    y_starts = compute_tile_origins(size, tile_px, overlap_px)
    x_starts = compute_tile_origins(size, tile_px, overlap_px)

    # Synthetic tile-edge bias (+0.35 linear ramp across outer 48 px halo).
    coord = np.arange(tile_px, dtype=np.float32)
    edge_1d = np.minimum(coord, (tile_px - 1) - coord)
    edge_dist = np.minimum(edge_1d[:, None], edge_1d[None, :])
    tile_bias = np.clip((48.0 - edge_dist) / 48.0, 0.0, 1.0) * 0.35

    acc = np.zeros((size, size), dtype=np.float32)
    w_acc = np.zeros((size, size), dtype=np.float32)
    for y0 in y_starts:
        for x0 in x_starts:
            acc[y0 : y0 + tile_px, x0 : x0 + tile_px] += (1.0 + tile_bias) * win
            w_acc[y0 : y0 + tile_px, x0 : x0 + tile_px] += win

    stitched = acc / w_acc
    # Evaluate interior (excluding outer 48 px of the whole 1024x1024 frame).
    interior = stitched[48:-48, 48:-48]
    seam_max_err = float(np.max(np.abs(interior - 1.0)))
    seam_rms = float(np.sqrt(np.mean((interior - 1.0) ** 2)))
    grad_jump = float(
        max(
            np.max(np.abs(np.diff(interior, axis=0))),
            np.max(np.abs(np.diff(interior, axis=1))),
        )
    )
    assert seam_max_err <= 0.015
    assert seam_rms <= 0.003
    assert grad_jump <= 0.001


def test_t3_u7_uncertainty_and_temperature_calibration() -> None:
    rng = np.random.default_rng(55)
    n_pix = 20_000
    n_cls = 8
    # Sample gt from calibrated true_logits, then simulate 2.5x overconfident model logits.
    true_logits = rng.normal(0.0, 1.5, size=(n_cls, n_pix)).astype(np.float64)
    dominant = rng.integers(0, n_cls, size=n_pix)
    is_boundary = rng.random(n_pix) < 0.25
    true_logits[dominant, np.arange(n_pix)] += np.where(is_boundary, 1.0, 4.5)
    shifted_t = true_logits - np.max(true_logits, axis=0, keepdims=True)
    true_probs = np.exp(shifted_t) / np.sum(np.exp(shifted_t), axis=0, keepdims=True)
    cdf = np.cumsum(true_probs, axis=0)
    gt = (rng.random(n_pix)[None, :] > cdf).sum(axis=0).astype(np.int64)
    gt = np.clip(gt, 0, n_cls - 1)
    logits = (true_logits * 2.5).astype(np.float32)

    def softmax_2d(lg: np.ndarray, temp: float) -> np.ndarray:
        sc = lg / temp
        sc = sc - np.max(sc, axis=0, keepdims=True)
        ex = np.exp(sc)
        return ex / np.sum(ex, axis=0, keepdims=True)

    def ece_score(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
        conf = probs.max(axis=0)
        pred = probs.argmax(axis=0)
        acc = (pred == labels).astype(np.float64)
        edges = np.linspace(0.0, 1.0, n_bins + 1)
        ece = 0.0
        for b in range(n_bins):
            m = (conf >= edges[b]) & (conf < edges[b + 1] if b < n_bins - 1 else conf <= 1.0)
            if np.any(m):
                ece += float(np.mean(m)) * abs(float(np.mean(acc[m])) - float(np.mean(conf[m])))
        return ece

    p_raw = softmax_2d(logits, 1.0)
    best_t = 1.0
    best_nll = float("inf")
    for t_cand in np.linspace(0.5, 4.0, 71):
        p_t = softmax_2d(logits, float(t_cand))
        nll = -float(np.mean(np.log(np.clip(p_t[gt, np.arange(n_pix)], 1e-12, 1.0))))
        if nll < best_nll:
            best_nll = nll
            best_t = float(t_cand)

    p_cal = softmax_2d(logits, best_t)
    assert np.array_equal(p_raw.argmax(axis=0), p_cal.argmax(axis=0))
    ece_raw = ece_score(p_raw, gt)
    ece_cal = ece_score(p_cal, gt)
    assert ece_cal <= ece_raw * 0.50, f"ECE did not drop >=50%: {ece_raw:.4f} -> {ece_cal:.4f}"

    entropy = -np.sum(p_cal * np.log(np.clip(p_cal, 1e-12, 1.0)), axis=0) / math.log(n_cls)
    correct = p_cal.argmax(axis=0) == gt
    assert float(np.median(entropy[~correct])) > 2.0 * float(np.median(entropy[correct]))
    assert np.all(np.isfinite(entropy))


def test_t3_u8_multicue_class7_physical_gate() -> None:
    h, w = 128, 128
    base_prob = np.zeros((8, h, w), dtype=np.float32)
    base_prob[1] = 0.90  # room background
    base_prob[0] = 0.10
    # Candidate 40x40 class-7 blob (1600 px) in center.
    base_prob[:, 44:84, 44:84] = 0.02
    base_prob[7, 44:84, 44:84] = 0.86

    empty_f = np.zeros((h, w), dtype=np.float32)
    empty_b = np.zeros((h, w), dtype=bool)

    # (A) Single-story occlusion hole (no below_floor, no sloped stair) -> suppressed.
    p_a, sem_a, g_a, kept_a, supp_a = gate_class7_hallucinations(
        base_prob, empty_f, empty_b, empty_b, n_levels=1
    )
    assert int((sem_a == 7).sum()) == 0 and supp_a == 1 and kept_a == 0
    assert float(np.max(np.abs(p_a.sum(axis=0) - 1.0))) < 1e-6

    # (B) 2-story duplex stairwell (level overlap + sloped stair) -> kept.
    overlap_b = np.zeros((h, w), dtype=bool)
    overlap_b[40:88, 40:88] = True
    sloped_b = np.zeros((h, w), dtype=bool)
    sloped_b[44:84, 44:64] = True
    p_b, sem_b, _, kept_b, supp_b = gate_class7_hallucinations(
        base_prob, empty_f, empty_b, sloped_b, n_levels=2, overlap_other_level_mask=overlap_b
    )
    assert int((sem_b == 7).sum()) == 1600 and kept_b == 1 and supp_b == 0
    assert float(np.max(np.abs(p_b.sum(axis=0) - 1.0))) < 1e-6

    # (C) Single-story sunken basement stair (deep_below > 0.35 m + sloped stair) -> kept.
    deep_c = np.zeros((h, w), dtype=bool)
    deep_c[44:84, 44:64] = True
    p_c, sem_c, _, kept_c, supp_c = gate_class7_hallucinations(
        base_prob, empty_f, deep_c, sloped_b, n_levels=1
    )
    assert int((sem_c == 7).sum()) == 1600 and kept_c == 1 and supp_c == 0
    assert float(np.max(np.abs(p_c.sum(axis=0) - 1.0))) < 1e-6

    # (D) Single-story -25 cm step (below_floor active, deep_below/sloped False) -> suppressed.
    below_d = np.zeros((h, w), dtype=np.float32)
    below_d[44:84, 44:84] = 1.0
    p_d, sem_d, _, kept_d, supp_d = gate_class7_hallucinations(
        base_prob, below_d, empty_b, empty_b, n_levels=1
    )
    assert int((sem_d == 7).sum()) == 0 and supp_d == 1 and kept_d == 0
    assert float(np.max(np.abs(p_d.sum(axis=0) - 1.0))) < 1e-6


@pytest.mark.slow
def test_t3_s1_tiled_d4_inference_end_to_end() -> None:
    import torch

    torch.manual_seed(0)
    # Compact width=16 PlanNet exercising full tiled Hann COLA + D4 TTA end-to-end on CPU.
    model = build_plannet_resnet34(in_channels=8, n_classes=8, width=16)
    model.eval()
    meta = ModelMetadata(
        schema_version="1.0",
        checkpoint_path="<synthetic>",
        sha256="0" * 64,
        model_role="bev_seg",
        arch="plannet_resnet34",
        in_channels=8,
        channel_names=BEV_CHANNELS_8,
        class_names=SEM_CLASSES_8,
        aux_heads=("dist", "orient", "heights"),
        param_count=sum(int(p.numel()) for p in model.parameters()),
        pixel_m=0.02,
        temperature=1.0,
        license_id="proprietary-clean",
    )
    h, w = 160, 192
    tensor = np.zeros((8, h, w), dtype=np.float32)
    tensor[3] = 1.0
    raster = BEVRasterBundle(
        schema_version="1.0",
        level_id=0,
        label="L1",
        origin_xy=(0.0, 0.0),
        local_origin_shift=(0.0, 0.0, 0.0),
        pixel_m=0.02,
        shape_hw=(h, w),
        channel_names=BEV_CHANNELS_8,
        tensor=tensor,
        seen_mask=np.ones((h, w), dtype=bool),
        bev_context_mask=np.ones((h, w), dtype=bool),
        interior_hull_mask=np.ones((h, w), dtype=bool),
        deep_below_mask=np.zeros((h, w), dtype=bool),
        sloped_stair_mask=np.zeros((h, w), dtype=bool),
        z_floor_med_m=0.0,
        z_ceil_med_m=2.7,
        n_points_rasterized=10_000,
    )
    out = infer_bev(
        raster,
        model,
        meta,
        n_levels=1,
        tile_px=128,
        overlap_px=64,
        batch_size=2,
        tta_d4=True,
        device="cpu",
        amp_mode="fp32",
    )
    assert out.sem.shape == (h, w)
    assert out.prob.shape == (8, h, w)
    assert float(np.max(np.abs(out.prob.sum(axis=0) - 1.0))) < 1e-5
    assert out.dist_m is not None and out.dist_m.shape == (h, w)
    assert out.orient_cos2_sin2 is not None and out.orient_cos2_sin2.shape == (2, h, w)
    assert out.heights_m is not None and out.heights_m.shape == (2, h, w)
    assert int((out.sem == 7).sum()) == 0


def test_t3_r1_real_scan_4012_best_wall() -> None:
    scan_path, ckpt_path = _require_real_perception_paths("4012_Mikluhi-Maklaya-3-793.e57")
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
    out = infer_bev(bev, model, meta, n_levels=len(levels), tta_d4=False)
    assert out.class7_blobs_kept == 0
    assert int((out.sem == 7).sum()) == 0
    assert int((out.sem == 2).sum()) > 1_000


def test_t3_r2_real_scan_barklaya_best_wall() -> None:
    scan_path, ckpt_path = _require_real_perception_paths("Barklaya_14_42.e57")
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
        assert len(levels) == 2
        bevs = [
            rasterize_level_bev(stream, lvl, voxel_field=vf, reflection_filters=rfilters)
            for lvl in levels
        ]
    outs = [infer_bev(b, model, meta, n_levels=len(levels), tta_d4=False) for b in bevs]
    assert len(outs) == 2
    assert all(int((o.sem == 2).sum()) > 1_000 for o in outs)


def test_t3_r3_real_scan_kzn_eclair_best_wall() -> None:
    scan_path, ckpt_path = _require_real_perception_paths("kzn_eclair_200826_0_3mm.e57")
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
    out = infer_bev(bev, model, meta, n_levels=len(levels), tta_d4=False)
    assert int((out.sem == 2).sum()) > 1_000
