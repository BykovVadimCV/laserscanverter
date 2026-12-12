from __future__ import annotations

import json
import math
import struct
import sys
import time
import tracemalloc
from pathlib import Path

import numpy as np
import pytest
from conftest import SyntheticField, SyntheticImage, SyntheticScan, write_synthetic_e57

from laserscanverter.contracts import BEV_CHANNELS_8, ScanTopology
from laserscanverter.ingest import E57Stream, inspect_e57
from laserscanverter.ingest.e57_binary import crc32c, crc32c_python

DRIVE_CACHE_DIR = Path("/tmp/drive_inspect")
LEGACY_REPO_DIR = Path("/home/antigravity/BykovVadimCV/E57toARCHICAD")


def _base_cartesian_fields(
    xyz: np.ndarray,
    *,
    kind: str = "Float",
    double: bool = False,
    bits: int = 24,
    scale: float = 1e-4,
    offset: float = 0.0,
) -> list[SyntheticField]:
    if kind == "Float":
        return [
            SyntheticField("cartesianX", "Float", xyz[:, 0], double=double),
            SyntheticField("cartesianY", "Float", xyz[:, 1], double=double),
            SyntheticField("cartesianZ", "Float", xyz[:, 2], double=double),
        ]
    half_span = (1 << (bits - 1)) - 1
    return [
        SyntheticField(
            name,
            "ScaledInteger",
            xyz[:, idx],
            minimum=-half_span,
            maximum=half_span,
            scale=scale,
            offset=offset,
        )
        for idx, name in enumerate(("cartesianX", "cartesianY", "cartesianZ"))
    ]


def test_crc32c_rfc3720_and_contracts_invariants(tmp_path: Path) -> None:
    assert crc32c_python(b"123456789") == 0xE3069283
    assert crc32c(b"123456789") == 0xE3069283
    assert BEV_CHANNELS_8 == (
        "occ_low",
        "occ_mid",
        "occ_high",
        "floor_vis",
        "ceil_vis",
        "density",
        "vert_frac",
        "below_floor",
    )
    assert ScanTopology("unified_with_image_poses") is ScanTopology.HYBRID_PANORAMAS
    assert ScanTopology.UNIFIED_WITH_IMAGE_POSES is ScanTopology.HYBRID_PANORAMAS

    pts = np.linspace(0.5, 5.0, 900, dtype=np.float64).reshape(300, 3)
    path = write_synthetic_e57(
        tmp_path / "crc.e57",
        [SyntheticScan(fields=tuple(_base_cartesian_fields(pts)))],
    )
    manifest = inspect_e57(path)
    assert manifest.camera_origins.shape == (0, 3)
    assert manifest.camera_origins.dtype == np.float64
    serialized = json.dumps(manifest.to_dict())
    assert '"schema_version": "1.0"' in serialized

    corrupt_pts = bytearray(path.read_bytes())
    corrupt_pts[1200] ^= 0xFF
    corrupt_pts_path = tmp_path / "corrupt_pts.e57"
    corrupt_pts_path.write_bytes(corrupt_pts)
    assert inspect_e57(corrupt_pts_path, verify_crc="header_xml").total_points == 300
    with pytest.raises(ValueError, match="CRC32C mismatch"):
        with E57Stream(corrupt_pts_path, verify_crc="full") as stream:
            list(stream.iter_all_chunks())

    corrupt_xml = bytearray(path.read_bytes())
    corrupt_xml[-1] ^= 0x01
    corrupt_xml_path = tmp_path / "corrupt_xml.e57"
    corrupt_xml_path.write_bytes(corrupt_xml)
    with pytest.raises(ValueError, match="CRC32C mismatch"):
        inspect_e57(corrupt_xml_path, verify_crc="header_xml")
    assert inspect_e57(corrupt_xml_path, verify_crc="none").total_points == 300


@pytest.mark.parametrize("bit_width", [10, 19, 21, 24, 32, 60, 63])
def test_bitpack_widths_cross_packet_and_aux_packets(tmp_path: Path, bit_width: int) -> None:
    rng = np.random.default_rng(bit_width)
    n_pts = 417
    if bit_width == 10:
        scale = 0.05
        coords = np.round(rng.uniform(-20.0, 20.0, (n_pts, 3)) / scale) * scale
    elif bit_width >= 60:
        scale = 1e-9
        coords = np.round(rng.uniform(-50.0, 50.0, (n_pts, 3)) / scale) * scale
    else:
        scale = 1e-4
        coords = np.round(rng.uniform(-15.0, 15.0, (n_pts, 3)) / scale) * scale
    coords[coords[:, 0] == 0.0, 0] = scale

    half_span = (1 << (bit_width - 1)) - 1
    const_return = np.zeros(n_pts, dtype=np.int64)
    fields = [
        SyntheticField(
            axis,
            "ScaledInteger",
            coords[:, idx],
            minimum=-half_span,
            maximum=half_span,
            scale=scale,
        )
        for idx, axis in enumerate(("cartesianX", "cartesianY", "cartesianZ"))
    ]
    fields.append(SyntheticField("returnIndex", "Integer", const_return, minimum=0, maximum=0))
    fields.append(
        SyntheticField(
            "intensity",
            "Integer",
            rng.integers(0, 1024, n_pts, dtype=np.int64),
            minimum=0,
            maximum=1023,
        )
    )

    path = write_synthetic_e57(
        tmp_path / f"bits_{bit_width}.e57",
        [
            SyntheticScan(
                fields=tuple(fields),
                max_records_per_packet=37,
                include_closing_packet=True,
                include_aux_packets=True,
            )
        ],
    )
    with E57Stream(path, chunk_size=113) as stream:
        chunks = list(stream.iter_station_chunks(0, need_intensity=False))
    assert len(chunks) == 4
    reconstructed = np.vstack([chunk.xyz for chunk in chunks])
    assert reconstructed.shape == (n_pts, 3)
    assert np.allclose(reconstructed, coords, atol=max(scale, 1e-9))


def test_dtd_rejection_and_truncated_stream_recovery(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    pts = rng.uniform(1.0, 5.0, (600, 3))
    dtd_xml = b'<?xml version="1.0"?><!DOCTYPE e57Root><e57Root/>'
    dtd_path = write_synthetic_e57(
        tmp_path / "dtd.e57",
        [SyntheticScan(fields=tuple(_base_cartesian_fields(pts)))],
        raw_xml_override=dtd_xml,
    )
    with pytest.raises(ValueError, match="DTD"):
        inspect_e57(dtd_path)

    full_path = write_synthetic_e57(
        tmp_path / "trunc.e57",
        [SyntheticScan(fields=tuple(_base_cartesian_fields(pts)), max_records_per_packet=100)],
    )
    raw = bytearray(full_path.read_bytes())
    raw_bad_xml = raw[:-500]
    bad_xml_path = tmp_path / "trunc_xml.e57"
    bad_xml_path.write_bytes(raw_bad_xml)
    with pytest.raises(ValueError, match="EOF"):
        inspect_e57(bad_xml_path)

    raw_trunc_pts = bytearray(full_path.read_bytes())
    # Drop one mid-stream physical page while keeping the XML header offset fixed at EOF?
    # Simulate truncation by shortening filePhysicalLength mismatch (append/truncate scenario).
    header_fields = list(struct.unpack("<8sIIQQQQ", raw_trunc_pts[:48]))
    header_fields[3] += 4096
    struct.pack_into("<8sIIQQQQ", raw_trunc_pts, 0, *header_fields)
    struct.pack_into(">I", raw_trunc_pts, 1020, crc32c(memoryview(raw_trunc_pts)[:1020]))
    trunc_path = tmp_path / "trunc_stream.e57"
    trunc_path.write_bytes(raw_trunc_pts)
    with E57Stream(trunc_path) as stream:
        assert any(w.code == "TRUNCATED_SCAN_STREAM" for w in stream.manifest.warnings)
        streamed = np.vstack([chunk.xyz for chunk in stream.iter_all_chunks()])
    assert np.allclose(streamed, pts, atol=1e-6)


def test_spherical_poses_scrubbing_returns_and_utm_shift(tmp_path: Path) -> None:
    ranges = np.array([0.0, 2.5, 4.0, 3.0, 5.0, float("nan")], dtype=np.float64)
    azimuths = np.array([0.0, 0.2, 1.1, 0.5, -0.7, 0.0], dtype=np.float64)
    elevations = np.array([0.0, 0.1, -0.2, 0.0, 0.3, 0.0], dtype=np.float64)
    inv_state = np.array([0, 0, 1, 0, 0, 0], dtype=np.int64)
    ret_idx = np.array([0, 0, 0, 1, 0, 0], dtype=np.int64)
    ret_cnt = np.array([1, 2, 1, 2, 0, 1], dtype=np.int64)

    yaw = math.radians(35.0)
    tilt = math.radians(15.0)
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    ct, st_ = math.cos(tilt * 0.5), math.sin(tilt * 0.5)
    # Compose non-unit quaternion (scaled by 2.0) to trigger QUATERNION_RENORMALIZED.
    q_non_unit = (2.0 * cy * ct, 2.0 * cy * st_, 2.0 * sy * st_, 2.0 * sy * ct)
    utm_tr = (543210.12, 4632190.65, 182.46)

    fields = (
        SyntheticField("sphericalRange", "Float", ranges, double=True),
        SyntheticField("sphericalAzimuth", "Float", azimuths, double=True),
        SyntheticField("sphericalElevation", "Float", elevations, double=True),
        SyntheticField("sphericalInvalidState", "Integer", inv_state, minimum=0, maximum=2),
        SyntheticField("returnIndex", "Integer", ret_idx, minimum=0, maximum=3),
        SyntheticField("returnCount", "Integer", ret_cnt, minimum=0, maximum=3),
    )
    path = write_synthetic_e57(
        tmp_path / "sph_utm.e57",
        [
            SyntheticScan(
                fields=fields,
                rotation=q_non_unit,
                translation=utm_tr,
                index_bounds={
                    "rowMinimum": 0,
                    "rowMaximum": 99,
                    "columnMinimum": 0,
                    "columnMaximum": 199,
                },
                spherical_bounds={
                    "azimuthStart": 0.0,
                    "azimuthEnd": 2.0 * math.pi,
                    "elevationMinimum": -0.5,
                    "elevationMaximum": 1.0,
                },
            )
        ],
    )

    with E57Stream(path, return_filter="last") as stream:
        manifest = stream.manifest
        warn_codes = {w.code for w in manifest.warnings}
        assert {"QUATERNION_RENORMALIZED", "UTM_SHIFT_APPLIED"} <= warn_codes
        assert manifest.scan_topology is ScanTopology.SINGLE_STRUCTURED_STATION
        assert manifest.coord_frame.local_origin_shift == (543210.0, 4632190.0, 182.0)
        station = manifest.stations[0]
        assert station.optical_origin is not None
        assert np.isclose(station.tilt_deg, 15.0, atol=1e-6)
        assert station.angular_step_source == "header_bounds"

        chunks = list(stream.iter_station_chunks(0))
        assert len(chunks) == 1
        chunk = chunks[0]
        # Only index 3 survives: 0 zero-range, 1 non-last, 2 invalid, 4 cnt 0, 5 nan.
        assert chunk.xyz.shape == (1, 3)
        assert chunk.dropped_invalid == 5
        r, az, el = ranges[3], azimuths[3], elevations[3]
        expected_local = np.array(
            [r * math.cos(el) * math.cos(az), r * math.cos(el) * math.sin(az), r * math.sin(el)]
        )
        expected_shifted = expected_local @ station.R_world.T + station.t_world
        assert np.allclose(chunk.xyz[0], expected_shifted, atol=1e-12)
        f32_err_m = np.max(
            np.abs(chunk.xyz[0].astype(np.float32).astype(np.float64) - chunk.xyz[0])
        )
        assert f32_err_m < 1e-6

    with E57Stream(path, auto_shift=False, return_filter="first") as unshifted_stream:
        assert unshifted_stream.manifest.coord_frame.local_origin_shift == (0.0, 0.0, 0.0)
        first_chunk = next(unshifted_stream.iter_station_chunks(0))
        assert first_chunk.xyz.shape == (1, 3)

    # All-invalid chunk returns empty (0, 3) array without failing.
    bad_only = write_synthetic_e57(
        tmp_path / "all_bad.e57",
        [
            SyntheticScan(
                fields=tuple(_base_cartesian_fields(np.zeros((5, 3), dtype=np.float64))),
                translation=(10.0, 20.0, 1.5),
            )
        ],
    )
    with E57Stream(bad_only) as bad_stream:
        empty_chunk = next(bad_stream.iter_all_chunks())
        assert empty_chunk.xyz.shape == (0, 3)
        assert empty_chunk.dropped_invalid == 5


def test_attributes_normals_topologies_cubemaps_and_rays(tmp_path: Path) -> None:
    pts = np.array([[1.0, 0.0, 1.0], [2.0, 1.0, 1.5], [3.0, -1.0, 2.0]], dtype=np.float64)
    normals = np.array([[0.0, 0.0, 2.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float32)
    intensity_u16 = np.array([0, 32768, 65535], dtype=np.int64)
    rgb_u16 = np.array([[0, 65535, 32768], [65535, 0, 0], [1000, 2000, 3000]], dtype=np.int64)
    col_invalid = np.array([0, 1, 0], dtype=np.int64)
    int_invalid = np.array([1, 0, 0], dtype=np.int64)

    fields = tuple(_base_cartesian_fields(pts)) + (
        SyntheticField(
            "normalX",
            "Float",
            normals[:, 0],
            xml_tag="nor:normalX",
        ),
        SyntheticField("normalY", "Float", normals[:, 1], xml_tag="nor:normalY"),
        SyntheticField("normalZ", "Float", normals[:, 2], xml_tag="nor:normalZ"),
        SyntheticField("intensity", "Integer", intensity_u16, minimum=0, maximum=65535),
        SyntheticField("isIntensityInvalid", "Integer", int_invalid, minimum=0, maximum=1),
        SyntheticField("colorRed", "Integer", rgb_u16[:, 0], minimum=0, maximum=65535),
        SyntheticField("colorGreen", "Integer", rgb_u16[:, 1], minimum=0, maximum=65535),
        SyntheticField("colorBlue", "Integer", rgb_u16[:, 2], minimum=0, maximum=65535),
        SyntheticField("isColorInvalid", "Integer", col_invalid, minimum=0, maximum=1),
    )

    # 12 pinhole faces at two distinct centers + 1 spherical + 1 cylindrical + 1 visual reference.
    cam_images: list[SyntheticImage] = []
    for group_idx, center in enumerate(((0.0, 0.0, 1.2), (4.0, 0.5, 1.2))):
        for face in range(6):
            cam_images.append(
                SyntheticImage(
                    representation="pinhole",
                    image_format="jpeg",
                    payload=f"jpg-{group_idx}-{face}".encode(),
                    width=512,
                    height=512,
                    guid=f"{{img-{group_idx}-{face}}}",
                    name=f"setup-{group_idx}",
                    associated_data3d_guid="scan_0",
                    translation=center,
                    intrinsics={
                        "focal_length_m": 0.01,
                        "pixel_width": 0.01 / 256.0,
                        "pixel_height": 0.01 / 256.0,
                        "cx": 256.0,
                        "cy": 256.0,
                    },
                    mask_payload=b"\x89PNGmask" if face == 0 and group_idx == 0 else None,
                )
            )
    yaw_rot = (math.cos(math.pi / 4.0), 0.0, 0.0, math.sin(math.pi / 4.0))
    cam_images.append(
        SyntheticImage(
            representation="spherical",
            image_format="png",
            payload=b"sph-png",
            width=1024,
            height=512,
            guid="{sph-0}",
            associated_data3d_guid="scan_0",
            rotation=yaw_rot,
            translation=(2.0, 1.0, 1.3),
            intrinsics={"pixel_width": 2.0 * math.pi / 1024.0, "pixel_height": math.pi / 512.0},
        )
    )
    cam_images.append(
        SyntheticImage(
            representation="cylindrical",
            image_format="jpeg",
            payload=b"cyl-jpg",
            width=1024,
            height=256,
            guid="{cyl-0}",
            associated_data3d_guid="scan_0",
            translation=(6.0, 2.0, 1.3),
            intrinsics={
                "pixel_width": 2.0 * math.pi / 1024.0,
                "pixel_height": 0.005,
                "radius_m": 1.0,
                "cy": 128.0,
            },
        )
    )
    cam_images.append(
        SyntheticImage(
            representation="visual_reference",
            image_format="jpeg",
            payload=b"thumb",
            width=128,
            height=128,
            guid="{thumb}",
            associated_data3d_guid="scan_0",
            omit_pose=True,
        )
    )

    hybrid_path = write_synthetic_e57(
        tmp_path / "hybrid.e57",
        [
            SyntheticScan(
                fields=fields,
                guid="scan_0",
                sensor_software="Cyclone 3DR 2026",
                rotation=None,
                translation=(0.5, 0.0, 0.0),
                cartesian_bounds={
                    "xMinimum": 5.0,
                    "xMaximum": 1.0,
                    "yMinimum": 0.0,
                    "yMaximum": 1.0,
                    "zMinimum": 0.0,
                    "zMaximum": 2.0,
                },
            )
        ],
        cam_images,
        extensions={"nor": "http://www.libe57.org/E57_NOR_surface_normals.txt"},
    )

    with E57Stream(hybrid_path) as stream:
        manifest = stream.manifest
        assert manifest.scan_topology is ScanTopology.HYBRID_PANORAMAS
        assert manifest.provenance.vendor == "leica"
        assert manifest.stations[0].optical_origin is None
        assert manifest.stations[0].normals_semantic == "scan_direction_suspect"
        warn_codes = {w.code for w in manifest.warnings}
        assert {
            "PARTIAL_POSE_DEFAULTED",
            "CYCLONE3DR_SCAN_DIR_NORMALS",
            "LIMITS_FALLBACK_APPLIED",
            "SUSPECT_HEADER_BOUNDS",
        } <= warn_codes
        assert manifest.camera_origins.shape == (4, 3)

        chunk = next(stream.iter_all_chunks(need_normals=True, need_intensity=True, need_rgb=True))
        assert chunk.normals is not None and chunk.normals.dtype == np.float32
        assert np.allclose(chunk.normals[0], [0.0, 0.0, 1.0], atol=1e-6)
        assert np.allclose(chunk.normals[2], [0.0, 0.0, 0.0], atol=1e-6)
        assert chunk.intensity is not None and chunk.intensity.dtype == np.float32
        assert chunk.intensity[0] == 0.0
        assert np.isclose(chunk.intensity[2], 1.0, atol=1e-5)
        assert chunk.rgb is not None and chunk.rgb.dtype == np.uint8
        assert tuple(chunk.rgb[0]) == (0, 255, 128)
        assert tuple(chunk.rgb[1]) == (0, 0, 0)

        assert stream.read_image_bytes(0) == b"jpg-0-0"
        assert stream.read_image_mask_bytes(0) == b"\x89PNGmask"
        assert stream.read_image_mask_bytes(1) is None

        # Check calibrated rays across pinhole, spherical (+90 deg yaw), and cylindrical.
        _, d_pin = stream.project_panorama_rays(0, np.array([[255.5, 255.5]]))
        assert np.allclose(d_pin[0], [0.0, 0.0, -1.0], atol=1e-6)
        orig_sph, d_sph = stream.project_panorama_rays(12, np.array([[511.5, 255.5]]))
        assert np.allclose(orig_sph[0], [2.0, 1.0, 1.3], atol=1e-9)
        assert np.allclose(d_sph[0], [0.0, 1.0, 0.0], atol=1e-3)
        _, d_cyl = stream.project_panorama_rays(13, np.array([[511.5, 127.5]]))
        assert np.allclose(np.linalg.norm(d_cyl, axis=1), 1.0, atol=1e-9)
        with pytest.raises(ValueError, match="visual_reference"):
            stream.project_panorama_rays(14, np.array([[10.0, 10.0]]))

    # Verify structured_multistation + suspect camera units + collapsed cubemap poses.
    collapsed_cams = [
        SyntheticImage(
            representation="pinhole",
            image_format="jpeg",
            payload=b"x",
            width=256,
            height=256,
            guid=f"{{c-{idx}}}",
            name=f"setup-{idx // 6}",
            translation=(1.0, 1.0, 1.0),
            intrinsics={"focal_length_m": 15.0, "pixel_width": 0.05, "pixel_height": 0.05},
        )
        for idx in range(12)
    ]
    multi_path = write_synthetic_e57(
        tmp_path / "multi.e57",
        [
            SyntheticScan(fields=tuple(_base_cartesian_fields(pts)), translation=(0.0, 0.0, 1.2)),
            SyntheticScan(fields=tuple(_base_cartesian_fields(pts)), translation=(3.0, 1.0, 1.2)),
        ],
        collapsed_cams,
    )
    multi_manifest = inspect_e57(multi_path)
    assert multi_manifest.scan_topology is ScanTopology.STRUCTURED_MULTISTATION
    assert multi_manifest.stations[0].optical_origin is not None
    assert multi_manifest.stations[1].optical_origin is not None
    assert multi_manifest.camera_origins.shape == (0, 3)
    assert {p.cubemap_group_id for p in multi_manifest.panoramas} == {0, 1}
    assert {"COLLAPSED_IMAGE_POSES", "SUSPECT_CAMERA_UNITS"} <= {
        w.code for w in multi_manifest.warnings
    }


def _require_drive_scan(filename: str) -> Path:
    path = DRIVE_CACHE_DIR / filename
    if not path.is_file():
        pytest.skip(f"customer scan not cached at {path}")
    return path


def test_real_scan_4012_hybrid_panoramas_and_parity() -> None:
    path = _require_drive_scan("4012_Mikluhi-Maklaya-3-793.e57")
    t0 = time.perf_counter()
    manifest = inspect_e57(path)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 50.0, f"inspect_e57 took {elapsed_ms:.1f} ms"
    assert manifest.scan_topology is ScanTopology.HYBRID_PANORAMAS
    assert manifest.provenance.vendor == "leica"
    assert manifest.total_points == 21_871_717
    assert manifest.stations[0].optical_origin is None
    assert len(manifest.panoramas) == 84
    assert {p.cubemap_group_id for p in manifest.panoramas} == set(range(14))
    assert manifest.camera_origins.shape == (14, 3)

    cameras_json = DRIVE_CACHE_DIR / "debug_4012" / "images" / "cameras.json"
    if cameras_json.is_file():
        ref_doc = json.loads(cameras_json.read_text(encoding="utf-8"))
        ref_centers = np.asarray(
            [entry["center"] for entry in ref_doc["stations"]],
            dtype=np.float64,
        )
        assert np.allclose(manifest.camera_origins, ref_centers, atol=1e-3)

    with E57Stream(path, chunk_size=300_000) as stream:
        jpg = stream.read_image_bytes(0)
        assert jpg[:2] == b"\xff\xd8"
        _, d_world = stream.project_panorama_rays(0, np.array([[2560.0, 2560.0]]))
        assert np.isclose(np.linalg.norm(d_world[0]), 1.0, atol=1e-9)

        station_chunks = stream.iter_station_chunks(0, need_intensity=True, need_rgb=True)
        chunk_zero = next(station_chunks)
        chunk_one = next(station_chunks)
        assert chunk_zero.xyz.dtype == np.float64
        assert chunk_zero.intensity is not None and chunk_zero.rgb is not None
        assert chunk_one.intensity is not None and chunk_one.rgb is not None

        if LEGACY_REPO_DIR.is_dir():
            sys.path.insert(0, str(LEGACY_REPO_DIR))
            try:
                from simscan.e57read import E57Reader  # type: ignore[import-not-found]
            finally:
                sys.path.pop(0)
            with E57Reader(path) as legacy_reader:
                legacy_iter = legacy_reader.iter_points(
                    0,
                    [
                        "cartesianX",
                        "cartesianY",
                        "cartesianZ",
                        "intensity",
                        "colorRed",
                        "colorGreen",
                        "colorBlue",
                    ],
                    chunk=300_000,
                )
                legacy_chunks = (next(legacy_iter), next(legacy_iter))
            st = manifest.stations[0]
            for stream_chunk, raw_legacy in zip(
                (chunk_zero, chunk_one), legacy_chunks, strict=True
            ):
                local_legacy = np.column_stack(
                    (raw_legacy["cartesianX"], raw_legacy["cartesianY"], raw_legacy["cartesianZ"])
                )
                valid_legacy = np.any(local_legacy != 0.0, axis=1) & np.all(
                    np.isfinite(local_legacy), axis=1
                )
                world_legacy = local_legacy[valid_legacy] @ st.R_world.T + st.t_world
                assert np.allclose(stream_chunk.xyz, world_legacy, atol=1e-7)
                assert np.allclose(
                    stream_chunk.intensity,
                    np.clip(raw_legacy["intensity"][valid_legacy], 0.0, 1.0),
                    atol=1e-6,
                )
                assert np.array_equal(
                    stream_chunk.rgb[:, 0],
                    raw_legacy["colorRed"][valid_legacy].astype(np.uint8),
                )


def test_real_scan_barklaya_collapsed_images_stays_unified() -> None:
    path = _require_drive_scan("Barklaya_14_42.e57")
    t0 = time.perf_counter()
    manifest = inspect_e57(path)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 50.0, f"inspect_e57 took {elapsed_ms:.1f} ms"
    assert manifest.scan_topology is ScanTopology.UNIFIED_MERGED
    assert manifest.provenance.vendor == "leica"
    assert manifest.total_points == 36_002_688
    assert manifest.stations[0].optical_origin is None
    assert len(manifest.panoramas) == 72
    assert {p.cubemap_group_id for p in manifest.panoramas} == set(range(12))
    assert manifest.camera_origins.shape == (0, 3)
    assert any(w.code == "COLLAPSED_IMAGE_POSES" for w in manifest.warnings)


def test_real_scan_kzn_eclair_streaming_and_memory() -> None:
    path = _require_drive_scan("kzn_eclair_200826_0_3mm.e57")
    t0 = time.perf_counter()
    manifest = inspect_e57(path)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 50.0, f"inspect_e57 took {elapsed_ms:.1f} ms"
    assert manifest.scan_topology is ScanTopology.UNIFIED_MERGED
    assert manifest.provenance.vendor == "autodesk_recap"
    assert manifest.total_points == 91_546_615
    station = manifest.stations[0]
    assert station.optical_origin is None
    assert station.has_normals and station.normals_semantic == "surface"
    assert any(w.code == "PARTIAL_POSE_DEFAULTED" for w in manifest.warnings)

    tracemalloc.start()
    stream_t0 = time.perf_counter()
    try:
        total_valid = 0
        total_dropped = 0
        with E57Stream(path, chunk_size=2_000_000) as stream:
            for chunk in stream.iter_all_chunks(
                need_normals=True,
                need_intensity=True,
                need_rgb=True,
                reuse_buffers=True,
            ):
                total_valid += len(chunk.xyz)
                total_dropped += chunk.dropped_invalid
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    stream_elapsed_s = time.perf_counter() - stream_t0

    assert stream_elapsed_s > 0.0
    assert total_valid == 91_546_615
    assert total_dropped == 0
    assert peak_bytes < 120_000_000, (
        f"tracemalloc peak {peak_bytes / 1e6:.1f} MB "
        f"({peak_bytes / (1024 * 1024):.1f} MiB) >= 120 MB"
    )


def test_reuse_buffers_parity_and_shared_backing(tmp_path: Path) -> None:
    pts = np.column_stack(
        (
            np.linspace(1.0, 10.0, 250, dtype=np.float64),
            np.linspace(-5.0, 5.0, 250, dtype=np.float64),
            np.linspace(0.5, 3.0, 250, dtype=np.float64),
        )
    )
    path = tmp_path / "reuse.e57"
    write_synthetic_e57(path, scans=[SyntheticScan(fields=_base_cartesian_fields(pts))])

    with E57Stream(path, chunk_size=100) as stream:
        fresh_chunks = [c.xyz.copy() for c in stream.iter_all_chunks(reuse_buffers=False)]
        reused_chunks: list[np.ndarray] = []
        backing_ptrs: set[int] = set()
        for chunk in stream.iter_all_chunks(reuse_buffers=True):
            reused_chunks.append(chunk.xyz.copy())
            backing_ptrs.add(int(chunk.xyz.ctypes.data))

    assert len(reused_chunks) == len(fresh_chunks) == 3
    assert len(backing_ptrs) == 1
    for fresh, reused in zip(fresh_chunks, reused_chunks, strict=True):
        assert np.array_equal(fresh, reused)
