from __future__ import annotations

import math
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from ..contracts import (
    CoordinateFrameSpec,
    FileProvenance,
    IngestManifest,
    IngestWarning,
    PanoramaRecord,
    PointChunk,
    ScanTopology,
    StationRecord,
)
from .e57_binary import (
    PagedLogicalStream,
    ParsedE57Xml,
    RawFieldSpec,
    RawImageHeader,
    RawScanHeader,
    iter_compressed_vector,
    parse_e57_xml,
    read_blob_bytes,
)

DEFAULT_CHUNK_POINTS = 2_000_000
DECODE_SUBCHUNK_POINTS = 250_000
DEFAULT_AUTO_SHIFT_THRESHOLD_M = 10_000.0
QUATERNION_ZERO_NORM_EPS = 1e-12
QUATERNION_UNIT_TOL = 1e-4
MIN_VALID_RANGE_M = 1e-6
CUBEMAP_POSE_TOL_M = 0.005
CAMERA_STATION_SPAN_MIN_M = 0.30
MULTISTATION_POSE_SPAN_MIN_M = 0.05
SUSPECT_FOCAL_LENGTH_M = 1.0
SUSPECT_PIXEL_WIDTH_M = 0.01
DEFAULT_VERTICAL_FOV_RAD = math.radians(135.0)
NORMALS_ZERO_EPS = 1e-6
RETURN_FILTER_MODES = ("all", "first", "last")
PINHOLE_RIGHT_HANDED_CONVS = ((1, -1, -1), (1, 1, 1), (-1, 1, -1), (-1, -1, 1))
_BOUNDS_KEYS = ("xMinimum", "xMaximum", "yMinimum", "yMaximum", "zMinimum", "zMaximum")


def _canonical_guid(raw: str | None) -> str | None:
    if raw is None:
        return None
    cleaned = raw.strip().strip("{}").replace("_", "-").lower()
    return cleaned or None


def _detect_provenance(parsed: ParsedE57Xml) -> FileProvenance:
    tokens: list[str] = []
    software_version: str | None = None
    sensor_model: str | None = None

    for scan in parsed.scans:
        for text in (
            scan.sensor_vendor,
            scan.sensor_model,
            scan.sensor_software_version,
            scan.description,
        ):
            if text:
                tokens.append(text.lower())
        if software_version is None and scan.sensor_software_version:
            software_version = scan.sensor_software_version
        if sensor_model is None and scan.sensor_model:
            sensor_model = scan.sensor_model

    for img in parsed.images:
        for text in (img.sensor_vendor, img.sensor_model):
            if text:
                tokens.append(text.lower())
        if sensor_model is None and img.sensor_model:
            sensor_model = img.sensor_model

    for prefix, uri in parsed.extensions.items():
        tokens.append(prefix.lower())
        tokens.append(uri.lower())
    if parsed.library_version:
        tokens.append(parsed.library_version.lower())

    joined = " ".join(tokens)
    vendor = "unknown"
    if "recap" in joined or "autodesk" in joined:
        vendor = "autodesk_recap"
    elif "navvis" in joined or "ivion" in joined or "vlx" in joined or "mlx" in joined:
        vendor = "navvis"
    elif "faro" in joined or "scene" in joined:
        vendor = "faro"
    elif "trimble" in joined or "realworks" in joined or "perspective" in joined:
        vendor = "trimble"
    elif "riegl" in joined or "rlms" in joined:
        vendor = "riegl"
    elif "cloudcompare" in joined:
        vendor = "cloudcompare"
    elif "leica" in joined or "cyclone" in joined or "register" in joined or "blk" in joined:
        vendor = "leica"

    return FileProvenance(
        vendor=vendor,
        software_version=software_version,
        sensor_model=sensor_model,
        e57_version=(parsed.version_major, parsed.version_minor),
        extensions=dict(parsed.extensions),
    )


def _quat_to_matrix(
    station_id: int | None,
    rotation: tuple[float, float, float, float] | None,
    warnings: list[IngestWarning],
) -> np.ndarray:
    if rotation is None:
        return np.eye(3, dtype=np.float64)
    quat = np.asarray(rotation, dtype=np.float64)
    norm = float(np.linalg.norm(quat))
    if not np.isfinite(norm) or norm < QUATERNION_ZERO_NORM_EPS:
        warnings.append(
            IngestWarning(
                code="DEGENERATE_QUATERNION",
                station_id=station_id,
                message=f"quaternion norm {norm} below threshold; using identity rotation",
            )
        )
        return np.eye(3, dtype=np.float64)
    if abs(norm - 1.0) > QUATERNION_UNIT_TOL:
        warnings.append(
            IngestWarning(
                code="QUATERNION_RENORMALIZED",
                station_id=station_id,
                message=f"renormalized non-unit quaternion (norm={norm:.6f})",
            )
        )
    w, x, y, z = (float(comp / norm) for comp in quat)
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _extract_raw_pose(
    entity_id: int | None,
    has_pose_node: bool,
    rotation: tuple[float, float, float, float] | None,
    translation: tuple[float, float, float] | None,
    warnings: list[IngestWarning],
) -> tuple[np.ndarray, np.ndarray]:
    if has_pose_node and (rotation is None) != (translation is None):
        missing = "rotation" if rotation is None else "translation"
        warnings.append(
            IngestWarning(
                code="PARTIAL_POSE_DEFAULTED",
                station_id=entity_id,
                message=f"pose node omitted {missing}; defaulted missing component",
            )
        )
    rot_mat = _quat_to_matrix(entity_id, rotation, warnings)
    tr_vec = (
        np.asarray(translation, dtype=np.float64)
        if translation is not None
        else np.zeros(3, dtype=np.float64)
    )
    return rot_mat, tr_vec


def _compute_local_origin_shift(
    parsed: ParsedE57Xml,
    raw_scan_poses: list[tuple[np.ndarray, np.ndarray]],
    auto_shift: bool,
    threshold_m: float,
    warnings: list[IngestWarning],
) -> tuple[float, float, float]:
    if not auto_shift:
        return (0.0, 0.0, 0.0)

    candidates: list[np.ndarray] = []
    for scan, (rot_mat, tr_vec) in zip(parsed.scans, raw_scan_poses, strict=True):
        if np.any(np.abs(tr_vec) >= threshold_m):
            candidates.append(tr_vec)
        cb = scan.cartesian_bounds
        if all(key in cb for key in _BOUNDS_KEYS):
            local_mid = np.array(
                [
                    0.5 * (cb["xMinimum"] + cb["xMaximum"]),
                    0.5 * (cb["yMinimum"] + cb["yMaximum"]),
                    0.5 * (cb["zMinimum"] + cb["zMaximum"]),
                ],
                dtype=np.float64,
            )
            world_mid = rot_mat @ local_mid + tr_vec
            if np.all(np.isfinite(world_mid)) and np.any(np.abs(world_mid) >= threshold_m):
                candidates.append(world_mid)

    for img in parsed.images:
        if img.translation is not None:
            img_tr = np.asarray(img.translation, dtype=np.float64)
            if np.any(np.abs(img_tr) >= threshold_m):
                candidates.append(img_tr)

    if not candidates:
        return (0.0, 0.0, 0.0)

    ref = candidates[0]
    shift = (float(math.floor(ref[0])), float(math.floor(ref[1])), float(math.floor(ref[2])))
    warnings.append(
        IngestWarning(
            code="UTM_SHIFT_APPLIED",
            station_id=None,
            message=f"subtracted integer-meter local_origin_shift {shift}",
        )
    )
    return shift


def _resolve_intensity_limits(
    scan: RawScanHeader,
    field_map: dict[str, RawFieldSpec],
    warnings: list[IngestWarning],
) -> tuple[float, float] | None:
    spec = field_map.get("intensity")
    if spec is None:
        return None
    if scan.intensity_limits is not None and scan.intensity_limits[1] > scan.intensity_limits[0]:
        return scan.intensity_limits

    fallback = (0.0, 1.0)
    if spec.kind in ("Integer", "ScaledInteger"):
        lo = spec.minimum * spec.scale + spec.offset
        hi = spec.maximum * spec.scale + spec.offset
        if hi > lo:
            fallback = (float(lo), float(hi))
    elif (
        spec.float_min is not None
        and spec.float_max is not None
        and spec.float_max > spec.float_min
    ):
        fallback = (float(spec.float_min), float(spec.float_max))
    warnings.append(
        IngestWarning(
            code="LIMITS_FALLBACK_APPLIED",
            station_id=scan.index,
            message=f"intensityLimits missing or degenerate; using prototype bounds {fallback}",
        )
    )
    return fallback


def _resolve_color_limits(
    scan: RawScanHeader,
    field_map: dict[str, RawFieldSpec],
    warnings: list[IngestWarning],
) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float]] | None:
    rgb_names = ("colorRed", "colorGreen", "colorBlue")
    if not all(name in field_map for name in rgb_names):
        return None
    if scan.color_limits is not None and all(hi > lo for lo, hi in scan.color_limits):
        return scan.color_limits

    bounds_list: list[tuple[float, float]] = []
    for name in rgb_names:
        spec = field_map[name]
        pair = (0.0, 255.0)
        if spec.kind in ("Integer", "ScaledInteger"):
            lo = spec.minimum * spec.scale + spec.offset
            hi = spec.maximum * spec.scale + spec.offset
            if hi > lo:
                pair = (float(lo), float(hi))
        elif (
            spec.float_min is not None
            and spec.float_max is not None
            and spec.float_max > spec.float_min
        ):
            pair = (float(spec.float_min), float(spec.float_max))
        else:
            pair = (0.0, 1.0)
        bounds_list.append(pair)
    fallback = (bounds_list[0], bounds_list[1], bounds_list[2])
    warnings.append(
        IngestWarning(
            code="LIMITS_FALLBACK_APPLIED",
            station_id=scan.index,
            message=f"colorLimits missing or degenerate; using prototype bounds {fallback}",
        )
    )
    return fallback


def _extract_advisory_bounds(
    scan: RawScanHeader,
    field_map: dict[str, RawFieldSpec],
    warnings: list[IngestWarning],
) -> tuple[float, float, float, float, float, float] | None:
    cb = scan.cartesian_bounds
    if not all(key in cb for key in _BOUNDS_KEYS):
        return None
    bounds = (
        cb["xMinimum"],
        cb["xMaximum"],
        cb["yMinimum"],
        cb["yMaximum"],
        cb["zMinimum"],
        cb["zMaximum"],
    )
    swapped = bounds[0] > bounds[1] or bounds[2] > bounds[3] or bounds[4] > bounds[5]
    out_of_proto = False
    for axis_idx, fname in enumerate(("cartesianX", "cartesianY", "cartesianZ")):
        spec = field_map.get(fname)
        if spec is None or spec.kind != "ScaledInteger":
            continue
        proto_lo = spec.minimum * spec.scale + spec.offset
        proto_hi = spec.maximum * spec.scale + spec.offset
        if bounds[2 * axis_idx] < proto_lo - 1.0 or bounds[2 * axis_idx + 1] > proto_hi + 1.0:
            out_of_proto = True
            break
    if swapped or out_of_proto:
        warnings.append(
            IngestWarning(
                code="SUSPECT_HEADER_BOUNDS",
                station_id=scan.index,
                message=(
                    "cartesianBounds are swapped or exceed prototype range; stored advisory only"
                ),
            )
        )
    return bounds


def _infer_grid_and_step(
    scan: RawScanHeader,
    field_map: dict[str, RawFieldSpec],
) -> tuple[bool, tuple[int, int] | None, tuple[float, float] | None, str | None]:
    has_row_col = "rowIndex" in field_map and "columnIndex" in field_map
    ib = scan.index_bounds
    grid_shape: tuple[int, int] | None = None
    if "rowMaximum" in ib and "columnMaximum" in ib:
        n_rows = int(ib["rowMaximum"]) - int(ib.get("rowMinimum", 0)) + 1
        n_cols = int(ib["columnMaximum"]) - int(ib.get("columnMinimum", 0)) + 1
        if n_rows > 0 and n_cols > 0:
            grid_shape = (n_rows, n_cols)
    elif has_row_col:
        r_spec = field_map["rowIndex"]
        c_spec = field_map["columnIndex"]
        n_rows = r_spec.maximum - r_spec.minimum + 1
        n_cols = c_spec.maximum - c_spec.minimum + 1
        if n_rows > 0 and n_cols > 0:
            grid_shape = (n_rows, n_cols)

    if grid_shape is None or grid_shape[0] <= 1 or grid_shape[1] <= 1:
        return has_row_col, grid_shape, None, None

    n_rows, n_cols = grid_shape
    sb = scan.spherical_bounds
    if all(
        key in sb for key in ("azimuthStart", "azimuthEnd", "elevationMinimum", "elevationMaximum")
    ):
        az_span = abs(sb["azimuthEnd"] - sb["azimuthStart"])
        el_span = abs(sb["elevationMaximum"] - sb["elevationMinimum"])
        if az_span > 0.0 and el_span > 0.0:
            d_az = (
                2.0 * math.pi / n_cols
                if abs(az_span - 2.0 * math.pi) < 0.05
                else az_span / (n_cols - 1)
            )
            d_el = el_span / (n_rows - 1)
            return has_row_col, grid_shape, (d_az, d_el), "header_bounds"

    return (
        has_row_col,
        grid_shape,
        (2.0 * math.pi / n_cols, DEFAULT_VERTICAL_FOV_RAD / n_rows),
        "estimated_grid",
    )


def _is_cyclone_3dr(scan: RawScanHeader, provenance: FileProvenance) -> bool:
    parts = [
        scan.sensor_software_version or "",
        scan.sensor_model or "",
        scan.description or "",
        provenance.software_version or "",
        provenance.sensor_model or "",
    ]
    combined = " ".join(parts).lower()
    return "3dr" in combined


def _build_station_drafts(
    parsed: ParsedE57Xml,
    provenance: FileProvenance,
    raw_poses: list[tuple[np.ndarray, np.ndarray]],
    shift: tuple[float, float, float],
    warnings: list[IngestWarning],
) -> list[StationRecord]:
    shift_vec = np.asarray(shift, dtype=np.float64)
    stations: list[StationRecord] = []

    for scan, (rot_mat, tr_raw) in zip(parsed.scans, raw_poses, strict=True):
        field_map = {spec.name: spec for spec in scan.fields}
        has_cart = all(axis in field_map for axis in ("cartesianX", "cartesianY", "cartesianZ"))
        has_sph = all(
            axis in field_map
            for axis in ("sphericalRange", "sphericalAzimuth", "sphericalElevation")
        )
        if not has_cart and not has_sph:
            raise ValueError(
                f"scan {scan.index}: neither Cartesian nor Spherical coordinates found"
            )
        coord_encoding = "cartesian" if has_cart else "spherical"

        has_normals = all(axis in field_map for axis in ("normalX", "normalY", "normalZ"))
        if not has_normals:
            normals_semantic = "none"
        elif _is_cyclone_3dr(scan, provenance):
            normals_semantic = "scan_direction_suspect"
            warnings.append(
                IngestWarning(
                    code="CYCLONE3DR_SCAN_DIR_NORMALS",
                    station_id=scan.index,
                    message=(
                        "Cyclone 3DR normalX/Y/Z may contain scan directions, not surface normals"
                    ),
                )
            )
        else:
            normals_semantic = "surface"

        intensity_limits = _resolve_intensity_limits(scan, field_map, warnings)
        color_limits = _resolve_color_limits(scan, field_map, warnings)
        header_bounds_local = _extract_advisory_bounds(scan, field_map, warnings)
        has_row_col, grid_shape, angular_step, angular_source = _infer_grid_and_step(
            scan,
            field_map,
        )
        tilt_deg = float(math.degrees(math.acos(np.clip(rot_mat[2, 2], -1.0, 1.0))))
        t_world = tr_raw - shift_vec

        stations.append(
            StationRecord(
                station_id=scan.index,
                guid=_canonical_guid(scan.guid),
                name=scan.name,
                point_count=scan.point_count,
                R_world=rot_mat,
                t_world=t_world,
                optical_origin=None,
                tilt_deg=tilt_deg,
                angular_step_rad=angular_step,
                angular_step_source=angular_source,
                coord_encoding=coord_encoding,
                has_normals=has_normals,
                normals_semantic=normals_semantic,
                has_intensity=intensity_limits is not None,
                intensity_limits=intensity_limits,
                has_rgb=color_limits is not None,
                color_limits=color_limits,
                has_row_col=has_row_col,
                grid_shape=grid_shape,
                header_bounds_local=header_bounds_local,
            )
        )
    return stations


def _build_panoramas(
    raw_images: tuple[RawImageHeader, ...],
    stations: list[StationRecord],
    shift: tuple[float, float, float],
    warnings: list[IngestWarning],
) -> tuple[tuple[PanoramaRecord, ...], tuple[tuple[float, float, float], ...]]:
    shift_vec = np.asarray(shift, dtype=np.float64)
    guid_matches: dict[str, list[int]] = {}
    for st in stations:
        if st.guid:
            guid_matches.setdefault(st.guid, []).append(st.station_id)
    unique_guid_station = {guid: ids[0] for guid, ids in guid_matches.items() if len(ids) == 1}

    valid_images: list[RawImageHeader] = []
    guids: list[str | None] = []
    linked_stations: list[int | None] = []
    assoc_guids: list[str | None] = []
    rot_mats: list[np.ndarray | None] = []
    t_worlds: list[np.ndarray | None] = []
    cubemap_group_ids: list[int | None] = []

    for raw_img in raw_images:
        if not raw_img.representation or raw_img.blob_physical_offset is None:
            continue
        assoc_guid = _canonical_guid(raw_img.associated_data3d_guid)
        linked_station = unique_guid_station.get(assoc_guid) if assoc_guid else None

        rot_mat: np.ndarray | None = None
        t_world: np.ndarray | None = None
        if raw_img.has_pose_node:
            rot_mat, tr_raw = _extract_raw_pose(
                linked_station,
                raw_img.has_pose_node,
                raw_img.rotation,
                raw_img.translation,
                warnings,
            )
            t_world = tr_raw - shift_vec

        if raw_img.representation == "pinhole":
            focal = raw_img.intrinsics.get("focal_length_m", 0.0)
            pw = raw_img.intrinsics.get("pixel_width", 0.0)
            if focal > SUSPECT_FOCAL_LENGTH_M or pw > SUSPECT_PIXEL_WIDTH_M:
                warnings.append(
                    IngestWarning(
                        code="SUSPECT_CAMERA_UNITS",
                        station_id=linked_station,
                        message=(
                            f"image {raw_img.index} pinhole intrinsics exceed SI limits "
                            f"(focalLength={focal}, pixelWidth={pw})"
                        ),
                    )
                )

        valid_images.append(raw_img)
        guids.append(_canonical_guid(raw_img.guid))
        linked_stations.append(linked_station)
        assoc_guids.append(assoc_guid)
        rot_mats.append(rot_mat)
        t_worlds.append(t_world)
        cubemap_group_ids.append(None)

    # Group 6-face pinhole cubemaps within 5 mm, sub-splitting collapsed poses by setup name.
    pinhole_clusters: list[tuple[str | None, np.ndarray, list[int]]] = []
    for draft_idx, raw_img in enumerate(valid_images):
        t_world = t_worlds[draft_idx]
        if raw_img.representation != "pinhole" or t_world is None:
            continue
        assoc_guid = assoc_guids[draft_idx]
        for cluster_guid, center, member_indices in pinhole_clusters:
            dist_m = float(np.linalg.norm(t_world - center))
            if cluster_guid == assoc_guid and dist_m <= CUBEMAP_POSE_TOL_M:
                member_indices.append(draft_idx)
                break
        else:
            pinhole_clusters.append((assoc_guid, t_world, [draft_idx]))

    next_group_id = 0
    poses_collapsed = False
    for _, _, member_indices in pinhole_clusters:
        if len(member_indices) == 6:
            for draft_idx in member_indices:
                cubemap_group_ids[draft_idx] = next_group_id
            next_group_id += 1
            continue
        if len(member_indices) > 6:
            poses_collapsed = True
            by_name: dict[str, list[int]] = {}
            for draft_idx in member_indices:
                img_name = valid_images[draft_idx].name
                if img_name:
                    by_name.setdefault(img_name, []).append(draft_idx)
            if len(by_name) >= 2 and all(len(sub) == 6 for sub in by_name.values()):
                for sub_indices in by_name.values():
                    for draft_idx in sub_indices:
                        cubemap_group_ids[draft_idx] = next_group_id
                    next_group_id += 1

    panoramas = tuple(
        PanoramaRecord(
            image_id=raw_img.index,
            guid=guids[idx],
            name=raw_img.name,
            station_id=linked_stations[idx],
            associated_data3d_guid=assoc_guids[idx],
            cubemap_group_id=cubemap_group_ids[idx],
            representation=raw_img.representation,
            image_format=raw_img.image_format,
            width=raw_img.width,
            height=raw_img.height,
            R_world=rot_mats[idx],
            t_world=t_worlds[idx],
            intrinsics=dict(raw_img.intrinsics),
            blob_physical_offset=raw_img.blob_physical_offset,
            blob_byte_length=raw_img.blob_byte_length,
            mask_physical_offset=raw_img.mask_physical_offset,
            mask_byte_length=raw_img.mask_byte_length,
        )
        for idx, raw_img in enumerate(valid_images)
        if raw_img.blob_physical_offset is not None
    )

    group_centers: dict[int, list[np.ndarray]] = {}
    standalone_centers: list[np.ndarray] = []
    for pano in panoramas:
        if pano.t_world is None or pano.representation == "visual_reference":
            continue
        if pano.cubemap_group_id is not None:
            group_centers.setdefault(pano.cubemap_group_id, []).append(pano.t_world)
            continue
        if not any(
            float(np.linalg.norm(pano.t_world - existing)) <= CUBEMAP_POSE_TOL_M
            for existing in standalone_centers
        ):
            standalone_centers.append(pano.t_world)

    candidate_centers: list[np.ndarray] = [
        np.mean(group_centers[gid], axis=0) for gid in sorted(group_centers)
    ]
    for center in standalone_centers:
        if not any(
            float(np.linalg.norm(center - existing)) <= CUBEMAP_POSE_TOL_M
            for existing in candidate_centers
        ):
            candidate_centers.append(center)

    if poses_collapsed or (
        len(candidate_centers) >= 2
        and float(np.ptp(np.asarray(candidate_centers)[:, :2], axis=0).max())
        < CAMERA_STATION_SPAN_MIN_M
    ):
        warnings.append(
            IngestWarning(
                code="COLLAPSED_IMAGE_POSES",
                station_id=None,
                message=(
                    "images2D translations collapse to a single location; "
                    "omitting camera_station_centers"
                ),
            )
        )
        return panoramas, ()

    centers_tuple = tuple(
        (float(center[0]), float(center[1]), float(center[2])) for center in candidate_centers
    )
    return panoramas, centers_tuple


def _classify_topology(
    stations: list[StationRecord],
    camera_centers: tuple[tuple[float, float, float], ...],
) -> ScanTopology:
    any_structured = any(
        st.coord_encoding == "spherical" or st.has_row_col or st.grid_shape is not None
        for st in stations
    )
    if len(stations) >= 2:
        tr_all = np.vstack([st.t_world for st in stations])
        distinct_poses = float(np.ptp(tr_all, axis=0).max()) >= MULTISTATION_POSE_SPAN_MIN_M
        if distinct_poses or any_structured:
            return ScanTopology.STRUCTURED_MULTISTATION
        return ScanTopology.UNIFIED_MERGED

    if any_structured:
        return ScanTopology.SINGLE_STRUCTURED_STATION
    if len(camera_centers) >= 2:
        return ScanTopology.HYBRID_PANORAMAS
    return ScanTopology.UNIFIED_MERGED


def _finalize_stations(
    stations: list[StationRecord],
    topology: ScanTopology,
) -> tuple[StationRecord, ...]:
    preserve_origin = topology in (
        ScanTopology.STRUCTURED_MULTISTATION,
        ScanTopology.SINGLE_STRUCTURED_STATION,
    )
    if not preserve_origin:
        return tuple(stations)
    return tuple(
        StationRecord(
            station_id=st.station_id,
            guid=st.guid,
            name=st.name,
            point_count=st.point_count,
            R_world=st.R_world,
            t_world=st.t_world,
            optical_origin=st.t_world.copy(),
            tilt_deg=st.tilt_deg,
            angular_step_rad=st.angular_step_rad,
            angular_step_source=st.angular_step_source,
            coord_encoding=st.coord_encoding,
            has_normals=st.has_normals,
            normals_semantic=st.normals_semantic,
            has_intensity=st.has_intensity,
            intensity_limits=st.intensity_limits,
            has_rgb=st.has_rgb,
            color_limits=st.color_limits,
            has_row_col=st.has_row_col,
            grid_shape=st.grid_shape,
            header_bounds_local=st.header_bounds_local,
        )
        for st in stations
    )


def _build_manifest_from_stream(
    paged: PagedLogicalStream,
    *,
    auto_shift: bool = True,
    auto_shift_threshold_m: float = DEFAULT_AUTO_SHIFT_THRESHOLD_M,
) -> tuple[ParsedE57Xml, IngestManifest]:
    parsed = parse_e57_xml(paged.xml_bytes)
    if not parsed.scans:
        raise ValueError(f"{paged.path.name}: E57 contains zero data3D scans")

    warnings: list[IngestWarning] = []
    if paged.header.is_truncated:
        warnings.append(
            IngestWarning(
                code="TRUNCATED_SCAN_STREAM",
                station_id=None,
                message=(
                    f"actual file size {paged.header.actual_file_size} < "
                    f"filePhysicalLength {paged.header.file_physical_length}"
                ),
            )
        )

    provenance = _detect_provenance(parsed)
    raw_poses = [
        _extract_raw_pose(scan.index, scan.has_pose_node, scan.rotation, scan.translation, warnings)
        for scan in parsed.scans
    ]
    shift = _compute_local_origin_shift(
        parsed,
        raw_poses,
        auto_shift,
        auto_shift_threshold_m,
        warnings,
    )
    station_drafts = _build_station_drafts(parsed, provenance, raw_poses, shift, warnings)
    panoramas, camera_centers = _build_panoramas(parsed.images, station_drafts, shift, warnings)
    topology = _classify_topology(station_drafts, camera_centers)
    stations = _finalize_stations(station_drafts, topology)
    total_points = sum(st.point_count for st in stations)

    manifest = IngestManifest(
        path=str(paged.path),
        file_size_bytes=paged.header.actual_file_size,
        scan_topology=topology,
        provenance=provenance,
        coord_frame=CoordinateFrameSpec(
            local_origin_shift=shift,
            crs_wkt=parsed.coordinate_metadata,
        ),
        total_points=total_points,
        stations=stations,
        panoramas=panoramas,
        warnings=tuple(warnings),
        camera_station_centers=camera_centers,
    )
    return parsed, manifest


def inspect_e57(
    path: str | Path,
    *,
    verify_crc: str = "header_xml",
    auto_shift: bool = True,
    auto_shift_threshold_m: float = DEFAULT_AUTO_SHIFT_THRESHOLD_M,
) -> IngestManifest:
    """Parse E57 XML metadata and provenance without reading point payload blocks."""
    with PagedLogicalStream(path, verify_crc=verify_crc) as paged:
        _, manifest = _build_manifest_from_stream(
            paged,
            auto_shift=auto_shift,
            auto_shift_threshold_m=auto_shift_threshold_m,
        )
    return manifest


class _ChunkArena:
    """Chunk-sized buffers recycled across yields; each new chunk overwrites the previous one."""

    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self._arrays: dict[str, np.ndarray] = {}

    def take(self, name: str, rows: int, width: int, dtype: type[np.generic]) -> np.ndarray:
        if rows > self.capacity:
            raise ValueError(f"chunk of {rows} rows exceeds arena capacity {self.capacity}")
        buf = self._arrays.get(name)
        if buf is None:
            shape = (self.capacity, width) if width else (self.capacity,)
            buf = np.empty(shape, dtype=dtype)
            self._arrays[name] = buf
        return buf[:rows]


def _chunk_buffer(
    arena: _ChunkArena | None, name: str, rows: int, width: int, dtype: type[np.generic]
) -> np.ndarray:
    if arena is not None:
        return arena.take(name, rows, width, dtype)
    return np.empty((rows, width) if width else (rows,), dtype=dtype)


def _read_station_chunk(
    station: StationRecord,
    station_id: int,
    chunk_idx: int,
    chunk_cap: int,
    raw_iter: Iterator[dict[str, np.ndarray]],
    carry_cols: dict[str, np.ndarray] | None,
    *,
    invalid_coord_field: str | None,
    return_filter: str,
    is_identity_r: bool,
    rot_t: np.ndarray,
    rot_t_f32: np.ndarray,
    emit_normals: bool,
    emit_intensity: bool,
    emit_rgb: bool,
    emit_row_col: bool,
    arena: _ChunkArena | None,
) -> tuple[PointChunk | None, int, dict[str, np.ndarray] | None]:
    first_cols = carry_cols if carry_cols is not None else next(raw_iter, None)
    if first_cols is None:
        return None, 0, None

    xyz_buf = _chunk_buffer(arena, "xyz", chunk_cap, 3, np.float64)
    normals_buf = (
        _chunk_buffer(arena, "normals", chunk_cap, 3, np.float32) if emit_normals else None
    )
    intensity_buf = (
        _chunk_buffer(arena, "intensity", chunk_cap, 0, np.float32) if emit_intensity else None
    )
    rgb_buf = _chunk_buffer(arena, "rgb", chunk_cap, 3, np.uint8) if emit_rgb else None
    row_col_buf = _chunk_buffer(arena, "row_col", chunk_cap, 2, np.int32) if emit_row_col else None

    raw_in_chunk = 0
    write_pos = 0
    dropped_total = 0
    next_carry: dict[str, np.ndarray] | None = None
    sub_cols: dict[str, np.ndarray] | None = first_cols
    del first_cols

    while sub_cols is not None and raw_in_chunk < chunk_cap:
        sub_len = len(next(iter(sub_cols.values())))
        remaining_cap = chunk_cap - raw_in_chunk
        if sub_len > remaining_cap:
            next_carry = {name: arr[remaining_cap:] for name, arr in sub_cols.items()}
            sub_cols = {name: arr[:remaining_cap] for name, arr in sub_cols.items()}
            sub_len = remaining_cap

        # Scrub invalid and local (0, 0, 0) dummy points before applying (R, t).
        if station.coord_encoding == "cartesian":
            cx = sub_cols.pop("cartesianX")
            n_raw_sub = len(cx)
            xyz_local = np.empty((n_raw_sub, 3), dtype=np.float64)
            xyz_local[:, 0] = cx
            del cx
            xyz_local[:, 1] = sub_cols.pop("cartesianY")
            xyz_local[:, 2] = sub_cols.pop("cartesianZ")
            valid = (xyz_local[:, 0] != 0.0) | (xyz_local[:, 1] != 0.0) | (xyz_local[:, 2] != 0.0)
        else:
            rr = sub_cols.pop("sphericalRange")
            az = sub_cols.pop("sphericalAzimuth")
            el = sub_cols.pop("sphericalElevation")
            n_raw_sub = len(rr)
            cos_el = np.cos(el)
            xyz_local = np.empty((n_raw_sub, 3), dtype=np.float64)
            xyz_local[:, 0] = rr * cos_el * np.cos(az)
            xyz_local[:, 1] = rr * cos_el * np.sin(az)
            xyz_local[:, 2] = rr * np.sin(el)
            valid = rr > MIN_VALID_RANGE_M
            del rr, az, el, cos_el

        valid &= (
            np.isfinite(xyz_local[:, 0])
            & np.isfinite(xyz_local[:, 1])
            & np.isfinite(xyz_local[:, 2])
        )
        if invalid_coord_field and invalid_coord_field in sub_cols:
            valid &= sub_cols.pop(invalid_coord_field) == 0

        ret_count = sub_cols.pop("returnCount", None)
        if ret_count is not None:
            valid &= ret_count != 0
        ret_idx = sub_cols.pop("returnIndex", None)
        if ret_idx is not None:
            if return_filter == "first":
                valid &= ret_idx == 0
            elif return_filter == "last" and ret_count is not None:
                valid &= ret_idx == ret_count - 1
        del ret_count, ret_idx

        n_valid = int(valid.sum())
        dropped_sub = n_raw_sub - n_valid
        raw_in_chunk += n_raw_sub
        dropped_total += dropped_sub

        if n_valid > 0:
            target_xyz = xyz_buf[write_pos : write_pos + n_valid]
            if dropped_sub > 0:
                xyz_sel = xyz_local[valid]
                del xyz_local
                if is_identity_r:
                    np.copyto(target_xyz, xyz_sel)
                else:
                    np.matmul(xyz_sel, rot_t, out=target_xyz)
                del xyz_sel
            else:
                if is_identity_r:
                    np.copyto(target_xyz, xyz_local)
                else:
                    np.matmul(xyz_local, rot_t, out=target_xyz)
                del xyz_local
            target_xyz += station.t_world

            if emit_normals and normals_buf is not None:
                target_n = normals_buf[write_pos : write_pos + n_valid]
                for axis_idx, axis_name in enumerate(("normalX", "normalY", "normalZ")):
                    raw_n = sub_cols.pop(axis_name)
                    target_n[:, axis_idx] = raw_n[valid] if dropped_sub else raw_n
                    del raw_n
                if not is_identity_r:
                    rotated_n = target_n @ rot_t_f32
                    np.copyto(target_n, rotated_n)
                    del rotated_n
                norms = np.einsum("ij,ij->i", target_n, target_n)
                np.sqrt(norms, out=norms)
                good_norm = np.isfinite(norms) & (norms > NORMALS_ZERO_EPS)
                target_n[good_norm] /= norms[good_norm, None]
                target_n[~good_norm] = 0.0
                del norms, good_norm

            if (
                emit_intensity
                and intensity_buf is not None
                and station.intensity_limits is not None
            ):
                i_lo, i_hi = station.intensity_limits
                raw_int = sub_cols.pop("intensity")
                if dropped_sub:
                    raw_int = raw_int[valid]
                scaled_int = raw_int.astype(np.float32, copy=True)
                del raw_int
                if i_lo != 0.0:
                    scaled_int -= np.float32(i_lo)
                span_int = i_hi - i_lo
                if span_int != 1.0:
                    scaled_int *= np.float32(1.0 / span_int)
                np.clip(scaled_int, np.float32(0.0), np.float32(1.0), out=scaled_int)
                inv_int = sub_cols.pop("isIntensityInvalid", None)
                if inv_int is not None:
                    scaled_int[(inv_int[valid] if dropped_sub else inv_int) != 0] = 0.0
                    del inv_int
                intensity_buf[write_pos : write_pos + n_valid] = scaled_int
                del scaled_int

            if emit_rgb and rgb_buf is not None and station.color_limits is not None:
                target_rgb = rgb_buf[write_pos : write_pos + n_valid]
                for ch_idx, ch_name in enumerate(("colorRed", "colorGreen", "colorBlue")):
                    c_lo, c_hi = station.color_limits[ch_idx]
                    raw_ch = sub_cols.pop(ch_name)
                    if dropped_sub:
                        raw_ch = raw_ch[valid]
                    if raw_ch.dtype == np.uint8 and c_lo == 0.0 and c_hi == 255.0:
                        target_rgb[:, ch_idx] = raw_ch
                    else:
                        scaled_ch = raw_ch.astype(np.float32, copy=True)
                        if c_lo != 0.0:
                            scaled_ch -= np.float32(c_lo)
                        scaled_ch *= np.float32(255.0 / (c_hi - c_lo))
                        np.rint(scaled_ch, out=scaled_ch)
                        np.clip(scaled_ch, 0.0, 255.0, out=scaled_ch)
                        target_rgb[:, ch_idx] = scaled_ch.astype(np.uint8)
                        del scaled_ch
                    del raw_ch
                inv_col = sub_cols.pop("isColorInvalid", None)
                if inv_col is not None:
                    target_rgb[(inv_col[valid] if dropped_sub else inv_col) != 0] = 0
                    del inv_col

            if emit_row_col and row_col_buf is not None:
                target_rc = row_col_buf[write_pos : write_pos + n_valid]
                rr_idx = sub_cols.pop("rowIndex")
                target_rc[:, 0] = rr_idx[valid] if dropped_sub else rr_idx
                del rr_idx
                cc_idx = sub_cols.pop("columnIndex")
                target_rc[:, 1] = cc_idx[valid] if dropped_sub else cc_idx
                del cc_idx

            write_pos += n_valid
        else:
            del xyz_local

        del valid
        sub_cols.clear()
        sub_cols = next(raw_iter, None) if raw_in_chunk < chunk_cap else None

    if write_pos == 0:
        point_chunk = PointChunk(
            station_id=station_id,
            chunk_index=chunk_idx,
            xyz=np.empty((0, 3), dtype=np.float64),
            normals=np.empty((0, 3), dtype=np.float32) if emit_normals else None,
            intensity=np.empty(0, dtype=np.float32) if emit_intensity else None,
            rgb=np.empty((0, 3), dtype=np.uint8) if emit_rgb else None,
            row_col=np.empty((0, 2), dtype=np.int32) if emit_row_col else None,
            dropped_invalid=dropped_total,
        )
        return point_chunk, raw_in_chunk, next_carry

    if write_pos == chunk_cap:
        point_chunk = PointChunk(
            station_id=station_id,
            chunk_index=chunk_idx,
            xyz=xyz_buf,
            normals=normals_buf,
            intensity=intensity_buf,
            rgb=rgb_buf,
            row_col=row_col_buf,
            dropped_invalid=dropped_total,
        )
        return point_chunk, raw_in_chunk, next_carry

    shrink = arena is None and write_pos < chunk_cap // 4
    xyz_chunk = xyz_buf[:write_pos].copy() if shrink else xyz_buf[:write_pos]
    normals_chunk = (
        (normals_buf[:write_pos].copy() if shrink else normals_buf[:write_pos])
        if normals_buf is not None
        else None
    )
    intensity_chunk = (
        (intensity_buf[:write_pos].copy() if shrink else intensity_buf[:write_pos])
        if intensity_buf is not None
        else None
    )
    rgb_chunk = (
        (rgb_buf[:write_pos].copy() if shrink else rgb_buf[:write_pos])
        if rgb_buf is not None
        else None
    )
    row_col_chunk = (
        (row_col_buf[:write_pos].copy() if shrink else row_col_buf[:write_pos])
        if row_col_buf is not None
        else None
    )
    point_chunk = PointChunk(
        station_id=station_id,
        chunk_index=chunk_idx,
        xyz=xyz_chunk,
        normals=normals_chunk,
        intensity=intensity_chunk,
        rgb=rgb_chunk,
        row_col=row_col_chunk,
        dropped_invalid=dropped_total,
    )
    return point_chunk, raw_in_chunk, next_carry


class E57Stream:
    """Streaming ASTM E2807 reader normalizing coordinates, attributes, and embedded imagery."""

    def __init__(
        self,
        path: str | Path,
        *,
        chunk_size: int = DEFAULT_CHUNK_POINTS,
        verify_crc: str = "header_xml",
        auto_shift: bool = True,
        auto_shift_threshold_m: float = DEFAULT_AUTO_SHIFT_THRESHOLD_M,
        return_filter: str = "all",
    ) -> None:
        if chunk_size <= 0:
            raise ValueError(f"chunk_size must be positive, got {chunk_size}")
        if return_filter not in RETURN_FILTER_MODES:
            raise ValueError(
                f"unsupported return_filter {return_filter!r}; use {RETURN_FILTER_MODES}"
            )
        self.chunk_size = chunk_size
        self.return_filter = return_filter
        self._paged = PagedLogicalStream(path, verify_crc=verify_crc)
        try:
            self._parsed, self.manifest = _build_manifest_from_stream(
                self._paged,
                auto_shift=auto_shift,
                auto_shift_threshold_m=auto_shift_threshold_m,
            )
            self._panoramas_by_id = {pano.image_id: pano for pano in self.manifest.panoramas}
        except (OSError, ValueError):
            self._paged.close()
            raise

    def __enter__(self) -> E57Stream:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def close(self) -> None:
        self._paged.close()

    def _iter_station_chunks_impl(
        self,
        station_id: int,
        *,
        need_normals: bool,
        need_intensity: bool,
        need_rgb: bool,
        need_row_col: bool,
        arena: _ChunkArena | None,
    ) -> Iterator[PointChunk]:
        if station_id < 0 or station_id >= len(self.manifest.stations):
            raise IndexError(
                f"station_id {station_id} out of range (0..{len(self.manifest.stations) - 1})"
            )
        station = self.manifest.stations[station_id]
        raw_scan = self._parsed.scans[station_id]
        available_fields = {spec.name for spec in raw_scan.fields}

        decode_fields: list[str] = []
        if station.coord_encoding == "cartesian":
            decode_fields.extend(("cartesianX", "cartesianY", "cartesianZ"))
            invalid_coord_field = (
                "cartesianInvalidState" if "cartesianInvalidState" in available_fields else None
            )
        else:
            decode_fields.extend(("sphericalRange", "sphericalAzimuth", "sphericalElevation"))
            invalid_coord_field = (
                "sphericalInvalidState" if "sphericalInvalidState" in available_fields else None
            )
        if invalid_coord_field:
            decode_fields.append(invalid_coord_field)
        if "returnCount" in available_fields:
            decode_fields.append("returnCount")
        if self.return_filter != "all" and "returnIndex" in available_fields:
            decode_fields.append("returnIndex")

        emit_normals = need_normals and station.has_normals
        if emit_normals:
            decode_fields.extend(("normalX", "normalY", "normalZ"))

        emit_intensity = need_intensity and station.has_intensity
        if emit_intensity:
            decode_fields.append("intensity")
            if "isIntensityInvalid" in available_fields:
                decode_fields.append("isIntensityInvalid")

        emit_rgb = need_rgb and station.has_rgb
        if emit_rgb:
            decode_fields.extend(("colorRed", "colorGreen", "colorBlue"))
            if "isColorInvalid" in available_fields:
                decode_fields.append("isColorInvalid")

        emit_row_col = need_row_col and station.has_row_col
        if emit_row_col:
            decode_fields.extend(("rowIndex", "columnIndex"))

        if station.point_count == 0:
            return

        is_identity_r = bool(np.array_equal(station.R_world, np.eye(3)))
        rot_t = station.R_world.T
        rot_t_f32 = rot_t.astype(np.float32)
        chunk_idx = 0
        raw_consumed = 0
        carry_cols: dict[str, np.ndarray] | None = None
        subchunk_size = min(self.chunk_size, DECODE_SUBCHUNK_POINTS)
        raw_iter = iter_compressed_vector(
            self._paged,
            raw_scan,
            tuple(decode_fields),
            chunk_size=subchunk_size,
            allow_truncated=self._paged.header.is_truncated,
        )

        while raw_consumed < station.point_count:
            chunk_cap = min(self.chunk_size, station.point_count - raw_consumed)
            point_chunk, raw_in_chunk, carry_cols = _read_station_chunk(
                station,
                station_id,
                chunk_idx,
                chunk_cap,
                raw_iter,
                carry_cols,
                invalid_coord_field=invalid_coord_field,
                return_filter=self.return_filter,
                is_identity_r=is_identity_r,
                rot_t=rot_t,
                rot_t_f32=rot_t_f32,
                emit_normals=emit_normals,
                emit_intensity=emit_intensity,
                emit_rgb=emit_rgb,
                emit_row_col=emit_row_col,
                arena=arena,
            )
            if point_chunk is None:
                break
            raw_consumed += raw_in_chunk
            yield point_chunk
            del point_chunk
            chunk_idx += 1

    def iter_station_chunks(
        self,
        station_id: int,
        *,
        need_normals: bool = False,
        need_intensity: bool = False,
        need_rgb: bool = False,
        need_row_col: bool = False,
        reuse_buffers: bool = False,
    ) -> Iterator[PointChunk]:
        """Yield normalized PointChunk batches in shifted world metres (float64) for one scan."""
        arena: _ChunkArena | None = None
        if reuse_buffers and 0 <= station_id < len(self.manifest.stations):
            cap = min(self.chunk_size, self.manifest.stations[station_id].point_count)
            if cap > 0:
                arena = _ChunkArena(cap)
        yield from self._iter_station_chunks_impl(
            station_id,
            need_normals=need_normals,
            need_intensity=need_intensity,
            need_rgb=need_rgb,
            need_row_col=need_row_col,
            arena=arena,
        )

    def iter_all_chunks(
        self,
        *,
        need_normals: bool = False,
        need_intensity: bool = False,
        need_rgb: bool = False,
        need_row_col: bool = False,
        reuse_buffers: bool = False,
    ) -> Iterator[PointChunk]:
        """Yield normalized PointChunk batches sequentially across all scans in the E57 file."""
        arena: _ChunkArena | None = None
        if reuse_buffers and self.manifest.stations:
            max_pts = max(station.point_count for station in self.manifest.stations)
            cap = min(self.chunk_size, max_pts)
            if cap > 0:
                arena = _ChunkArena(cap)
        for station in self.manifest.stations:
            yield from self._iter_station_chunks_impl(
                station.station_id,
                need_normals=need_normals,
                need_intensity=need_intensity,
                need_rgb=need_rgb,
                need_row_col=need_row_col,
                arena=arena,
            )

    def read_image_bytes(self, image_id: int) -> bytes:
        """Read raw compressed JPEG or PNG bytes for an indexed images2D entry."""
        pano = self._panoramas_by_id.get(image_id)
        if pano is None:
            raise IndexError(f"image_id {image_id} not found in manifest")
        return read_blob_bytes(self._paged, pano.blob_physical_offset, pano.blob_byte_length)

    def read_image_mask_bytes(self, image_id: int) -> bytes | None:
        """Read optional PNG imageMask blob bytes for an indexed images2D entry."""
        pano = self._panoramas_by_id.get(image_id)
        if pano is None:
            raise IndexError(f"image_id {image_id} not found in manifest")
        if pano.mask_physical_offset is None or pano.mask_byte_length is None:
            return None
        return read_blob_bytes(self._paged, pano.mask_physical_offset, pano.mask_byte_length)

    def project_panorama_rays(
        self,
        image_id: int,
        uv_pixels: np.ndarray,
        *,
        pinhole_conv: tuple[int, int, int] = (1, -1, -1),
    ) -> tuple[np.ndarray, np.ndarray]:
        """Project 0-indexed (N, 2) pixel coords into (origins, unit_dirs) float64 (N, 3)."""
        pano = self._panoramas_by_id.get(image_id)
        if pano is None:
            raise IndexError(f"image_id {image_id} not found in manifest")
        if pano.representation == "visual_reference":
            raise ValueError(f"image {image_id} has non-metric visual_reference representation")
        if pano.R_world is None or pano.t_world is None:
            raise ValueError(f"image {image_id} lacks camera pose")
        if pinhole_conv not in PINHOLE_RIGHT_HANDED_CONVS:
            raise ValueError(
                f"invalid right-handed pinhole_conv {pinhole_conv}; "
                f"expected {PINHOLE_RIGHT_HANDED_CONVS}"
            )

        uv = np.asarray(uv_pixels, dtype=np.float64)
        if uv.ndim != 2 or uv.shape[1] != 2:
            raise ValueError(f"uv_pixels must have shape (N, 2), got {uv.shape}")
        if len(uv) == 0:
            return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.float64)

        u = uv[:, 0] + 0.5
        v = uv[:, 1] + 0.5
        if pano.representation == "spherical":
            pw = pano.intrinsics.get("pixel_width", 0.0)
            ph = pano.intrinsics.get("pixel_height", 0.0)
            if pw <= 0.0 or ph <= 0.0:
                raise ValueError(f"image {image_id}: invalid spherical pixel angles ({pw}, {ph})")
            az = (pano.width * 0.5 - u) * pw
            el = (pano.height * 0.5 - v) * ph
            cos_el = np.cos(el)
            d_cam = np.column_stack((cos_el * np.cos(az), cos_el * np.sin(az), np.sin(el)))
        elif pano.representation == "pinhole":
            focal = pano.intrinsics.get("focal_length_m", 0.0)
            pw = pano.intrinsics.get("pixel_width", 0.0)
            ph = pano.intrinsics.get("pixel_height", 0.0)
            if focal <= 0.0 or pw <= 0.0 or ph <= 0.0:
                raise ValueError(
                    f"image {image_id}: invalid pinhole intrinsics ({focal}, {pw}, {ph})"
                )
            f_px = focal / pw
            f_py = focal / ph
            cx = pano.intrinsics.get("cx", pano.width * 0.5)
            cy = pano.intrinsics.get("cy", pano.height * 0.5)
            sx, sy, fz = pinhole_conv
            d_cam = np.column_stack(
                (sx * (u - cx) / f_px, sy * (v - cy) / f_py, np.full(len(u), float(fz)))
            )
            d_cam /= np.linalg.norm(d_cam, axis=1, keepdims=True)
        elif pano.representation == "cylindrical":
            pw = pano.intrinsics.get("pixel_width", 0.0)
            ph = pano.intrinsics.get("pixel_height", 0.0)
            radius = pano.intrinsics.get("radius_m", 0.0)
            if pw <= 0.0 or ph <= 0.0 or radius <= 0.0:
                raise ValueError(
                    f"image {image_id}: invalid cylindrical intrinsics ({pw}, {ph}, {radius})"
                )
            cy = pano.intrinsics.get("cy", pano.height * 0.5)
            az = (pano.width * 0.5 - u) * pw
            el = np.arctan2((cy - v) * ph / radius, 1.0)
            cos_el = np.cos(el)
            d_cam = np.column_stack((cos_el * np.cos(az), cos_el * np.sin(az), np.sin(el)))
        else:
            raise ValueError(f"unsupported image representation {pano.representation!r}")

        d_world = d_cam @ pano.R_world.T
        d_world /= np.linalg.norm(d_world, axis=1, keepdims=True)
        origins = np.broadcast_to(pano.t_world, (len(uv), 3)).copy()
        return origins, d_world
