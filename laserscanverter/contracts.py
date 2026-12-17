from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, IntFlag
from pathlib import Path
from typing import Literal

import numpy as np

BEV_CHANNELS_8: tuple[str, ...] = (
    "occ_low",
    "occ_mid",
    "occ_high",
    "floor_vis",
    "ceil_vis",
    "density",
    "vert_frac",
    "below_floor",
)

BEV_CHANNELS_14: tuple[str, ...] = BEV_CHANNELS_8 + (
    "lintel_occ",
    "planarity",
    "vert_normal_frac",
    "cos2_normal",
    "sin2_normal",
    "ceil_contact",
)

SEM_CLASSES_8: tuple[str, ...] = (
    "outside",
    "room",
    "wall",
    "door",
    "window",
    "full_opening",
    "furniture_mep",
    "stair_slab_opening",
)


class ScanTopology(str, Enum):
    STRUCTURED_MULTISTATION = "structured_multistation"
    SINGLE_STRUCTURED_STATION = "single_structured_station"
    HYBRID_PANORAMAS = "hybrid_panoramas"
    UNIFIED_WITH_IMAGE_POSES = "hybrid_panoramas"
    UNIFIED_MERGED = "unified_merged"

    @classmethod
    def _missing_(cls, raw: object) -> ScanTopology | None:
        if raw == "unified_with_image_poses":
            return cls.HYBRID_PANORAMAS
        return None


@dataclass(frozen=True)
class IngestWarning:
    code: str
    station_id: int | None
    message: str

    def to_dict(self) -> dict[str, object]:
        return {
            "code": self.code,
            "station_id": self.station_id,
            "message": self.message,
        }


@dataclass(frozen=True)
class CoordinateFrameSpec:
    """World coordinate origin shift in metres (Z up) applied at ingest."""

    local_origin_shift: tuple[float, float, float]
    crs_wkt: str | None = None
    units: str = "meter"

    def to_dict(self) -> dict[str, object]:
        return {
            "local_origin_shift": list(self.local_origin_shift),
            "crs_wkt": self.crs_wkt,
            "units": self.units,
        }


@dataclass(frozen=True)
class FileProvenance:
    vendor: str
    software_version: str | None
    sensor_model: str | None
    e57_version: tuple[int, int]
    extensions: dict[str, str]

    def to_dict(self) -> dict[str, object]:
        return {
            "vendor": self.vendor,
            "software_version": self.software_version,
            "sensor_model": self.sensor_model,
            "e57_version": list(self.e57_version),
            "extensions": dict(self.extensions),
        }


@dataclass(frozen=True, eq=False)
class StationRecord:
    """Normalized E57 Data3D station metadata; pose arrays are float64 in shifted world metres."""

    station_id: int
    guid: str | None
    name: str | None
    point_count: int
    R_world: np.ndarray
    t_world: np.ndarray
    optical_origin: np.ndarray | None
    tilt_deg: float
    angular_step_rad: tuple[float, float] | None
    angular_step_source: str | None
    coord_encoding: str
    has_normals: bool
    normals_semantic: str
    has_intensity: bool
    intensity_limits: tuple[float, float] | None
    has_rgb: bool
    color_limits: tuple[tuple[float, float], tuple[float, float], tuple[float, float]] | None
    has_row_col: bool
    grid_shape: tuple[int, int] | None
    header_bounds_local: tuple[float, float, float, float, float, float] | None

    def __post_init__(self) -> None:
        self.R_world.flags.writeable = False
        self.t_world.flags.writeable = False
        if self.optical_origin is not None:
            self.optical_origin.flags.writeable = False

    def to_dict(self) -> dict[str, object]:
        return {
            "station_id": self.station_id,
            "guid": self.guid,
            "name": self.name,
            "point_count": self.point_count,
            "R_world": self.R_world.tolist(),
            "t_world": self.t_world.tolist(),
            "optical_origin": None if self.optical_origin is None else self.optical_origin.tolist(),
            "tilt_deg": self.tilt_deg,
            "angular_step_rad": (
                None if self.angular_step_rad is None else list(self.angular_step_rad)
            ),
            "angular_step_source": self.angular_step_source,
            "coord_encoding": self.coord_encoding,
            "has_normals": self.has_normals,
            "normals_semantic": self.normals_semantic,
            "has_intensity": self.has_intensity,
            "intensity_limits": (
                None if self.intensity_limits is None else list(self.intensity_limits)
            ),
            "has_rgb": self.has_rgb,
            "color_limits": (
                None
                if self.color_limits is None
                else [list(bounds) for bounds in self.color_limits]
            ),
            "has_row_col": self.has_row_col,
            "grid_shape": None if self.grid_shape is None else list(self.grid_shape),
            "header_bounds_local": (
                None if self.header_bounds_local is None else list(self.header_bounds_local)
            ),
        }


@dataclass(frozen=True, eq=False)
class PanoramaRecord:
    """Lazy index entry for an E57 images2D frame; pose is float64 in shifted world metres."""

    image_id: int
    guid: str | None
    station_id: int | None
    associated_data3d_guid: str | None
    cubemap_group_id: int | None
    representation: str
    image_format: str
    width: int
    height: int
    R_world: np.ndarray | None
    t_world: np.ndarray | None
    intrinsics: dict[str, float]
    blob_physical_offset: int
    blob_byte_length: int
    mask_physical_offset: int | None = None
    mask_byte_length: int | None = None
    name: str | None = None

    def __post_init__(self) -> None:
        if self.R_world is not None:
            self.R_world.flags.writeable = False
        if self.t_world is not None:
            self.t_world.flags.writeable = False

    def to_dict(self) -> dict[str, object]:
        return {
            "image_id": self.image_id,
            "guid": self.guid,
            "name": self.name,
            "station_id": self.station_id,
            "associated_data3d_guid": self.associated_data3d_guid,
            "cubemap_group_id": self.cubemap_group_id,
            "representation": self.representation,
            "image_format": self.image_format,
            "width": self.width,
            "height": self.height,
            "R_world": None if self.R_world is None else self.R_world.tolist(),
            "t_world": None if self.t_world is None else self.t_world.tolist(),
            "intrinsics": dict(self.intrinsics),
            "blob_physical_offset": self.blob_physical_offset,
            "blob_byte_length": self.blob_byte_length,
            "mask_physical_offset": self.mask_physical_offset,
            "mask_byte_length": self.mask_byte_length,
        }


@dataclass(frozen=True)
class IngestManifest:
    """Header-only E57 ingest manifest; camera_origins returns float64 (K, 3) shifted metres."""

    path: str
    file_size_bytes: int
    scan_topology: ScanTopology
    provenance: FileProvenance
    coord_frame: CoordinateFrameSpec
    total_points: int
    stations: tuple[StationRecord, ...]
    panoramas: tuple[PanoramaRecord, ...]
    warnings: tuple[IngestWarning, ...]
    camera_station_centers: tuple[tuple[float, float, float], ...] = ()
    schema_version: str = "1.0"

    @property
    def camera_origins(self) -> np.ndarray:
        origins = np.asarray(self.camera_station_centers, dtype=np.float64).reshape(-1, 3)
        origins.flags.writeable = False
        return origins

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "path": self.path,
            "file_size_bytes": self.file_size_bytes,
            "scan_topology": self.scan_topology.value,
            "provenance": self.provenance.to_dict(),
            "coord_frame": self.coord_frame.to_dict(),
            "total_points": self.total_points,
            "stations": [station.to_dict() for station in self.stations],
            "panoramas": [pano.to_dict() for pano in self.panoramas],
            "camera_station_centers": [list(center) for center in self.camera_station_centers],
            "warnings": [warning.to_dict() for warning in self.warnings],
        }


@dataclass(frozen=True, eq=False)
class PointChunk:
    """Streamed valid points in shifted world metres (Z up); shapes (N, 3)/(N,)/(N, 2) or empty."""

    station_id: int
    chunk_index: int
    xyz: np.ndarray
    normals: np.ndarray | None = None
    intensity: np.ndarray | None = None
    rgb: np.ndarray | None = None
    row_col: np.ndarray | None = None
    dropped_invalid: int = 0


class EmptyPointCloudError(ValueError):
    """Raised when Tier 2 preprocessing receives zero valid points."""


class VoxelFlags(IntFlag):
    """Bitmask flags stored per voxel in VoxelField.flags (uint8)."""

    NONE = 0
    IS_PLANAR = 1 << 0
    IS_VERTICAL = 1 << 1
    IS_HORIZONTAL = 1 << 2
    IS_INTERIOR = 1 << 3
    IS_NON_VIRTUAL = 1 << 4
    NORMALS_ORIENTED = 1 << 5


class NormalSource(str, Enum):
    PRECOMPUTED_VERIFIED = "precomputed_verified"
    PCA_BILATERAL = "pca_bilateral"
    PCA_BILATERAL_RAY_ORIENTED = "pca_bilateral_ray_oriented"


@dataclass(frozen=True)
class PreprocessWarning:
    code: str
    module: str
    station_id: int | None
    message: str


@dataclass(frozen=True)
class NormalVerificationReport:
    """Statistical audit outcome comparing E57 normalX/Y/Z against local Bilateral PCA."""

    had_precomputed_normals: bool
    decision: str
    sample_planar_count: int
    median_pca_angle_deg: float | None
    p90_pca_angle_deg: float | None
    frac_within_15deg: float | None
    median_ray_angle_deg: float | None


@dataclass(frozen=True, eq=False)
class MirrorSeed:
    """Optional calibrated 2D panorama mask seed passed into reflect_filter."""

    image_id: int
    station_id: int | None
    camera_origin_world: np.ndarray
    boundary_rays_world: np.ndarray
    label: str
    confidence: float

    def __post_init__(self) -> None:
        self.camera_origin_world.flags.writeable = False
        self.boundary_rays_world.flags.writeable = False


@dataclass(frozen=True, eq=False)
class MirrorAperture:
    """Confirmed 2D reflective aperture on a vertical plane for one structured station."""

    station_id: int
    normal: np.ndarray
    d: float
    u_axis: np.ndarray
    v_axis: np.ndarray
    origin_on_plane: np.ndarray
    u_bounds: tuple[float, float]
    v_bounds: tuple[float, float]
    match_ratio: float
    touches_floor: bool
    panorama_seeded: bool
    virtual_point_count: int

    def __post_init__(self) -> None:
        self.normal.flags.writeable = False
        self.u_axis.flags.writeable = False
        self.v_axis.flags.writeable = False
        self.origin_on_plane.flags.writeable = False


@dataclass(frozen=True)
class ReflectionReport:
    """Immutable audit summary emitted by preprocess.reflect_filter."""

    schema_version: str
    executed: bool
    skipped_reason: str | None
    stations_evaluated: int
    stations_pass2_run: int
    stations_pass2_skipped: int
    total_input_points: int
    total_virtual_points_removed: int
    apertures: tuple[MirrorAperture, ...]
    warnings: tuple[PreprocessWarning, ...]


@dataclass(frozen=True, eq=False)
class VoxelField:
    """Immutable 3 cm (or adaptive 4 cm) sparse voxel field in shifted world metres."""

    schema_version: str
    voxel_m: float
    key_encoding: str
    local_origin_shift: tuple[float, float, float]
    total_raw_points_ingested: int
    packed_keys: np.ndarray
    xyz: np.ndarray
    counts: np.ndarray
    z_min: np.ndarray
    z_max: np.ndarray
    normals: np.ndarray
    planarity: np.ndarray
    linearity: np.ndarray
    curvature: np.ndarray
    gap_frac: np.ndarray
    flags: np.ndarray
    primary_sid: np.ndarray
    intensity_mean: np.ndarray | None
    rgb_mean: np.ndarray | None
    normal_source: NormalSource
    normal_audit: NormalVerificationReport
    peak_ram_mb_measured: float
    warnings: tuple[PreprocessWarning, ...]

    def __post_init__(self) -> None:
        for arr in (
            self.packed_keys,
            self.xyz,
            self.counts,
            self.z_min,
            self.z_max,
            self.normals,
            self.planarity,
            self.linearity,
            self.curvature,
            self.gap_frac,
            self.flags,
            self.primary_sid,
        ):
            arr.flags.writeable = False
        if self.intensity_mean is not None:
            self.intensity_mean.flags.writeable = False
        if self.rgb_mean is not None:
            self.rgb_mean.flags.writeable = False


@dataclass(frozen=True, eq=False)
class LevelEnvelope:
    """Immutable per-story spatially varying elevation envelope and exterior-rejection masks."""

    schema_version: str
    level_id: int
    label: str
    z_floor_median_m: float
    z_ceil_median_m: float
    z_bounds_m: tuple[float, float]
    hf_origin_xy: tuple[float, float]
    hf_cell_m: float
    z_floor_grid: np.ndarray
    z_ceil_grid: np.ndarray
    z_floor_observed_mask: np.ndarray
    z_ceil_observed_mask: np.ndarray
    hull_origin_xy: tuple[float, float]
    hull_cell_m: float
    interior_hull_mask: np.ndarray
    bev_context_mask: np.ndarray
    alpha_boundary_xy: np.ndarray | None
    ceiling_coverage_ratio: float
    seeded_by_cameras: bool
    camera_origins_xy: np.ndarray
    warnings: tuple[PreprocessWarning, ...]

    def __post_init__(self) -> None:
        for arr in (
            self.z_floor_grid,
            self.z_ceil_grid,
            self.z_floor_observed_mask,
            self.z_ceil_observed_mask,
            self.interior_hull_mask,
            self.bev_context_mask,
            self.camera_origins_xy,
        ):
            arr.flags.writeable = False
        if self.alpha_boundary_xy is not None:
            self.alpha_boundary_xy.flags.writeable = False


@dataclass(frozen=True, eq=False)
class BEVRasterBundle:
    """Immutable story-normalized 2 cm BEV tensor and physical gating masks for one level."""

    schema_version: str
    level_id: int
    label: str
    origin_xy: tuple[float, float]
    local_origin_shift: tuple[float, float, float]
    pixel_m: float
    shape_hw: tuple[int, int]
    channel_names: tuple[str, ...]
    tensor: np.ndarray
    seen_mask: np.ndarray
    bev_context_mask: np.ndarray
    interior_hull_mask: np.ndarray
    deep_below_mask: np.ndarray
    sloped_stair_mask: np.ndarray
    z_floor_med_m: float
    z_ceil_med_m: float
    n_points_rasterized: int

    def __post_init__(self) -> None:
        if self.pixel_m <= 0.0:
            raise ValueError(f"pixel_m must be positive, got {self.pixel_m}")
        height, width = self.shape_hw
        expected_shape = (len(self.channel_names), height, width)
        if self.tensor.shape != expected_shape:
            raise ValueError(
                f"tensor shape {self.tensor.shape} does not match expected {expected_shape}"
            )
        if self.tensor.dtype != np.float32:
            raise ValueError(f"tensor dtype must be float32, got {self.tensor.dtype}")
        for name, mask in (
            ("seen_mask", self.seen_mask),
            ("bev_context_mask", self.bev_context_mask),
            ("interior_hull_mask", self.interior_hull_mask),
            ("deep_below_mask", self.deep_below_mask),
            ("sloped_stair_mask", self.sloped_stair_mask),
        ):
            if mask.shape != (height, width):
                raise ValueError(
                    f"{name} shape {mask.shape} does not match shape_hw {(height, width)}"
                )
            if mask.dtype != np.bool_:
                raise ValueError(f"{name} dtype must be bool, got {mask.dtype}")
            mask.flags.writeable = False
        self.tensor.flags.writeable = False


@dataclass(frozen=True)
class ModelMetadata:
    """Immutable audited checkpoint descriptor emitted by model_registry.describe_checkpoint."""

    schema_version: str
    checkpoint_path: str
    sha256: str
    model_role: str
    arch: str
    in_channels: int
    channel_names: tuple[str, ...]
    class_names: tuple[str, ...]
    aux_heads: tuple[str, ...]
    param_count: int
    pixel_m: float
    temperature: float
    license_id: str
    expanded_from_channels: int | None = None

    def __post_init__(self) -> None:
        if self.pixel_m <= 0.0:
            raise ValueError(f"pixel_m must be positive, got {self.pixel_m}")
        if self.temperature <= 0.0:
            raise ValueError(f"temperature must be positive, got {self.temperature}")
        if len(self.channel_names) != self.in_channels:
            raise ValueError(
                f"in_channels={self.in_channels} does not match "
                f"len(channel_names)={len(self.channel_names)}"
            )


@dataclass(frozen=True, eq=False)
class SemanticBEVBundle:
    """Immutable calibrated neural perception output handed from Tier 3 to Tier 4."""

    schema_version: str
    level_id: int
    label: str
    origin_xy: tuple[float, float]
    local_origin_shift: tuple[float, float, float]
    pixel_m: float
    shape_hw: tuple[int, int]
    class_names: tuple[str, ...]
    model_meta: ModelMetadata
    sem: np.ndarray
    prob: np.ndarray
    entropy: np.ndarray
    margin: np.ndarray
    tta_var: np.ndarray
    seen_mask: np.ndarray
    dist_m: np.ndarray | None
    orient_cos2_sin2: np.ndarray | None
    heights_m: np.ndarray | None
    class7_gated_mask: np.ndarray
    class7_blobs_kept: int
    class7_blobs_suppressed: int
    inference_device: str
    inference_elapsed_s: float
    peak_vram_mb: float | None

    def __post_init__(self) -> None:
        if self.pixel_m <= 0.0:
            raise ValueError(f"pixel_m must be positive, got {self.pixel_m}")
        height, width = self.shape_hw
        if self.sem.shape != (height, width) or self.sem.dtype != np.uint8:
            raise ValueError(
                f"sem must be uint8 {(height, width)}, got {self.sem.dtype} {self.sem.shape}"
            )
        if self.prob.shape != (len(self.class_names), height, width):
            raise ValueError(
                f"prob shape {self.prob.shape} does not match "
                f"{(len(self.class_names), height, width)}"
            )
        for arr in (
            self.sem,
            self.prob,
            self.entropy,
            self.margin,
            self.tta_var,
            self.seen_mask,
            self.class7_gated_mask,
        ):
            arr.flags.writeable = False
        if self.dist_m is not None:
            self.dist_m.flags.writeable = False
        if self.orient_cos2_sin2 is not None:
            self.orient_cos2_sin2.flags.writeable = False
        if self.heights_m is not None:
            self.heights_m.flags.writeable = False


@dataclass(frozen=True)
class PanoramaOpeningPrior:
    """Optional Apache-2.0 panorama vision sidecar prior projected into shifted world 3D."""

    schema_version: str
    label: str
    p1_xy: tuple[float, float]
    p2_xy: tuple[float, float]
    z_sill_m: float
    z_head_m: float
    confidence: float
    supporting_image_ids: tuple[int, ...]
    sidecar_model: str


ThicknessSource = Literal[
    "twin_face_measured",
    "reveal_estimated",
    "neighbor_propagated",
    "perimeter_consensus",
    "prior_default",
]
ConnectionEnd = Literal["ATSTART", "ATEND", "ATPATH"]
JunctionKind = Literal["L", "T", "X"]
OpeningKind = Literal["door", "window", "full_opening"]
OpeningSource = Literal[
    "density_drop",
    "floor_continuity",
    "jamb_recess",
    "jamb_recess+pano",
    "pano_prior_only",
    "semantic_heights_fallback",
]


@dataclass(frozen=True)
class WallFaceCandidate:
    """Single 3D planar wall face extracted by semantic-gated HYSAC + Huber IRLS."""

    face_id: int
    p1_xy: tuple[float, float]
    p2_xy: tuple[float, float]
    normal_xy: tuple[float, float]
    z_min_m: float
    z_max_m: float
    inlier_voxel_count: int
    fit_rmse_m: float
    tile_support_frac: float
    gate_mode: Literal["per_station_max_ratio", "adaptive_relative"]
    semantic_wall_prob: float
    paired_face_id: int | None

    def __post_init__(self) -> None:
        if self.z_max_m < self.z_min_m:
            raise ValueError(
                f"WallFaceCandidate {self.face_id}: z_max_m={self.z_max_m} < z_min_m={self.z_min_m}"
            )
        norm = float(np.hypot(self.normal_xy[0], self.normal_xy[1]))
        if not np.isfinite(norm) or abs(norm - 1.0) > 1e-2:
            raise ValueError(
                f"WallFaceCandidate {self.face_id} normal_xy must be unit length, got norm={norm}"
            )


@dataclass(frozen=True)
class WallSegment:
    """Parametric straight or curved (R >= 2 m) wall axis aligned with Archicad 28 IFC4."""

    wall_id: int
    p1_xy: tuple[float, float]
    p2_xy: tuple[float, float]
    thickness_m: float
    thickness_source: ThicknessSource
    z_bottom_m: float
    z_top_m: float
    is_external: bool
    left_face_offset_m: float
    right_face_offset_m: float
    arc_center_xy: tuple[float, float] | None
    arc_radius_m: float | None
    arc_ccw: bool | None
    source_face_ids: tuple[int, ...]
    tile_support_frac: float
    fit_rmse_m: float | None
    mean_entropy: float
    has_sloped_ceiling: bool = False
    raw_wall_ids: tuple[int, ...] = ()
    unsupported_closure: bool = False

    @property
    def body_offset_m(self) -> float:
        """Signed offset of the material centre from the fixed wall reference axis."""
        if self.arc_radius_m is not None:
            return 0.0
        return (self.left_face_offset_m + self.right_face_offset_m) / 2

    @property
    def thickness_uncertainty_m(self) -> float:
        """Nominal review allowance by evidence type, not a calibrated confidence interval."""
        return {
            "twin_face_measured": 0.005,
            "reveal_estimated": 0.015,
            "neighbor_propagated": 0.020,
            "perimeter_consensus": 0.030,
            "prior_default": 0.080,
        }[self.thickness_source]

    @property
    def fit_rmse_status(self) -> str:
        return "UNMEASURED" if self.fit_rmse_m is None else "MEASURED"

    @property
    def needs_review(self) -> bool:
        return bool(
            self.has_sloped_ceiling
            or self.fit_rmse_m is None
            or self.fit_rmse_m > 0.015
            or self.thickness_source in ("prior_default", "neighbor_propagated")
            or self.tile_support_frac < 0.50
            or self.mean_entropy >= 0.45
        )

    def __post_init__(self) -> None:
        if self.fit_rmse_m is not None and (
            not np.isfinite(self.fit_rmse_m) or self.fit_rmse_m < 0
        ):
            raise ValueError("Wall RMSE must be finite and nonnegative or None")
        if self.thickness_m <= 0.0:
            raise ValueError(
                f"WallSegment {self.wall_id} thickness_m must be > 0, got {self.thickness_m}"
            )
        if self.z_top_m <= self.z_bottom_m:
            raise ValueError(
                f"WallSegment {self.wall_id} z_top_m={self.z_top_m} <= z_bottom_m={self.z_bottom_m}"
            )
        if self.arc_radius_m is not None and self.arc_radius_m < 2.0:
            raise ValueError(
                f"WallSegment {self.wall_id} arc_radius_m must be >= 2.0 m, got {self.arc_radius_m}"
            )


@dataclass(frozen=True)
class WallJunction:
    """Topological wall-axis meeting mapped directly to IFC4 IfcRelConnectsPathElements."""

    junction_id: int
    wall_a_id: int
    end_a: ConnectionEnd
    wall_b_id: int
    end_b: ConnectionEnd
    kind: JunctionKind
    xy_m: tuple[float, float]
    angle_deg: float
    priority_a: int
    priority_b: int


@dataclass(frozen=True)
class OpeningCandidateLog:
    """Decision for one host interval. Scores are raw model outputs, not calibrated odds."""

    level_id: int
    host_wall_id: int
    u_start_m: float
    u_end_m: float
    triggers: tuple[str, ...]
    max_p_door: float
    max_p_window: float
    max_p_full: float
    void_h_m: float
    recess_h_m: float
    solid_med: float
    solid_wall_col_frac: float
    fg_occ_col_frac: float
    outcome: Literal["ACCEPTED", "REJECTED"]
    rejection_code: str | None
    opening_id: int | None
    kind: OpeningKind | None
    source: OpeningSource | None
    z_sill_m: float | None
    z_head_m: float | None
    confidence: float | None
    needs_review: bool | None
    mean_p_door: float | None = None
    mean_p_window: float | None = None
    mean_p_full: float | None = None
    local_floor_m: float | None = None
    local_ceil_m: float | None = None
    pre_recovery_sill_m: float | None = None
    base_face_frac: float | None = None
    inward_support_m: float | None = None
    door_recovery_blockers: tuple[str, ...] = ()


@dataclass(frozen=True)
class OpeningElement:
    """Hosted rectangular void / door / window anchored in host WallSegment (u, z) frame."""

    opening_id: int
    host_wall_id: int
    kind: OpeningKind
    u_start_m: float
    u_end_m: float
    z_sill_m: float
    z_head_m: float
    confidence: float
    source: OpeningSource
    panorama_image_ids: tuple[int, ...]
    needs_review: bool = False
    # Signed along the left normal of the fixed wall axis, in metres.
    pane_offset_m: float | None = None

    def __post_init__(self) -> None:
        if self.pane_offset_m is not None and (
            self.kind != "window" or not np.isfinite(self.pane_offset_m)
        ):
            raise ValueError("Only windows accept a finite pane offset")
        if self.u_end_m <= self.u_start_m:
            raise ValueError(
                f"OpeningElement {self.opening_id}: u_end_m={self.u_end_m} <= {self.u_start_m}"
            )
        if self.z_head_m <= self.z_sill_m:
            raise ValueError(
                f"OpeningElement {self.opening_id}: z_head_m={self.z_head_m} <= {self.z_sill_m}"
            )


@dataclass(frozen=True, eq=False)
class RoomPolygon:
    """Watertight interior room polygon mapped directly to IFC4 IfcSpace (Archicad Zone)."""

    room_id: int
    name: str
    exterior_xy: np.ndarray
    holes_xy: tuple[np.ndarray, ...]
    area_m2: float
    perimeter_m: float
    z_floor_m: float
    z_ceil_m: float
    bounding_wall_ids: tuple[int, ...]
    seeded_by_cameras: bool
    camera_count: int
    mean_room_prob: float

    def __post_init__(self) -> None:
        if (
            self.exterior_xy.ndim != 2
            or self.exterior_xy.shape[1] != 2
            or len(self.exterior_xy) < 3
        ):
            raise ValueError(
                f"RoomPolygon {self.room_id} exterior_xy must be (N>=3, 2), "
                f"got {self.exterior_xy.shape}"
            )
        self.exterior_xy.flags.writeable = False
        for hole in self.holes_xy:
            if hole.ndim != 2 or hole.shape[1] != 2 or len(hole) < 3:
                raise ValueError(
                    f"RoomPolygon {self.room_id} hole must be (M>=3, 2), got {hole.shape}"
                )
            hole.flags.writeable = False


@dataclass(frozen=True)
class WallTopologyGraph:
    """Complete immutable Tier 4 output handed to Tier 5 (IFC4 Archicad export & QA)."""

    schema_version: str
    level_id: int
    label: str
    local_origin_shift: tuple[float, float, float]
    walls: tuple[WallSegment, ...]
    junctions: tuple[WallJunction, ...]
    openings: tuple[OpeningElement, ...]
    rooms: tuple[RoomPolygon, ...]
    face_candidates: tuple[WallFaceCandidate, ...]
    milp_status: int
    milp_mip_gap: float | None
    milp_cell_count: int
    milp_solve_s: float
    median_wall_rmse_m: float | None
    warnings: tuple[str, ...]
    wall_id_remap: tuple[tuple[int, ...], ...] = ()  # Indexed by raw wall ID.


@dataclass(frozen=True)
class IFCValidationResult:
    """Automated IFC4 schema, Archicad DTV editability, parity, and round-trip geometry audit."""

    schema_valid: bool
    express_errors: tuple[str, ...]
    wall_count_expected: int
    wall_count_ifc: int
    curved_wall_count_ifc: int
    junction_count_expected: int
    junction_count_ifc: int
    opening_count_expected: int
    opening_count_ifc: int
    door_count_expected: int
    door_count_ifc: int
    window_count_expected: int
    window_count_ifc: int
    slab_count_ifc: int
    stair_void_count_ifc: int
    space_count_expected: int
    space_count_ifc: int
    brep_fallback_count: int
    missing_qa_pset_count: int
    orphan_filling_count: int
    georeference_valid: bool
    geometry_roundtrip_valid: bool = True
    max_wall_axis_err_m: float = 0.0
    max_space_area_rel_err: float = 0.0
    geometry_errors: tuple[str, ...] = ()
    qa_warnings: tuple[str, ...] = ()

    @property
    def passed(self) -> bool:
        return (
            self.schema_valid
            and self.georeference_valid
            and self.geometry_roundtrip_valid
            and not self.brep_fallback_count
            and not self.missing_qa_pset_count
            and not self.orphan_filling_count
            and self.wall_count_ifc > 0
            and self.wall_count_ifc == self.wall_count_expected
            and self.space_count_ifc == self.space_count_expected
            and self.junction_count_ifc == self.junction_count_expected
            and self.opening_count_ifc == self.opening_count_expected
            and self.door_count_ifc == self.door_count_expected
            and self.window_count_ifc == self.window_count_expected
        )

    def exit_code(self, strict: bool) -> int:
        if not self.passed:
            return 1
        return 2 if strict and self.qa_warnings else 0

    def __post_init__(self) -> None:
        counts = (
            self.wall_count_expected,
            self.wall_count_ifc,
            self.curved_wall_count_ifc,
            self.junction_count_expected,
            self.junction_count_ifc,
            self.opening_count_expected,
            self.opening_count_ifc,
            self.door_count_expected,
            self.door_count_ifc,
            self.window_count_expected,
            self.window_count_ifc,
            self.slab_count_ifc,
            self.stair_void_count_ifc,
            self.space_count_expected,
            self.space_count_ifc,
            self.brep_fallback_count,
            self.missing_qa_pset_count,
            self.orphan_filling_count,
        )
        if any(count < 0 for count in counts):
            raise ValueError(f"IFCValidationResult counts must be >= 0, got {counts}")
        if self.max_wall_axis_err_m < 0.0 or self.max_space_area_rel_err < 0.0:
            raise ValueError(
                "round-trip error metrics must be >= 0.0, "
                f"got wall={self.max_wall_axis_err_m}, space={self.max_space_area_rel_err}"
            )


@dataclass(frozen=True)
class ParametricBIMArtifact:
    """Immutable end-to-end Tier 5 export and QA deliverable summary."""

    schema_version: str
    ifc_path: str
    qa_json_path: str
    qa_markdown_path: str
    qa_plot_paths: tuple[str, ...]
    validation: IFCValidationResult
    level_count: int
    total_room_area_m2: float
    wall_prior_default_count: int
    wall_high_entropy_count: int
    median_wall_rmse_m: float | None
    p90_wall_rmse_m: float | None
    elapsed_total_s: float
    peak_host_ram_mb: float
    peak_python_alloc_mb: float = 0.0
    peak_process_rss_mb: float = 0.0
    peak_gpu_vram_mb: float = 0.0
    stage_python_alloc_mb: tuple[tuple[str, float], ...] = ()

    def __post_init__(self) -> None:
        if self.level_count < 1:
            raise ValueError(f"level_count must be >= 1, got {self.level_count}")
        if self.total_room_area_m2 < 0.0:
            raise ValueError(f"total_room_area_m2 must be >= 0.0, got {self.total_room_area_m2}")
        if any(v is not None and v < 0.0 for v in (self.median_wall_rmse_m, self.p90_wall_rmse_m)):
            raise ValueError(
                f"wall RMSE must be >= 0.0, got median={self.median_wall_rmse_m}, "
                f"p90={self.p90_wall_rmse_m}"
            )


@dataclass(frozen=True)
class PipelineConfig:
    """Validated runtime configuration passed into pipeline.run_pipeline()."""

    e57_path: Path
    checkpoint_path: Path | None
    out_dir: Path
    chunk_size: int = 2_000_000
    verify_crc: Literal["header_xml", "full", "none"] = "header_xml"
    device: Literal["auto", "cuda", "cpu"] = "auto"
    enable_pano_sidecar: bool = False
    render_qa_plots: bool = False
    debug_dir: Path | None = None
    tau_edge: float = 0.38
    perception: Literal["neural", "geometry"] = "neural"

    def __post_init__(self) -> None:
        if self.perception not in ("neural", "geometry"):
            raise ValueError("Unknown perception mode")
        if self.perception == "geometry" and self.enable_pano_sidecar:
            raise ValueError("Geometry mode excludes panorama priors")
        if self.chunk_size < 10_000:
            raise ValueError(f"chunk_size must be >= 10_000, got {self.chunk_size}")
        if self.verify_crc not in ("header_xml", "full", "none"):
            raise ValueError(f"unsupported verify_crc: {self.verify_crc}")
        if self.device not in ("auto", "cuda", "cpu"):
            raise ValueError(f"unsupported device: {self.device}")
        if not (0.0 < self.tau_edge < 1.0):
            raise ValueError(f"tau_edge must be in (0, 1), got {self.tau_edge}")
