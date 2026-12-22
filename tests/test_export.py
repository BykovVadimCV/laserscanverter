from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from laserscanverter.contracts import (
    CoordinateFrameSpec,
    FileProvenance,
    IngestManifest,
    OpeningElement,
    RoomPolygon,
    ScanTopology,
    WallJunction,
    WallSegment,
    WallTopologyGraph,
)
from laserscanverter.export.ifc4_archicad import export_ifc4_archicad
from laserscanverter.export.qa_report import (
    audit_ifc_export,
    audit_ifc_file_only,
    write_qa_report,
)


def _make_manifest(
    shift: tuple[float, float, float] = (0.0, 0.0, 0.0),
    crs_wkt: str | None = None,
) -> IngestManifest:
    return IngestManifest(
        path="synthetic_apartment.e57",
        file_size_bytes=1024,
        scan_topology=ScanTopology.UNIFIED_MERGED,
        provenance=FileProvenance(
            vendor="synthetic",
            software_version="1.0",
            sensor_model=None,
            e57_version=(1, 0),
            extensions={},
        ),
        coord_frame=CoordinateFrameSpec(
            local_origin_shift=shift,
            crs_wkt=crs_wkt,
        ),
        total_points=100_000,
        stations=(),
        panoramas=(),
        warnings=(),
        camera_station_centers=(),
    )


def _make_wall(
    wall_id: int,
    p1: tuple[float, float],
    p2: tuple[float, float],
    *,
    thickness_m: float = 0.20,
    thickness_source: str = "twin_face_measured",
    z_bottom_m: float = 0.0,
    z_top_m: float = 2.8,
    is_external: bool = True,
    arc_center_xy: tuple[float, float] | None = None,
    arc_radius_m: float | None = None,
    arc_ccw: bool | None = None,
    fit_rmse_m: float = 0.004,
    mean_entropy: float = 0.12,
) -> WallSegment:
    return WallSegment(
        wall_id=wall_id,
        p1_xy=p1,
        p2_xy=p2,
        thickness_m=thickness_m,
        thickness_source=thickness_source,  # type: ignore[arg-type]
        z_bottom_m=z_bottom_m,
        z_top_m=z_top_m,
        is_external=is_external,
        left_face_offset_m=-0.5 * thickness_m,
        right_face_offset_m=0.5 * thickness_m,
        arc_center_xy=arc_center_xy,
        arc_radius_m=arc_radius_m,
        arc_ccw=arc_ccw,
        source_face_ids=(wall_id,),
        tile_support_frac=0.92,
        fit_rmse_m=fit_rmse_m,
        mean_entropy=mean_entropy,
    )


def _make_room(
    room_id: int,
    name: str,
    pts: list[tuple[float, float]],
    *,
    holes: tuple[np.ndarray, ...] = (),
    z_floor_m: float = 0.0,
    z_ceil_m: float = 2.8,
    wall_ids: tuple[int, ...] = (),
) -> RoomPolygon:
    ext = np.array(pts, dtype=np.float64)
    xs = ext[:, 0]
    ys = ext[:, 1]
    area = abs(0.5 * float(np.sum(xs * np.roll(ys, -1) - np.roll(xs, -1) * ys)))
    for hole in holes:
        hx, hy = hole[:, 0], hole[:, 1]
        area -= abs(0.5 * float(np.sum(hx * np.roll(hy, -1) - np.roll(hx, -1) * hy)))
    perim = float(np.sum(np.hypot(np.diff(xs, append=xs[0]), np.diff(ys, append=ys[0]))))
    return RoomPolygon(
        room_id=room_id,
        name=name,
        exterior_xy=ext,
        holes_xy=holes,
        area_m2=area,
        perimeter_m=perim,
        z_floor_m=z_floor_m,
        z_ceil_m=z_ceil_m,
        bounding_wall_ids=wall_ids,
        seeded_by_cameras=True,
        camera_count=2,
        mean_room_prob=0.95,
    )


def test_t5_u1_lazy_imports_no_eager_heavy_deps() -> None:
    """T5-U1: Importing contracts, cli, and pipeline must not pull in heavy optional deps."""
    code = (
        "import sys; "
        "import laserscanverter.contracts; "
        "import laserscanverter.cli; "
        "import laserscanverter.pipeline; "
        "import laserscanverter.export; "
        "bad = [m for m in ('ifcopenshell', 'torch', 'matplotlib') if m in sys.modules]; "
        "assert not bad, f'Eagerly imported: {bad}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_t5_u2_parity_express_rules_and_roundtrip(tmp_path: Path) -> None:
    """T5-U2: 6 walls, L/T/X junctions, 4 openings, 3 rooms pass 1:1 parity and EXPRESS."""
    pytest.importorskip("ifcopenshell")
    walls = (
        _make_wall(1, (0.0, 0.0), (8.0, 0.0), is_external=True),
        _make_wall(2, (8.0, 0.0), (8.0, 6.0), is_external=True),
        _make_wall(3, (8.0, 6.0), (0.0, 6.0), is_external=True),
        _make_wall(4, (0.0, 6.0), (0.0, 0.0), is_external=True),
        _make_wall(5, (4.0, 0.0), (4.0, 6.0), thickness_m=0.12, is_external=False),
        _make_wall(6, (0.0, 3.0), (8.0, 3.0), thickness_m=0.12, is_external=False),
    )
    junctions = (
        WallJunction(1, 1, "ATEND", 2, "ATSTART", "L", (8.0, 0.0), 90.0, 10, 10),
        WallJunction(2, 2, "ATEND", 3, "ATSTART", "L", (8.0, 6.0), 90.0, 10, 10),
        WallJunction(3, 3, "ATEND", 4, "ATSTART", "L", (0.0, 6.0), 90.0, 10, 10),
        WallJunction(4, 4, "ATEND", 1, "ATSTART", "L", (0.0, 0.0), 90.0, 10, 10),
        WallJunction(5, 5, "ATSTART", 1, "ATPATH", "T", (4.0, 0.0), 90.0, 5, 10),
        WallJunction(6, 5, "ATEND", 3, "ATPATH", "T", (4.0, 6.0), 90.0, 5, 10),
        WallJunction(7, 6, "ATSTART", 4, "ATPATH", "T", (0.0, 3.0), 90.0, 5, 10),
        WallJunction(8, 6, "ATEND", 2, "ATPATH", "T", (8.0, 3.0), 90.0, 5, 10),
        WallJunction(9, 5, "ATPATH", 6, "ATPATH", "X", (4.0, 3.0), 90.0, 5, 5),
    )
    openings = (
        OpeningElement(1, 5, "door", 0.8, 1.7, 0.0, 2.1, 0.92, "density_drop", ()),
        OpeningElement(2, 6, "door", 1.2, 2.1, 0.0, 2.1, 0.88, "jamb_recess", ()),
        OpeningElement(3, 1, "window", 1.0, 2.4, 0.9, 2.2, 0.95, "density_drop", ()),
        OpeningElement(4, 5, "full_opening", 3.8, 5.0, 0.0, 2.4, 0.90, "density_drop", ()),
    )
    rooms = (
        _make_room(
            1, "Living", [(0.0, 0.0), (4.0, 0.0), (4.0, 3.0), (0.0, 3.0)], wall_ids=(1, 4, 5, 6)
        ),
        _make_room(
            2, "Kitchen", [(4.0, 0.0), (8.0, 0.0), (8.0, 3.0), (4.0, 3.0)], wall_ids=(1, 2, 5, 6)
        ),
        _make_room(
            3, "Bedroom", [(0.0, 3.0), (8.0, 3.0), (8.0, 6.0), (0.0, 6.0)], wall_ids=(2, 3, 4, 6)
        ),
    )
    graph = WallTopologyGraph(
        schema_version="1.0",
        level_id=0,
        label="L1",
        local_origin_shift=(0.0, 0.0, 0.0),
        walls=walls,
        junctions=junctions,
        openings=openings,
        rooms=rooms,
        face_candidates=(),
        milp_status=0,
        milp_mip_gap=0.0,
        milp_cell_count=3,
        milp_solve_s=0.05,
        median_wall_rmse_m=0.004,
        warnings=(),
    )
    manifest = _make_manifest()
    ifc_path = export_ifc4_archicad((graph,), manifest, tmp_path / "t5_u2.ifc")
    audit = audit_ifc_export(ifc_path, (graph,), manifest)

    assert audit.schema_valid, f"EXPRESS errors: {audit.express_errors}"
    assert len(audit.express_errors) == 0
    assert audit.brep_fallback_count == 0
    assert audit.missing_qa_pset_count == 0
    assert audit.orphan_filling_count == 0
    assert audit.wall_count_ifc == 6
    assert audit.junction_count_ifc == 9
    assert audit.door_count_ifc == 2
    assert audit.window_count_ifc == 1
    assert audit.opening_count_ifc == 4
    assert audit.space_count_ifc == 3
    assert audit.geometry_roundtrip_valid, f"Geometry errors: {audit.geometry_errors}"
    assert audit.max_wall_axis_err_m <= 1e-3
    assert audit.max_space_area_rel_err <= 0.01


def test_t5_u3_issue_10054_priorities_and_5055_utm_georeference(tmp_path: Path) -> None:
    """T5-U3: Post-solid priorities avoid #10054 and UTM IfcMapConversion round-trips."""
    ifcopenshell = pytest.importorskip("ifcopenshell")
    utm_shift = (543210.0, 4632190.0, 182.0)
    walls = (
        _make_wall(1, (0.0, 0.0), (5.0, 0.0)),
        _make_wall(2, (5.0, 0.0), (5.0, 4.0)),
        _make_wall(3, (5.0, 4.0), (0.0, 4.0)),
        _make_wall(4, (0.0, 4.0), (0.0, 0.0)),
    )
    junctions = (
        WallJunction(1, 1, "ATEND", 2, "ATSTART", "L", (5.0, 0.0), 90.0, 12, 8),
        WallJunction(2, 2, "ATEND", 3, "ATSTART", "L", (5.0, 4.0), 90.0, 8, 12),
        WallJunction(3, 3, "ATEND", 4, "ATSTART", "L", (0.0, 4.0), 90.0, 12, 8),
        WallJunction(4, 4, "ATEND", 1, "ATSTART", "L", (0.0, 0.0), 90.0, 8, 12),
    )
    rooms = (
        _make_room(
            1, "Hall", [(0.0, 0.0), (5.0, 0.0), (5.0, 4.0), (0.0, 4.0)], wall_ids=(1, 2, 3, 4)
        ),
    )
    graph = WallTopologyGraph(
        schema_version="1.0",
        level_id=0,
        label="L1",
        local_origin_shift=utm_shift,
        walls=walls,
        junctions=junctions,
        openings=(),
        rooms=rooms,
        face_candidates=(),
        milp_status=0,
        milp_mip_gap=0.0,
        milp_cell_count=1,
        milp_solve_s=0.01,
        median_wall_rmse_m=0.003,
        warnings=(),
    )
    manifest = _make_manifest(shift=utm_shift, crs_wkt="EPSG:32637")
    ifc_path = export_ifc4_archicad((graph,), manifest, tmp_path / "t5_u3.ifc")
    audit = audit_ifc_export(ifc_path, (graph,), manifest)

    assert audit.schema_valid, f"EXPRESS errors: {audit.express_errors}"
    assert audit.georeference_valid
    assert audit.geometry_roundtrip_valid, f"Geometry errors: {audit.geometry_errors}"

    model = ifcopenshell.open(str(ifc_path))
    rels = model.by_type("IfcRelConnectsPathElements")
    assert len(rels) == 4
    assert all(len(rel.RelatingPriorities) == 1 and len(rel.RelatedPriorities) == 1 for rel in rels)


def test_t5_u4_curved_bay_ccw_and_cw_with_junction_and_sagitta_opening(tmp_path: Path) -> None:
    """T5-U4: CCW and CW curved walls (R=2m bay + CW junction + window) round-trip cleanly."""
    ifcopenshell = pytest.importorskip("ifcopenshell")

    # CCW curved wall: R = 3.5 m, 60 deg bay centered at (0, 0) from 0 deg to 60 deg
    r_ccw = 3.5
    p1_ccw = (r_ccw, 0.0)
    p2_ccw = (r_ccw * math.cos(math.pi / 3.0), r_ccw * math.sin(math.pi / 3.0))

    # CW curved wall: tight R = 2.0 m, 60 deg bay centered at (10, 0) from 60 deg down to 0 deg
    r_cw = 2.0
    cx_cw, cy_cw = 10.0, 0.0
    p1_cw = (cx_cw + r_cw * math.cos(math.pi / 3.0), cy_cw + r_cw * math.sin(math.pi / 3.0))
    p2_cw = (cx_cw + r_cw, cy_cw)
    # Straight wall meeting the CW curved wall at its logical end p2_cw = (12.0, 0.0)
    p_tail = (15.0, 0.0)

    walls = (
        _make_wall(
            1,
            p1_ccw,
            p2_ccw,
            thickness_m=0.20,
            arc_center_xy=(0.0, 0.0),
            arc_radius_m=r_ccw,
            arc_ccw=True,
        ),
        _make_wall(
            2,
            p1_cw,
            p2_cw,
            thickness_m=0.20,
            arc_center_xy=(cx_cw, cy_cw),
            arc_radius_m=r_cw,
            arc_ccw=False,
        ),
        _make_wall(3, p2_cw, p_tail, thickness_m=0.20),
    )
    # Junction connects wall 2's logical ATEND (p2_cw) to wall 3's ATSTART (p2_cw)
    # After CW normalization, wall 2's IFC axis starts at p2_cw, so ATEND must swap to ATSTART!
    junctions = (WallJunction(1, 2, "ATEND", 3, "ATSTART", "L", p2_cw, 90.0, 10, 10),)
    # 1.2 m wide window centered on the tight R=2.0m CW bay (arc length = 2.0 * pi/3 = 2.094 m)
    arc_len_cw = r_cw * (math.pi / 3.0)
    u_mid_cw = 0.5 * arc_len_cw
    openings = (
        OpeningElement(1, 1, "window", 1.2, 2.4, 0.9, 2.2, 0.95, "density_drop", ()),
        OpeningElement(
            2,
            2,
            "window",
            u_mid_cw - 0.6,
            u_mid_cw + 0.6,
            0.9,
            2.2,
            0.95,
            "density_drop",
            (),
        ),
    )
    graph = WallTopologyGraph(
        schema_version="1.0",
        level_id=0,
        label="L1",
        local_origin_shift=(0.0, 0.0, 0.0),
        walls=walls,
        junctions=junctions,
        openings=openings,
        rooms=(),
        face_candidates=(),
        milp_status=0,
        milp_mip_gap=0.0,
        milp_cell_count=0,
        milp_solve_s=0.01,
        median_wall_rmse_m=0.005,
        warnings=(),
    )
    manifest = _make_manifest()
    ifc_path = export_ifc4_archicad((graph,), manifest, tmp_path / "t5_u4.ifc")
    audit = audit_ifc_export(ifc_path, (graph,), manifest)

    assert audit.schema_valid, f"EXPRESS errors: {audit.express_errors}"
    assert audit.curved_wall_count_ifc == 2
    assert audit.brep_fallback_count == 0
    assert audit.geometry_roundtrip_valid, f"Geometry errors: {audit.geometry_errors}"
    assert audit.max_wall_axis_err_m <= 1e-3

    # Verify CW junction swapped to ATSTART and R=2.0m opening compensates inner-face sagitta
    model = ifcopenshell.open(str(ifc_path))
    rel = model.by_type("IfcRelConnectsPathElements")[0]
    assert rel.RelatingConnectionType == "ATSTART"
    assert rel.RelatedConnectionType == "ATSTART"

    # For R=2.0, t=0.20, w=1.20 -> R_in=1.90, sagitta_in = 1.9 - sqrt(1.9^2 - 0.6^2) ~= 0.09722 m
    # Depth = 0.20 + 0.20 + 2 * 0.09722 ~= 0.5944 m
    cw_opening = [op for op in model.by_type("IfcOpeningElement") if op.Name.endswith("_2")][0]
    solid = cw_opening.Representation.Representations[0].Items[0]
    ys = [float(pt.Coordinates[1]) for pt in solid.SweptArea.OuterCurve.Points]
    expected_r_in = 1.9
    expected_sagitta = expected_r_in - math.sqrt(expected_r_in**2 - 0.6**2)
    expected_depth = 0.20 + 0.20 + 2.0 * expected_sagitta
    assert math.isclose(max(ys) - min(ys), expected_depth, abs_tol=1e-4)


def test_t5_u5_duplex_stepped_slabs_stairwell_void_and_rotated_courtyard(tmp_path: Path) -> None:
    """T5-U5: 2-story duplex + 0.18m stepped slab + stairwell void + rotated building QA."""
    pytest.importorskip("ifcopenshell")
    pytest.importorskip("matplotlib")

    # Rotate L1 by 30 deg off-axis to verify exact Shapely slab boundaries (zero raster staircasing)
    theta = math.radians(30.0)
    rot = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]])

    def rpt(x: float, y: float) -> tuple[float, float]:
        vec = rot @ np.array([x, y], dtype=np.float64)
        return (float(vec[0]), float(vec[1]))

    # L1 has two rooms with a +0.18 m floor step (> 0.15 m -> 2 distinct FLOOR slabs)
    l1_walls = (
        _make_wall(1, rpt(0, 0), rpt(6, 0), thickness_source="prior_default", fit_rmse_m=0.018),
        _make_wall(2, rpt(6, 0), rpt(6, 4), mean_entropy=0.52),
        _make_wall(3, rpt(6, 4), rpt(0, 4)),
        _make_wall(4, rpt(0, 4), rpt(0, 0)),
        _make_wall(5, rpt(3, 0), rpt(3, 4), thickness_m=0.12, is_external=False),
    )
    l1_rooms = (
        _make_room(
            1,
            "Cafe",
            [rpt(0, 0), rpt(3, 0), rpt(3, 4), rpt(0, 4)],
            z_floor_m=0.0,
            z_ceil_m=3.0,
            wall_ids=(1, 3, 4, 5),
        ),
        _make_room(
            2,
            "Kitchen",
            [rpt(3, 0), rpt(6, 0), rpt(6, 4), rpt(3, 4)],
            z_floor_m=0.18,
            z_ceil_m=3.0,
            wall_ids=(1, 2, 3, 5),
        ),
    )
    g1 = WallTopologyGraph(
        schema_version="1.0",
        level_id=0,
        label="L1",
        local_origin_shift=(0.0, 0.0, 0.0),
        walls=l1_walls,
        junctions=(),
        openings=(),
        rooms=l1_rooms,
        face_candidates=(),
        milp_status=0,
        milp_mip_gap=0.0,
        milp_cell_count=2,
        milp_solve_s=0.02,
        median_wall_rmse_m=0.008,
        warnings=(),
    )

    # L2 has a stairwell void cut into its FLOOR slab
    l2_walls = (
        _make_wall(10, rpt(0, 0), rpt(6, 0), z_bottom_m=3.25, z_top_m=6.0),
        _make_wall(11, rpt(6, 0), rpt(6, 4), z_bottom_m=3.25, z_top_m=6.0),
        _make_wall(12, rpt(6, 4), rpt(0, 4), z_bottom_m=3.25, z_top_m=6.0),
        _make_wall(13, rpt(0, 4), rpt(0, 0), z_bottom_m=3.25, z_top_m=6.0),
    )
    l2_rooms = (
        _make_room(
            3,
            "UpperHall",
            [rpt(0, 0), rpt(6, 0), rpt(6, 4), rpt(0, 4)],
            z_floor_m=3.25,
            z_ceil_m=6.0,
            wall_ids=(10, 11, 12, 13),
        ),
    )
    g2 = WallTopologyGraph(
        schema_version="1.0",
        level_id=1,
        label="L2",
        local_origin_shift=(0.0, 0.0, 0.0),
        walls=l2_walls,
        junctions=(),
        openings=(),
        rooms=l2_rooms,
        face_candidates=(),
        milp_status=0,
        milp_mip_gap=0.0,
        milp_cell_count=1,
        milp_solve_s=0.02,
        median_wall_rmse_m=0.005,
        warnings=(),
    )
    stair_void = np.array(
        [rpt(1.0, 1.0), rpt(2.5, 1.0), rpt(2.5, 2.5), rpt(1.0, 2.5)], dtype=np.float64
    )
    manifest = _make_manifest()
    ifc_path = export_ifc4_archicad(
        (g1, g2),
        manifest,
        tmp_path / "t5_u5.ifc",
        stair_voids_by_level={1: (stair_void,)},
    )
    audit = audit_ifc_export(ifc_path, (g1, g2), manifest, stair_voids_by_level={1: (stair_void,)})

    assert audit.schema_valid, f"EXPRESS errors: {audit.express_errors}"
    assert audit.stair_void_count_ifc == 1
    assert audit.slab_count_ifc == 4  # 2 stepped L1 FLOOR + 1 L2 FLOOR + 1 L2 ROOF
    assert audit.missing_qa_pset_count == 0
    assert audit.orphan_filling_count == 0
    assert audit.geometry_roundtrip_valid, f"Geometry errors: {audit.geometry_errors}"

    artifact = write_qa_report(
        (g1, g2),
        audit,
        ifc_path,
        tmp_path / "qa_out",
        elapsed_total_s=1.25,
        peak_host_ram_mb=88.5,
        render_plots=True,
        peak_python_alloc_mb=88.5,
        peak_process_rss_mb=210.0,
        peak_gpu_vram_mb=0.0,
        stage_python_alloc_mb=(("tier5_export", 88.5),),
    )
    assert Path(artifact.qa_json_path).is_file()
    assert Path(artifact.qa_markdown_path).is_file()
    assert len(artifact.qa_plot_paths) == 2
    assert all(Path(p).is_file() for p in artifact.qa_plot_paths)
    assert artifact.wall_prior_default_count == 1
    assert artifact.wall_high_entropy_count == 1

    # Verify standalone file-only QA audit matches
    standalone = audit_ifc_file_only(ifc_path)
    assert standalone.schema_valid
    assert standalone.brep_fallback_count == 0
    assert standalone.missing_qa_pset_count == 0

    summary = json.loads(Path(artifact.qa_json_path).read_text(encoding="utf-8"))
    assert summary["peak_python_alloc_mb"] == 88.5
    assert summary["peak_process_rss_mb"] == 210.0


def _make_graph(
    level_id: int,
    label: str,
    walls: tuple[WallSegment, ...],
    junctions: tuple[WallJunction, ...],
    openings: tuple[OpeningElement, ...],
    rooms: tuple[RoomPolygon, ...],
) -> WallTopologyGraph:
    return WallTopologyGraph(
        schema_version="1.0",
        level_id=level_id,
        label=label,
        local_origin_shift=(0.0, 0.0, 0.0),
        walls=walls,
        junctions=junctions,
        openings=openings,
        rooms=rooms,
        face_candidates=(),
        milp_status=0,
        milp_mip_gap=0.0,
        milp_cell_count=max(len(rooms), 1),
        milp_solve_s=0.01,
        median_wall_rmse_m=0.004,
        warnings=(),
    )


def test_t5_u6_completeness_empty_storey_elevation_and_clear_net_area(tmp_path: Path) -> None:
    """Verify clear NetFloorArea (24.00 m2), unified NeedsReview parity, and completeness flags."""
    ifcopenshell = pytest.importorskip("ifcopenshell")
    import ifcopenshell.util.element as util_el

    # 6.00 x 4.00 m clear room enclosed by 0.35 m walls -> 6.35 x 4.35 m centerline (27.6225 m2)
    t_wall = 0.35
    walls = (
        _make_wall(0, (0.0, 0.0), (6.35, 0.0), thickness_m=t_wall),
        _make_wall(1, (6.35, 0.0), (6.35, 4.35), thickness_m=t_wall),
        _make_wall(2, (6.35, 4.35), (0.0, 4.35), thickness_m=t_wall),
        # Low tile_support_frac wall (0.30) must be flagged in BOTH IFC and QA_REPORT.md
        WallSegment(
            wall_id=3,
            p1_xy=(0.0, 4.35),
            p2_xy=(0.0, 0.0),
            thickness_m=t_wall,
            thickness_source="twin_face_measured",
            z_bottom_m=0.0,
            z_top_m=2.8,
            is_external=True,
            left_face_offset_m=-0.5 * t_wall,
            right_face_offset_m=0.5 * t_wall,
            arc_center_xy=None,
            arc_radius_m=None,
            arc_ccw=None,
            source_face_ids=(3,),
            tile_support_frac=0.30,
            fit_rmse_m=0.004,
            mean_entropy=0.10,
        ),
    )
    room = _make_room(
        0,
        "Room_01",
        [(0.0, 0.0), (6.35, 0.0), (6.35, 4.35), (0.0, 4.35)],
        wall_ids=(0, 1, 2, 3),
    )
    g1 = _make_graph(0, "L1", walls, (), (), (room,))
    # Empty L2 storey with z_floor_median_m = 2.701 m and EMPTY_ARRANGEMENT warning
    g2 = WallTopologyGraph(
        schema_version="1.0",
        level_id=1,
        label="L2",
        local_origin_shift=(0.0, 0.0, 0.0),
        walls=(),
        junctions=(),
        openings=(),
        rooms=(),
        face_candidates=(),
        milp_status=0,
        milp_mip_gap=0.0,
        milp_cell_count=0,
        milp_solve_s=0.0,
        median_wall_rmse_m=0.0,
        warnings=("EMPTY_ARRANGEMENT",),
        z_floor_median_m=2.701,
        z_ceil_median_m=5.50,
    )
    manifest = _make_manifest()
    ifc_path = export_ifc4_archicad((g1, g2), manifest, tmp_path / "t5_u6.ifc")
    audit = audit_ifc_export(ifc_path, (g1, g2), manifest)

    assert audit.schema_valid
    assert audit.geometry_roundtrip_valid, f"Geometry errors: {audit.geometry_errors}"
    assert not audit.reconstruction_complete
    assert any("EMPTY_ARRANGEMENT" in msg for msg in audit.reconstruction_issues)

    model = ifcopenshell.open(str(ifc_path))
    storeys = {s.Name: s.Elevation for s in model.by_type("IfcBuildingStorey")}
    assert abs(storeys["L2"] - 2.701) < 1e-4

    spaces = model.by_type("IfcSpace")
    assert len(spaces) == 1
    qto = util_el.get_pset(spaces[0], "Qto_SpaceBaseQuantities")
    assert abs(float(qto["GrossFloorArea"]) - 27.6225) < 1e-3
    assert abs(float(qto["NetFloorArea"]) - 24.0000) < 1e-3

    # Verify IFC NeedsReview count matches QA_REPORT.md Wall QA Flags table
    ifc_flagged = sum(
        1
        for w_el in model.by_type("IfcWall")
        if bool((util_el.get_pset(w_el, "Pset_LaserScanverterQA") or {}).get("NeedsReview"))
    )
    assert ifc_flagged == 1
    art = write_qa_report(
        (g1, g2),
        audit,
        ifc_path,
        tmp_path / "qa",
        elapsed_total_s=0.5,
        peak_host_ram_mb=10.0,
    )
    summary = json.loads(Path(art.qa_json_path).read_text(encoding="utf-8"))
    assert summary["walls"]["needs_review_count"] == ifc_flagged
    assert summary["validation"]["reconstruction_complete"] is False
    md = Path(art.qa_markdown_path).read_text(encoding="utf-8")
    assert "| L1 | 3 | twin_face_measured | False |" in md


def test_t5_u7_duplex_alignment_overlap_and_corner_retrim() -> None:
    """Distant parallel L1 wall moves nothing; overlapping wall re-trims corners and rooms."""
    from laserscanverter.geometry.cellplan_milp import align_duplex_perimeter_walls

    # L1 wall 80 m away along X (no longitudinal overlap) must NOT pull L2 wall
    w1_far = _make_wall(0, (80.0, 0.05), (86.0, 0.05))
    g1_far = _make_graph(0, "L1", (w1_far,), (), (), ())
    l2_walls = (
        _make_wall(0, (0.0, 0.0), (5.0, 0.0)),
        _make_wall(1, (5.0, 0.0), (5.0, 4.0)),
        _make_wall(2, (5.0, 4.0), (0.0, 4.0)),
        _make_wall(3, (0.0, 4.0), (0.0, 0.0)),
    )
    l2_room = _make_room(0, "R1", [(0.0, 0.0), (5.0, 0.0), (5.0, 4.0), (0.0, 4.0)])
    g2 = _make_graph(1, "L2", l2_walls, (), (), (l2_room,))
    unchanged = align_duplex_perimeter_walls(g1_far, g2)
    assert unchanged.walls[0].p1_xy == (0.0, 0.0)

    # Overlapping L1 wall shifted +0.05 m in Y must shift w0 AND re-trim w1/w3 corners + room
    w1_near = _make_wall(0, (0.0, 0.05), (5.0, 0.05))
    g1_near = _make_graph(0, "L1", (w1_near,), (), (), ())
    aligned = align_duplex_perimeter_walls(g1_near, g2)
    assert abs(aligned.walls[0].p1_xy[1] - 0.05) < 1e-6
    assert abs(aligned.walls[1].p1_xy[1] - 0.05) < 1e-6
    assert abs(aligned.walls[3].p2_xy[1] - 0.05) < 1e-6
    assert abs(aligned.rooms[0].area_m2 - (5.0 * 3.95)) < 1e-3


def test_t5_u8_acceptance_gate_and_narrow_recess_net_area_parity(tmp_path: Path) -> None:
    """Verify acceptance gate rejects empty output and IFC/JSON NetFloorArea match on recesses."""
    ifcopenshell = pytest.importorskip("ifcopenshell")
    import ifcopenshell.util.element as util_el

    from laserscanverter.contracts import is_export_accepted

    # Room with a narrow 0.15 m jog (smaller than wall thickness 0.35 m) that triggers fallback clip
    t_w = 0.35
    ring = [
        (0.0, 0.0),
        (6.0, 0.0),
        (6.0, 2.0),
        (5.85, 2.0),
        (5.85, 4.0),
        (0.0, 4.0),
    ]
    walls = tuple(
        _make_wall(i, ring[i], ring[(i + 1) % len(ring)], thickness_m=t_w) for i in range(len(ring))
    )
    room = _make_room(0, "RecessRoom", ring, wall_ids=tuple(range(len(ring))))
    g1 = _make_graph(0, "L1", walls, (), (), (room,))
    manifest = _make_manifest()
    ifc_path = export_ifc4_archicad((g1,), manifest, tmp_path / "recess.ifc")
    audit = audit_ifc_export(ifc_path, (g1,), manifest)
    assert is_export_accepted(audit)

    art = write_qa_report(
        (g1,),
        audit,
        ifc_path,
        tmp_path / "qa_recess",
        elapsed_total_s=0.2,
        peak_host_ram_mb=10.0,
    )
    summary = json.loads(Path(art.qa_json_path).read_text(encoding="utf-8"))
    model = ifcopenshell.open(str(ifc_path))
    qto = util_el.get_pset(model.by_type("IfcSpace")[0], "Qto_SpaceBaseQuantities")
    ifc_net = float(qto["NetFloorArea"])
    ifc_gross = float(qto["GrossFloorArea"])
    assert ifc_net < ifc_gross - 1.5  # Actually clipped against walls, not gross fallback
    assert abs(summary["rooms"]["total_net_area_m2"] - ifc_net) < 0.01
    assert abs(summary["rooms"]["items"][0]["net_area_m2"] - ifc_net) < 0.01

    # Empty storey must be rejected by is_export_accepted
    g_empty = _make_graph(0, "L1", (), (), (), ())
    ifc_empty = export_ifc4_archicad((g_empty,), manifest, tmp_path / "empty.ifc")
    audit_empty = audit_ifc_export(ifc_empty, (g_empty,), manifest)
    assert audit_empty.schema_valid
    assert not audit_empty.reconstruction_complete
    assert not is_export_accepted(audit_empty)


def test_t5_u9_cross_storey_wall_conflict_resolution() -> None:
    """Clamp overlapping L1 wall to L2 z_bottom while preserving non-overlapping atrium wall."""
    from laserscanverter.geometry.cellplan_milp import resolve_cross_storey_wall_conflicts

    w_lo_clash = _make_wall(
        6, (3.5, -4.0), (6.0, -4.0), thickness_m=0.36, z_bottom_m=-1.96, z_top_m=4.55
    )
    w_lo_subfloor = _make_wall(
        21, (0.99, -2.63), (0.99, -1.63), thickness_m=0.12, z_bottom_m=-1.81, z_top_m=1.73
    )
    w_lo_atrium = _make_wall(
        9, (12.0, 0.0), (12.0, 4.0), thickness_m=0.30, z_bottom_m=-1.96, z_top_m=4.55
    )
    w_hi = _make_wall(12, (3.5, -4.0), (6.9, -4.0), thickness_m=0.12, z_bottom_m=1.83, z_top_m=4.54)
    w_hi_low = _make_wall(
        34, (0.88, -1.06), (0.88, -2.64), thickness_m=0.35, z_bottom_m=1.55, z_top_m=4.31
    )
    from dataclasses import replace

    g1 = _make_graph(0, "L1", (w_lo_clash, w_lo_subfloor, w_lo_atrium), (), (), ())
    g2 = replace(_make_graph(1, "L2", (w_hi, w_hi_low), (), (), ()), z_floor_median_m=1.83)
    resolved = resolve_cross_storey_wall_conflicts(g1, g2)
    assert abs(resolved.walls[0].z_top_m - 1.83) < 1e-4
    assert abs(resolved.walls[1].z_top_m - 1.55) < 1e-4
    assert abs(resolved.walls[2].z_top_m - 4.55) < 1e-4


def test_t5_u10_cross_storey_exact_crossing_span_split_and_void_preservation() -> None:
    """Verify perpendicular crossing, partial-span splitting, and upper-room void preservation."""
    from dataclasses import replace

    from laserscanverter.geometry.cellplan_milp import resolve_cross_storey_wall_conflicts

    # Case 1: Perpendicular upper wall crossing between 9-point probes (at x=0.5 m on an 8 m wall).
    w_lo = _make_wall(0, (0.0, 0.0), (8.0, 0.0), thickness_m=0.20, z_bottom_m=0.0, z_top_m=5.0)
    w_hi_cross = _make_wall(
        1, (0.5, -1.0), (0.5, 1.0), thickness_m=0.20, z_bottom_m=3.0, z_top_m=5.5
    )
    res_cross = resolve_cross_storey_wall_conflicts(
        _make_graph(0, "L1", (w_lo,), (), (), ()),
        replace(_make_graph(1, "L2", (w_hi_cross,), (), (), ()), z_floor_median_m=3.0),
    )
    assert any(abs(w.z_top_m - 3.0) < 1e-3 for w in res_cross.walls)
    assert any(abs(w.z_top_m - 5.0) < 1e-3 for w in res_cross.walls)

    # Case 2: Upper wall covers only the first 2 m -> split into capped ~2 m + intact ~6 m at 5 m.
    w_hi_2m = _make_wall(2, (0.0, 0.0), (2.0, 0.0), thickness_m=0.20, z_bottom_m=3.0, z_top_m=5.5)
    res_split = resolve_cross_storey_wall_conflicts(
        _make_graph(0, "L1", (w_lo,), (), (), ()),
        replace(_make_graph(1, "L2", (w_hi_2m,), (), (), ()), z_floor_median_m=3.0),
    )
    assert len(res_split.walls) == 2
    capped = [w for w in res_split.walls if abs(w.z_top_m - 3.0) < 1e-3]
    intact = [w for w in res_split.walls if abs(w.z_top_m - 5.0) < 1e-3]
    assert len(capped) == 1 and len(intact) == 1
    intact_len = math.hypot(
        intact[0].p2_xy[0] - intact[0].p1_xy[0], intact[0].p2_xy[1] - intact[0].p1_xy[1]
    )
    assert 5.7 <= intact_len <= 6.1

    # Case 3: Lower wall lies inside an upper room void (hole) -> preserved at 5 m.
    ext = np.array([[-2.0, -3.0], [10.0, -3.0], [10.0, 3.0], [-2.0, 3.0]], dtype=np.float64)
    hole = np.array([[-1.0, 1.0], [9.0, 1.0], [9.0, -1.0], [-1.0, -1.0]], dtype=np.float64)
    room_with_void = RoomPolygon(
        room_id=0,
        name="Room_Void",
        exterior_xy=ext,
        holes_xy=(hole,),
        area_m2=52.0,
        perimeter_m=36.0,
        z_floor_m=3.0,
        z_ceil_m=5.5,
        bounding_wall_ids=(),
        seeded_by_cameras=False,
        camera_count=0,
        mean_room_prob=0.95,
    )
    res_void = resolve_cross_storey_wall_conflicts(
        _make_graph(0, "L1", (w_lo,), (), (), ()),
        replace(_make_graph(1, "L2", (), (), (), (room_with_void,)), z_floor_median_m=3.0),
    )
    assert len(res_void.walls) == 1
    assert abs(res_void.walls[0].z_top_m - 5.0) < 1e-4


def test_t5_u11_opening_all_wall_clearance_trim_and_block_rejection() -> None:
    """Blocked openings are rejected and edge-obstructed openings are trimmed to clear width."""
    from laserscanverter.geometry.openings_uz import (
        OpeningConfig,
        audit_opening_clearances,
        filter_openings_against_walls,
    )

    # Host wall along x in [0, 3.0], y=0, thickness 0.20 m.
    host = _make_wall(0, (0.0, 0.0), (3.0, 0.0), thickness_m=0.20, z_bottom_m=0.0, z_top_m=2.8)
    # Cross wall fully blocking [0.2, 0.66] (0 mm clear strip).
    blocker = _make_wall(
        1, (0.43, -0.5), (0.43, 0.5), thickness_m=0.50, z_bottom_m=0.0, z_top_m=2.8
    )
    # Side wall clipping the right 0.18 m of opening [1.50, 2.26] -> leaves ~0.58 m clear.
    clipper = _make_wall(
        2, (2.20, -0.5), (2.20, 0.5), thickness_m=0.24, z_bottom_m=0.0, z_top_m=2.8
    )

    op_blocked = OpeningElement(0, 0, "full_opening", 0.20, 0.66, 0.0, 2.5, 0.7, "jamb_recess", ())
    op_clipped = OpeningElement(1, 0, "door", 1.50, 2.26, 0.0, 2.1, 0.8, "jamb_recess", ())
    walls = (host, blocker, clipper)

    rejected: list[dict[str, object]] = []
    kept = filter_openings_against_walls(
        (op_blocked, op_clipped), walls, config=OpeningConfig(), rejected_out=rejected
    )
    assert len(kept) == 1
    assert kept[0].kind == "door"
    assert 0.50 <= (kept[0].u_end_m - kept[0].u_start_m) <= 0.60
    assert any(r["reason"] == "obstructed_by_adjacent_wall" for r in rejected)
    audit = audit_opening_clearances(kept, walls)
    assert len(audit) == 1
    assert float(audit[0]["occupied_frac"]) <= 0.05


def test_t5_u12_room_wall_solid_check_and_stepped_slab_single_assignment(tmp_path: Path) -> None:
    """Inset rooms overlapping wall solids trigger subtraction; stepped slabs never overlap."""
    from laserscanverter.export.ifc4_archicad import (
        _clip_slab_against_claimed,
        _room_wall_overlap_area,
        compute_clear_room_geometry,
    )

    # Room [0,4]x[0,4] with an interior stub wall protruding into the room at x=2, y in [0, 1.5].
    ring = np.array([[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0]], dtype=np.float64)
    w_stub = _make_wall(10, (2.0, 0.0), (2.0, 1.5), thickness_m=0.24)
    room = RoomPolygon(0, "Room_Stub", ring, (), 16.0, 16.0, 0.0, 2.8, (10,), False, 0, 0.95)
    clear_ext, clear_holes, net_area, _ = compute_clear_room_geometry(room, (w_stub,))
    assert _room_wall_overlap_area(clear_ext, clear_holes, (w_stub,)) <= 1e-4
    assert net_area < 16.0 - 0.30

    # Two stepped slab footprints sharing a 0.30 m strip along x=4.0 -> zero shared overlap.
    s1 = np.array([[0.0, 0.0], [4.15, 0.0], [4.15, 4.0], [0.0, 4.0]], dtype=np.float64)
    s2 = np.array([[3.85, 0.0], [8.0, 0.0], [8.0, 4.0], [3.85, 4.0]], dtype=np.float64)
    out1, claimed = _clip_slab_against_claimed(s1, (), [])
    out2, claimed = _clip_slab_against_claimed(s2, (), claimed)
    assert len(out1) == 1 and len(out2) == 1
    from shapely.geometry import Polygon

    p1 = Polygon(out1[0][0].tolist())
    p2 = Polygon(out2[0][0].tolist())
    assert p1.intersection(p2).area <= 1e-6


def test_t5_u13_negative_controls_finite_cap_window_and_room_accessibility(tmp_path: Path) -> None:
    """Verify negative controls fail acceptance, finite-cap keeps joint window, and room access."""
    from laserscanverter.contracts import is_export_accepted
    from laserscanverter.export.ifc4_archicad import export_ifc4_archicad
    from laserscanverter.export.qa_report import audit_ifc_export, audit_room_accessibility
    from laserscanverter.geometry.openings_uz import (
        OpeningConfig,
        audit_opening_clearances,
        filter_openings_against_walls,
    )

    # 1. Exact joint-adjacent 650 mm window control (350 mm neighbor ends 20 mm before window).
    points = [(0.0, 0.0), (1.0, 0.0), (4.0, 0.0), (4.0, 3.0), (0.0, 3.0)]
    walls = tuple(
        _make_wall(i, a, b, thickness_m=0.35 if i == 0 else 0.20)
        for i, (a, b) in enumerate(zip(points, points[1:] + points[:1], strict=True))
    )
    room = _make_room(0, "Control", points, wall_ids=tuple(range(5)))
    target = OpeningElement(0, 1, "window", 0.02, 0.67, 0.8, 2.1, 0.9, "jamb_recess", ())

    kept = filter_openings_against_walls((target,), walls, config=OpeningConfig())
    assert len(kept) == 1
    assert abs((kept[0].u_end_m - kept[0].u_start_m) - 0.65) < 1e-6
    audit_clr = audit_opening_clearances(kept, walls)
    assert audit_clr[0]["clearance_check_available"] is True
    assert float(audit_clr[0]["occupied_frac"]) == 0.0

    # 2. Negative controls: missing window and missing space must FAIL audit & is_export_accepted.
    manifest = _make_manifest()
    expected = _make_graph(0, "L1", walls, (), (target,), (room,))

    full_path = export_ifc4_archicad((expected,), manifest, tmp_path / "control_full.ifc")
    full_audit = audit_ifc_export(full_path, (expected,), manifest)
    assert is_export_accepted(full_audit) is True

    miss_win_graph = _make_graph(0, "L1", walls, (), (), (room,))
    miss_win_path = export_ifc4_archicad((miss_win_graph,), manifest, tmp_path / "missing_win.ifc")
    miss_win_audit = audit_ifc_export(miss_win_path, (expected,), manifest)
    assert miss_win_audit.geometry_roundtrip_valid is False
    assert is_export_accepted(miss_win_audit) is False

    miss_sp_graph = _make_graph(0, "L1", walls, (), (target,), ())
    miss_sp_path = export_ifc4_archicad((miss_sp_graph,), manifest, tmp_path / "missing_space.ifc")
    miss_sp_audit = audit_ifc_export(miss_sp_path, (expected,), manifest)
    assert miss_sp_audit.geometry_roundtrip_valid is False
    assert is_export_accepted(miss_sp_audit) is False

    # 3. Room accessibility audit catches isolated rooms when passage door is absent.
    w_div = _make_wall(10, (2.0, 0.0), (2.0, 3.0), thickness_m=0.12, is_external=False)
    r_left = _make_room(0, "Left", [(0.0, 0.0), (2.0, 0.0), (2.0, 3.0), (0.0, 3.0)], wall_ids=(10,))
    r_right = _make_room(
        1, "Right", [(2.0, 0.0), (4.0, 0.0), (4.0, 3.0), (2.0, 3.0)], wall_ids=(10,)
    )
    door_mid = OpeningElement(0, 10, "door", 1.0, 1.9, 0.0, 2.1, 0.9, "density_drop", ())
    acc_conn = audit_room_accessibility(
        (_make_graph(0, "L1", (w_div,), (), (door_mid,), (r_left, r_right)),)
    )
    assert acc_conn["isolated_room_count"] == 0
    assert acc_conn["levels"][0]["connected_component_count"] == 1
    acc_iso = audit_room_accessibility((_make_graph(0, "L1", (w_div,), (), (), (r_left, r_right)),))
    assert acc_iso["isolated_room_count"] == 2
    assert acc_iso["levels"][0]["connected_component_count"] == 2


def test_t5_u14_shifted_controls_slab_clearance_access_and_sliver_strip(tmp_path: Path) -> None:
    """Verify shifted placement controls fail audit, roof clears tall windows, opposite-side
    access rejects behind-wall rooms, opening QA flags defaults, and narrow strips are pruned.
    """
    ifcopenshell = pytest.importorskip("ifcopenshell")
    import ifcopenshell.util.element as util_el

    from laserscanverter.contracts import is_export_accepted
    from laserscanverter.export.qa_report import (
        audit_fitting_slab_clearances,
        audit_room_accessibility,
    )
    from laserscanverter.geometry.cellplan_milp import (
        ArrangementCell,
        AtomicEdge,
        CellPlanConfig,
        PlanarArrangement,
        _cleanup_sliver_components,
    )

    # 1. Build a room with a tall window (head 2.85 m > room z_ceil 2.70 m) to verify RoofSlab
    # clearance and opening QA assumption metadata.
    ring = [(0.0, 0.0), (4.0, 0.0), (4.0, 3.0), (0.0, 3.0)]
    walls = tuple(
        _make_wall(i, ring[i], ring[(i + 1) % 4], thickness_m=0.20, z_top_m=3.0) for i in range(4)
    )
    room = _make_room(0, "Main", ring, wall_ids=(0, 1, 2, 3), z_ceil_m=2.70)
    tall_win = OpeningElement(0, 0, "window", 1.0, 2.2, 0.90, 2.85, 0.9, "jamb_recess", ())
    expected = _make_graph(0, "L1", walls, (), (tall_win,), (room,))
    manifest = _make_manifest()

    base_ifc = export_ifc4_archicad((expected,), manifest, tmp_path / "base.ifc")
    base_audit = audit_ifc_export(base_ifc, (expected,), manifest)
    assert is_export_accepted(base_audit), f"Base errors: {base_audit.geometry_errors}"
    assert audit_fitting_slab_clearances(base_ifc) == []

    # Verify opening QA Pset explicitly marks assumed default swing/panel type.
    model = ifcopenshell.open(str(base_ifc))
    wins = model.by_type("IfcWindow")
    assert len(wins) == 1
    qa_pset = util_el.get_pset(wins[0], "Pset_LaserScanverterQA") or {}
    assert qa_pset.get("SwingOrPanelAssumed") is True
    assert qa_pset.get("AssumedDefaultType") == "SINGLE_PANEL"
    assert qa_pset.get("NeedsReview") is False

    # 2. Synthetic +500 mm placement-shift negative controls must all FAIL audit_ifc_export.
    for tag, entity_type in (
        ("opening_shifted", "IfcOpeningElement"),
        ("window_shifted", "IfcWindow"),
        ("space_shifted", "IfcSpace"),
    ):
        m = ifcopenshell.open(str(base_ifc))
        target_el = m.by_type(entity_type)[0]
        loc = target_el.ObjectPlacement.RelativePlacement.Location
        coords = list(loc.Coordinates)
        coords[0] = float(coords[0]) + 0.50
        loc.Coordinates = tuple(coords)
        shifted_path = tmp_path / f"{tag}.ifc"
        m.write(str(shifted_path))
        shifted_audit = audit_ifc_export(shifted_path, (expected,), manifest)
        assert shifted_audit.geometry_roundtrip_valid is False, f"{tag} should fail roundtrip"
        assert is_export_accepted(shifted_audit) is False, f"{tag} should fail acceptance"

    # 3. Opposite-side room accessibility: a 3rd room behind a wall near a doorway corner
    # must NOT be falsely connected by midpoint proximity.
    w_div = _make_wall(0, (2.0, 0.0), (2.0, 3.0), thickness_m=0.12, is_external=False)
    w_top = _make_wall(1, (0.0, 3.0), (4.0, 3.0), thickness_m=0.12, is_external=False)
    r_left = _make_room(
        0, "Left", [(0.0, 0.0), (2.0, 0.0), (2.0, 3.0), (0.0, 3.0)], wall_ids=(0, 1)
    )
    r_right = _make_room(
        1, "Right", [(2.0, 0.0), (4.0, 0.0), (4.0, 3.0), (2.0, 3.0)], wall_ids=(0, 1)
    )
    r_behind = _make_room(
        2, "Behind", [(0.0, 3.0), (4.0, 3.0), (4.0, 6.0), (0.0, 6.0)], wall_ids=(1,)
    )
    # Door near the top end of w_div (y in [2.1, 2.95]): within 0.5 m of r_behind, but across w_div!
    corner_door = OpeningElement(0, 0, "door", 2.1, 2.95, 0.0, 2.1, 0.9, "density_drop", ())
    acc = audit_room_accessibility(
        (_make_graph(0, "L1", (w_div, w_top), (), (corner_door,), (r_left, r_right, r_behind)),)
    )
    assert acc["isolated_room_count"] == 1
    assert acc["levels"][0]["isolated_rooms"] == ["Behind"]

    # 4. Narrow-strip sliver pruning: a 6.0 m x 0.20 m wall-core strip (1.20 m2 > 0.95 m2 gross
    # area, 200 mm inscribed diameter < 350 mm) must be pruned by _cleanup_sliver_components.
    strip_pts = np.array([[0.0, 0.0], [6.0, 0.0], [6.0, 0.20], [0.0, 0.20]], dtype=np.float64)
    room_pts = np.array([[0.0, 0.20], [6.0, 0.20], [6.0, 4.20], [0.0, 4.20]], dtype=np.float64)
    c_strip = ArrangementCell(0, (0, 1, 2, 3), strip_pts, 1.20, (3.0, 0.10), (0,), False)
    c_room = ArrangementCell(1, (3, 2, 4, 5), room_pts, 24.0, (3.0, 2.20), (0,), False)
    e_shared = AtomicEdge(0, 3, 2, (0.0, 0.20), (6.0, 0.20), 6.0, frozenset({0}), None, 0, 1)
    arr = PlanarArrangement(
        vertices_xy=np.array(
            [[0.0, 0.0], [6.0, 0.0], [6.0, 0.20], [0.0, 0.20], [6.0, 4.20], [0.0, 4.20]],
            dtype=np.float64,
        ),
        edges=(e_shared,),
        cells=(c_strip, c_room),
        sliver_count=0,
    )
    from types import SimpleNamespace

    cells_on, _ = _cleanup_sliver_components(
        arr,
        np.array([True, True], dtype=np.bool_),
        np.array([True], dtype=np.bool_),
        np.array([0.90], dtype=np.float64),
        SimpleNamespace(camera_origins_xy=np.empty((0, 2), dtype=np.float64)),  # type: ignore[arg-type]
        CellPlanConfig(),
    )
    assert bool(cells_on[0]) is False
    assert bool(cells_on[1]) is True
