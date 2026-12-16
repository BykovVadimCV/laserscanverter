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
    fit_rmse_m: float | None = 0.004,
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
    from ifcopenshell.util.element import get_pset

    assert [
        get_pset(w, "Pset_LaserScanverterQA", "ThicknessUncertainty_mm")
        for w in model.by_type("IfcWall")
    ] == [5.0] * 4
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


def test_offset_wall_and_door_share_material_center(tmp_path):
    from dataclasses import replace

    ifc = pytest.importorskip("ifcopenshell")
    from laserscanverter.export.ifc4_archicad import _wall_footprint_coords

    w = replace(
        _make_wall(0, (0.0, 0.0), (3.0, 0.0), is_external=False),
        left_face_offset_m=0.16,
        right_face_offset_m=-0.04,
    )
    assert _wall_footprint_coords(w)[:, 1] == pytest.approx([-0.04, -0.04, 0.16, 0.16])
    door = OpeningElement(0, 0, "door", 1.0, 2.0, 0.0, 2.1, 0.9, "density_drop", ())
    graph = WallTopologyGraph(
        "1.0", 0, "L1", (0.0, 0.0, 0.0), (w,), (), (door,), (), (), 0, 0.0, 1, 0.0, 0.004, ()
    )
    path = export_ifc4_archicad((graph,), _make_manifest(), tmp_path / "offset.ifc")
    model = ifc.open(str(path))
    wall = model.by_type("IfcWall")[0]
    body = next(
        r for r in wall.Representation.Representations if r.RepresentationIdentifier == "Body"
    )
    solid = body.Items[0]
    y0 = solid.Position.Location.Coordinates[1]
    ys = [y0 + p[1] for p in solid.SweptArea.OuterCurve.Points.CoordList]
    assert (min(ys), max(ys)) == pytest.approx((-0.04, 0.16))
    assert model.by_type("IfcMaterialLayerSetUsage")[0].OffsetFromReferenceLine == pytest.approx(
        -0.04
    )
    opening = model.by_type("IfcOpeningElement")[0]
    assert opening.ObjectPlacement.RelativePlacement.Location.Coordinates[1] == pytest.approx(0.06)


def test_facade_window_depth_and_fixed_room_side(tmp_path):
    from dataclasses import replace

    from laserscanverter.contracts import WallFaceCandidate
    from laserscanverter.geometry.openings_uz import reconcile_facade_windows

    ifc = pytest.importorskip("ifcopenshell")
    w = replace(_make_wall(0, (0.0, 0.0), (4.0, 0.0), thickness_m=0.08), source_face_ids=(0, 1))
    faces = tuple(
        WallFaceCandidate(
            i,
            (0.0, y),
            (4.0, y),
            (0.0, 1.0),
            0.0,
            2.8,
            100,
            0.01,
            s,
            "adaptive_relative",
            0.8,
            1 - i,
        )
        for i, (y, s) in enumerate(((0.04, 0.9), (-0.04, 0.23)))
    )
    ops = tuple(
        OpeningElement(
            i, 0, "window", x, x + 1.0, 0.8, 2.2, 0.95, "density_drop", (), pane_offset_m=d
        )
        for i, (x, d) in enumerate(((0.5, -0.2), (2.0, -0.29)))
    )
    graph = WallTopologyGraph(
        "1.0", 0, "L1", (0.0, 0.0, 0.0), (w,), (), ops, (), faces, 0, 0.0, 1, 0.0, 0.004, ()
    )
    result = reconcile_facade_windows(graph)
    host = result.walls[0]
    assert host.thickness_source == "prior_default" and host.needs_review
    assert host.left_face_offset_m == pytest.approx(0.04)
    assert host.right_face_offset_m == pytest.approx(-0.34)
    assert host.p1_xy == w.p1_xy
    single = reconcile_facade_windows(replace(graph, openings=ops[:1]))
    assert single.walls[0].thickness_m == 0.08 and single.openings[0].needs_review
    interior = reconcile_facade_windows(
        replace(graph, walls=(replace(w, is_external=False),), openings=())
    )
    assert interior.walls[0].thickness_source == "twin_face_measured"
    model = ifc.open(
        str(export_ifc4_archicad((result,), _make_manifest(), tmp_path / "facade.ifc"))
    )
    for window, op in zip(model.by_type("IfcWindow"), ops, strict=True):
        y = window.ObjectPlacement.RelativePlacement.Location.Coordinates[1]
        rep = next(
            r for r in window.Representation.Representations if r.RepresentationIdentifier == "Body"
        )
        glass = next(item for item in rep.Items if item.Depth == pytest.approx(0.01))
        center = glass.Position.Location.Coordinates[1] + glass.Depth / 2
        assert host.body_offset_m + y + center == pytest.approx(op.pane_offset_m)
