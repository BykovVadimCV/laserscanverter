from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import pytest

from laserscanverter.cli import main as cli_main
from laserscanverter.contracts import PipelineConfig
from laserscanverter.pipeline import run_pipeline

REAL_E57_DIR = os.environ.get("LASERSCANVERTER_REAL_E57_DIR")
BEST_WALL_PT = os.environ.get("LASERSCANVERTER_BEST_WALL_PT")
REAL_SKIP_REASON = (
    "Set LASERSCANVERTER_REAL_E57_DIR and LASERSCANVERTER_BEST_WALL_PT to run real-scan T5-R tests"
)


def _real_paths(filename: str) -> tuple[Path, Path]:
    assert REAL_E57_DIR is not None and BEST_WALL_PT is not None
    return Path(REAL_E57_DIR) / filename, Path(BEST_WALL_PT)


def _write_synthetic_checkpoint(path: Path) -> Path:
    torch = pytest.importorskip("torch")
    from laserscanverter.perception.model_registry import build_plannet_resnet34

    model = build_plannet_resnet34(in_channels=8)
    torch.save(model.state_dict(), path)
    return path


def _build_synthetic_e57(path: Path) -> Path:
    """Create a valid minimal synthetic room E57 using the shared conftest helper."""
    from conftest import SyntheticField, SyntheticScan, write_synthetic_e57

    rng = np.random.default_rng(42)
    pts_list: list[np.ndarray] = []

    # Floor (z=0.0) and ceiling (z=2.8) for a 5m x 4m room
    xy_fc = rng.uniform([0.0, 0.0], [5.0, 4.0], size=(4000, 2))
    pts_list.append(np.column_stack([xy_fc, np.zeros(4000)]))
    pts_list.append(np.column_stack([xy_fc, np.full(4000, 2.8)]))

    # Four vertical walls
    for coord, fixed, axis in (
        ((0.0, 5.0), 0.0, 1),
        ((0.0, 5.0), 4.0, 1),
        ((0.0, 4.0), 0.0, 0),
        ((0.0, 4.0), 5.0, 0),
    ):
        u = rng.uniform(coord[0], coord[1], size=2000)
        z = rng.uniform(0.0, 2.8, size=2000)
        w = np.full(2000, fixed)
        pts_list.append(np.column_stack([w, u, z]) if axis == 0 else np.column_stack([u, w, z]))

    xyz = np.vstack(pts_list).astype(np.float64)
    fields = [
        SyntheticField("cartesianX", "Float", xyz[:, 0], double=False),
        SyntheticField("cartesianY", "Float", xyz[:, 1], double=False),
        SyntheticField("cartesianZ", "Float", xyz[:, 2], double=False),
    ]
    write_synthetic_e57(path, scans=[SyntheticScan(fields=fields)])
    return path


def _room_graph():
    from test_export import _make_room, _make_wall

    from laserscanverter.contracts import WallTopologyGraph

    corners = [(0.0, 0.0), (5.0, 0.0), (5.0, 4.0), (0.0, 4.0)]
    graph = WallTopologyGraph(
        schema_version="1.0",
        level_id=0,
        label="L1",
        local_origin_shift=(0.0, 0.0, 0.0),
        walls=tuple(_make_wall(i, p, corners[(i + 1) % 4]) for i, p in enumerate(corners)),
        junctions=(),
        openings=(),
        rooms=(_make_room(0, "Room", corners, wall_ids=(0, 1, 2, 3)),),
        face_candidates=(),
        milp_status=0,
        milp_mip_gap=0.0,
        milp_cell_count=1,
        milp_solve_s=0.0,
        median_wall_rmse_m=0.004,
        warnings=(),
    )
    return graph


def test_t5_u6_cli_inspect_convert_qa_and_brep_detection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """T5-U6: CLI inspect (<50ms), convert (--debug-dir on/off), and qa catching injected BREP."""
    ifcopenshell = pytest.importorskip("ifcopenshell")
    pytest.importorskip("torch")
    pytest.importorskip("matplotlib")

    e57_path = _build_synthetic_e57(tmp_path / "mini_room.e57")
    ckpt_path = _write_synthetic_checkpoint(tmp_path / "synth_plannet.pt")

    # 1. inspect subcommand (< 50 ms target)
    t0 = time.perf_counter()
    rc_inspect = cli_main(["inspect", str(e57_path), "--verify-crc", "none", "--json"])
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert rc_inspect == 0
    assert elapsed_ms < 250.0  # generous CI headroom; typical < 10 ms

    # The random checkpoint exercises inference but offers no usable room guarantee.
    # Supply known geometry at the solver boundary for the CLI export contract.
    graph = _room_graph()
    monkeypatch.setattr("laserscanverter.pipeline.solve_cellplan_milp", lambda *a, **kw: graph)

    # 2. convert without --debug-dir
    out_default = tmp_path / "out_default"
    rc_conv = cli_main(
        [
            "convert",
            str(e57_path),
            "--checkpoint",
            str(ckpt_path),
            "--out-dir",
            str(out_default),
            "--device",
            "cpu",
            "--chunk-size",
            "10000",
            "--verify-crc",
            "none",
        ]
    )
    assert rc_conv == 0
    ifc_path = out_default / "mini_room.ifc"
    assert ifc_path.is_file()
    assert len(ifcopenshell.open(str(ifc_path)).by_type("IfcWall")) == 4
    assert (out_default / "qa_summary.json").is_file()
    assert (out_default / "QA_REPORT.md").is_file()
    assert not (out_default / "manifest.json").exists()

    # 3. convert with --debug-dir
    out_dbg_run = tmp_path / "out_dbg_run"
    dbg_dir = tmp_path / "debug_artifacts"
    rc_dbg = cli_main(
        [
            "convert",
            str(e57_path),
            "--checkpoint",
            str(ckpt_path),
            "--out-dir",
            str(out_dbg_run),
            "--device",
            "cpu",
            "--chunk-size",
            "10000",
            "--verify-crc",
            "none",
            "--debug-dir",
            str(dbg_dir),
        ]
    )
    assert rc_dbg == 0
    assert (dbg_dir / "manifest.json").is_file()
    assert (dbg_dir / "reflection_report.json").is_file()
    assert (dbg_dir / "level_0_topology.json").is_file()
    import json

    with np.load(dbg_dir / "level_0_envelope.npz") as env:
        for surface in ("floor", "ceil"):
            assert env[f"z_{surface}_observed_mask"].shape == env[f"z_{surface}_grid"].shape
        assert env["hf_origin_xy"].shape == env["hull_origin_xy"].shape == (2,)
        assert env["hf_cell_m"] > 0 and env["hull_cell_m"] > 0
    rows = json.loads((dbg_dir / "level_0_opening_candidates.json").read_text())
    graph_json = json.loads((dbg_dir / "level_0_topology.json").read_text())
    assert [c["opening_id"] for c in rows if c["outcome"] == "ACCEPTED"] == [
        op["opening_id"] for op in graph_json["openings"]
    ]
    assert not (out_default / "level_0_opening_candidates.json").exists()

    # 4. qa subcommand passes on valid file
    assert cli_main(["qa", str(ifc_path), "--json"]) == 0

    # 5. qa subcommand exits non-zero when an IfcFacetedBrep wall is injected
    corrupt_ifc = tmp_path / "corrupt_brep.ifc"
    model = ifcopenshell.open(str(ifc_path))
    model_ctx = model.by_type("IfcGeometricRepresentationSubContext")[0]
    p0 = model.create_entity("IfcCartesianPoint", (0.0, 0.0, 0.0))
    p1 = model.create_entity("IfcCartesianPoint", (1.0, 0.0, 0.0))
    p2 = model.create_entity("IfcCartesianPoint", (0.0, 1.0, 0.0))
    loop = model.create_entity("IfcPolyLoop", [p0, p1, p2])
    bound = model.create_entity("IfcFaceOuterBound", loop, True)
    face = model.create_entity("IfcFace", [bound])
    shell = model.create_entity("IfcClosedShell", [face])
    brep = model.create_entity("IfcFacetedBrep", shell)
    brep_rep = model.create_entity(
        "IfcShapeRepresentation",
        ContextOfItems=model_ctx,
        RepresentationIdentifier="Body",
        RepresentationType="Brep",
        Items=[brep],
    )
    prod_shape = model.create_entity("IfcProductDefinitionShape", Representations=[brep_rep])
    bad_wall = model.create_entity(
        "IfcWall",
        GlobalId=ifcopenshell.guid.new(),
        Name="BadBrepWall",
        Representation=prod_shape,
    )
    _ = bad_wall
    model.write(str(corrupt_ifc))
    assert cli_main(["qa", str(corrupt_ifc)]) != 0


def _scan_dirs(tmp_path: Path, name: str) -> tuple[Path, Path | None]:
    archive_root = os.environ.get("LASERSCANVERTER_DEBUG_ARCHIVE_DIR")
    if archive_root:
        out_dir = Path(archive_root) / name
        return out_dir, out_dir / "debug"
    return tmp_path / f"{name}_out", None


@pytest.mark.skipif(not (REAL_E57_DIR and BEST_WALL_PT), reason=REAL_SKIP_REASON)
def test_t5_r1_4012_end_to_end_ifc4_export(tmp_path: Path) -> None:
    """T5-R1: Real 4012 (21.9M pts) end-to-end Tiers 1-5 export and round-trip audit."""
    e57_path, ckpt_path = _real_paths("4012_Mikluhi-Maklaya-3-793.e57")
    if not e57_path.is_file():
        pytest.skip(f"Missing real scan: {e57_path}")
    out_dir, debug_dir = _scan_dirs(tmp_path, "4012")
    artifact = run_pipeline(
        PipelineConfig(
            e57_path=e57_path,
            checkpoint_path=ckpt_path,
            out_dir=out_dir,
            verify_crc="header_xml",
            render_qa_plots=True,
            debug_dir=debug_dir,
        )
    )
    audit = artifact.validation
    assert audit.schema_valid, f"EXPRESS errors: {audit.express_errors}"
    assert audit.brep_fallback_count == 0
    assert audit.missing_qa_pset_count == 0
    assert audit.orphan_filling_count == 0
    assert audit.geometry_roundtrip_valid, f"Geometry errors: {audit.geometry_errors}"
    assert audit.stair_void_count_ifc == 0
    assert audit.wall_count_ifc == audit.wall_count_expected
    assert audit.space_count_ifc == audit.space_count_expected
    assert audit.wall_count_ifc >= 10
    assert audit.space_count_ifc >= 5


@pytest.mark.skipif(not (REAL_E57_DIR and BEST_WALL_PT), reason=REAL_SKIP_REASON)
def test_t5_r2_barklaya_duplex_ifc4_export(tmp_path: Path) -> None:
    """T5-R2: Real Barklaya (36.0M pts, 2-story duplex) end-to-end Tiers 1-5 export."""
    e57_path, ckpt_path = _real_paths("Barklaya_14_42.e57")
    if not e57_path.is_file():
        pytest.skip(f"Missing real scan: {e57_path}")
    out_dir, debug_dir = _scan_dirs(tmp_path, "barklaya")
    artifact = run_pipeline(
        PipelineConfig(
            e57_path=e57_path,
            checkpoint_path=ckpt_path,
            out_dir=out_dir,
            verify_crc="header_xml",
            render_qa_plots=True,
            debug_dir=debug_dir,
        )
    )
    audit = artifact.validation
    assert artifact.level_count == 2
    assert audit.schema_valid, f"EXPRESS errors: {audit.express_errors}"
    assert audit.brep_fallback_count == 0
    assert audit.missing_qa_pset_count == 0
    assert audit.geometry_roundtrip_valid, f"Geometry errors: {audit.geometry_errors}"


@pytest.mark.skipif(not (REAL_E57_DIR and BEST_WALL_PT), reason=REAL_SKIP_REASON)
def test_t5_r3_kzn_eclair_commercial_ifc4_export(tmp_path: Path) -> None:
    """T5-R3: Real kzn_eclair (91.5M pts commercial cafe) end-to-end Tiers 1-5 export."""
    e57_path, ckpt_path = _real_paths("kzn_eclair_200826_0_3mm.e57")
    if not e57_path.is_file():
        pytest.skip(f"Missing real scan: {e57_path}")
    out_dir, debug_dir = _scan_dirs(tmp_path, "kzn_eclair")
    artifact = run_pipeline(
        PipelineConfig(
            e57_path=e57_path,
            checkpoint_path=ckpt_path,
            out_dir=out_dir,
            verify_crc="header_xml",
            render_qa_plots=True,
            debug_dir=debug_dir,
        )
    )
    audit = artifact.validation
    assert audit.schema_valid, f"EXPRESS errors: {audit.express_errors}"
    assert audit.brep_fallback_count == 0
    assert audit.missing_qa_pset_count == 0
    assert audit.geometry_roundtrip_valid, f"Geometry errors: {audit.geometry_errors}"
    assert artifact.median_wall_rmse_m <= 0.025


@pytest.mark.parametrize(
    ("status", "gap", "expected"),
    [
        (0, 0.0, ()),
        (1, 0.02, ("SOLVER_TIME_LIMIT_FEASIBLE",)),
        (1, 0.15, ("SOLVER_SUBOPTIMAL",)),
        (1, None, ("SOLVER_SUBOPTIMAL",)),
    ],
)
def test_solver_incumbent_status(status, gap, expected):
    from scipy.optimize import OptimizeResult

    from laserscanverter.geometry.cellplan_milp import CellPlanConfig, _solver_outcome

    result = OptimizeResult(status=status, x=np.ones(2), mip_gap=gap)
    assert _solver_outcome(result, CellPlanConfig())[1:] == (gap, expected)


@pytest.mark.parametrize(
    ("status", "solution"), [(1, None), (2, None), (3, None), (4, None), (0, []), (0, [np.nan])]
)
def test_invalid_solver_solution(status, solution):
    from scipy.optimize import OptimizeResult

    from laserscanverter.geometry.cellplan_milp import CellPlanConfig, _solver_outcome

    result = OptimizeResult(status=status, x=solution, message="fixture")
    with pytest.raises(RuntimeError, match="HiGHS"):
        _solver_outcome(result, CellPlanConfig())


def test_failed_publication_preserves_previous_output(tmp_path, monkeypatch):
    from dataclasses import replace

    from test_export import _make_manifest

    from laserscanverter.pipeline import _publish_artifact

    src = tmp_path / "room.e57"
    src.touch()
    config = PipelineConfig(src, src, tmp_path)

    def publish(graph):
        return _publish_artifact(
            config, (graph,), _make_manifest(), {}, [], False, time.perf_counter()
        )

    graph = _room_graph()
    monkeypatch.setattr(
        "laserscanverter.cli.run_pipeline", lambda _: publish(replace(graph, walls=()))
    )
    assert (
        cli_main(["convert", str(src), "--checkpoint", str(src), "--out-dir", str(tmp_path)]) == 1
    )
    out = tmp_path / "room.ifc"
    assert not out.exists()
    out.write_bytes(b"previous")

    def broken_export(graphs, manifest, path, **kwargs):
        path.write_bytes(b"partial")
        raise RuntimeError("failed export")

    monkeypatch.setattr("laserscanverter.pipeline.export_ifc4_archicad", broken_export)
    with pytest.raises(RuntimeError, match="failed export"):
        publish(graph)
    assert out.read_bytes() == b"previous"
    assert not list(tmp_path.glob(".tmp_*"))


@pytest.mark.parametrize("errors", [(0.004, 0.006, None, None), (None,) * 4])
def test_unmeasured_rmse_and_strict_qa(tmp_path, monkeypatch, errors):
    import json
    from dataclasses import replace

    from test_export import _make_manifest

    from laserscanverter.pipeline import _publish_artifact

    ifc = pytest.importorskip("ifcopenshell")
    from ifcopenshell.util.element import get_pset

    src = tmp_path / "room.e57"
    src.touch()
    config = PipelineConfig(src, src, tmp_path)
    graph = _room_graph()
    walls = tuple(replace(w, fit_rmse_m=e) for w, e in zip(graph.walls, errors, strict=True))
    graph = replace(
        graph, walls=walls, milp_status=1, milp_mip_gap=0.15, warnings=("SOLVER_SUBOPTIMAL",)
    )
    artifact = _publish_artifact(
        config, (graph,), _make_manifest(), {}, [], False, time.perf_counter()
    )
    payload = json.loads(Path(artifact.qa_json_path).read_text())
    assert payload["ifc_path"] == artifact.ifc_path
    assert payload["walls"]["rmse_unknown_wall_count"] == errors.count(None)
    assert payload["walls"]["fit_rmse_mm"]["median"] == (5.0 if errors[0] else None)
    assert "UNMEASURED" in Path(artifact.qa_markdown_path).read_text()
    assert set(artifact.validation.qa_warnings) == {"SOLVER_SUBOPTIMAL", "WALL_REVIEW"}
    model = ifc.open(artifact.ifc_path)
    for wall in model.by_type("IfcWall"):
        props = get_pset(wall, "Pset_LaserScanverterQA")
        if errors[props["WallID"]] is None:
            assert props["FitRMSEStatus"] == "UNMEASURED"
            assert props["NeedsReview"] is True
            assert "FitRMSE_mm" not in props
    monkeypatch.setattr("laserscanverter.cli.run_pipeline", lambda _: artifact)
    args = ["convert", str(src), "--checkpoint", str(src), "--out-dir", str(tmp_path)]
    assert cli_main(args) == 0
    assert cli_main([*args, "--strict-qa"]) == 2
    assert cli_main(["qa", artifact.ifc_path, "--strict-qa"]) == 2


def test_clean_and_failed_qa_gates(tmp_path):
    from dataclasses import replace

    from test_export import _make_manifest

    from laserscanverter.pipeline import _publish_artifact

    pytest.importorskip("ifcopenshell")
    config = PipelineConfig(tmp_path / "room.e57", tmp_path / "model.pt", tmp_path)
    artifact = _publish_artifact(
        config, (_room_graph(),), _make_manifest(), {}, [], False, time.perf_counter()
    )
    audit = artifact.validation
    assert audit.exit_code(strict=True) == 0
    assert cli_main(["qa", artifact.ifc_path, "--strict-qa"]) == 0
    for invalid in (
        replace(audit, wall_count_ifc=0),
        replace(audit, space_count_expected=2),
        replace(audit, geometry_roundtrip_valid=False),
        replace(audit, georeference_valid=False),
    ):
        assert invalid.exit_code(strict=True) == invalid.exit_code(strict=False) == 1
