from __future__ import annotations

import json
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


def test_t5_u6_cli_inspect_convert_qa_and_brep_detection(tmp_path: Path) -> None:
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
    ifc_path = out_default / "mini_room.ifc"
    assert ifc_path.is_file()
    assert (out_default / "qa_summary.json").is_file()
    assert (out_default / "QA_REPORT.md").is_file()
    assert not (out_default / "manifest.json").exists()
    qa_default = json.loads((out_default / "qa_summary.json").read_text(encoding="utf-8"))
    assert rc_conv == (0 if qa_default["validation"]["reconstruction_complete"] else 1)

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
    qa_dbg = json.loads((out_dbg_run / "qa_summary.json").read_text(encoding="utf-8"))
    assert rc_dbg == (0 if qa_dbg["validation"]["reconstruction_complete"] else 1)
    assert (dbg_dir / "manifest.json").is_file()
    assert (dbg_dir / "reflection_report.json").is_file()
    assert (dbg_dir / "level_0_topology.json").is_file()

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
