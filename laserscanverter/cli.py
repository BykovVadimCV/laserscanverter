from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

from laserscanverter.contracts import PipelineConfig
from laserscanverter.export.qa_report import audit_ifc_file_only
from laserscanverter.ingest.stream import inspect_e57
from laserscanverter.pipeline import run_pipeline


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="laserscanverter",
        description="Semantic-first E57 scan-to-BIM pipeline for Archicad 28 IFC4.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_inspect = sub.add_parser("inspect", help="Inspect E57 metadata and topology without loading.")
    p_inspect.add_argument("e57_path", type=Path)
    p_inspect.add_argument(
        "--verify-crc",
        choices=("header_xml", "full", "none"),
        default="header_xml",
    )
    p_inspect.add_argument("--json", action="store_true", dest="as_json")

    p_convert = sub.add_parser("convert", help="Run Tiers 1-5 E57-to-IFC4 conversion.")
    p_convert.add_argument("e57_path", type=Path)
    p_convert.add_argument("--checkpoint", type=Path)
    p_convert.add_argument("--perception", choices=("neural", "geometry"), default="neural")
    p_convert.add_argument("--out-dir", type=Path, required=True)
    p_convert.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    p_convert.add_argument("--chunk-size", type=int, default=2_000_000)
    p_convert.add_argument(
        "--verify-crc",
        choices=("header_xml", "full", "none"),
        default="header_xml",
    )
    p_convert.add_argument("--enable-pano", action="store_true")
    p_convert.add_argument("--render-qa-plots", action="store_true")
    p_convert.add_argument("--debug-dir", type=Path, default=None)

    p_qa = sub.add_parser("qa", help="Validate an IFC4 file against EXPRESS & Archicad DTV rules.")
    p_qa.add_argument("ifc_path", type=Path)
    p_qa.add_argument("--out-dir", type=Path, default=None)
    p_qa.add_argument("--json", action="store_true", dest="as_json")
    for command in (p_convert, p_qa):
        command.add_argument(
            "--strict-qa",
            action="store_true",
            help="Exit 2 for review warnings on otherwise valid IFC, 1 for failures.",
        )
    return parser


def _cmd_inspect(args: argparse.Namespace) -> int:
    if not args.e57_path.is_file():
        print(f"error: file not found: {args.e57_path}", file=sys.stderr)
        return 1
    manifest = inspect_e57(args.e57_path, verify_crc=args.verify_crc)
    if args.as_json:
        print(json.dumps(manifest.to_dict(), indent=2))
        return 0
    print(f"path: {manifest.path}")
    print(f"scan_topology: {manifest.scan_topology.value}")
    print(f"vendor: {manifest.provenance.vendor}")
    print(f"total_points: {manifest.total_points}")
    print(f"local_origin_shift: {manifest.coord_frame.local_origin_shift}")
    print(f"stations: {len(manifest.stations)}")
    print(f"panoramas: {len(manifest.panoramas)}")
    print(f"warnings: {len(manifest.warnings)}")
    for warning in manifest.warnings:
        print(f"  warning [{warning.code}]: {warning.message}")
    return 0


def _cmd_convert(args: argparse.Namespace) -> int:
    if not args.e57_path.is_file():
        print(f"error: E57 file not found: {args.e57_path}", file=sys.stderr)
        return 1
    if args.perception == "neural" and (not args.checkpoint or not args.checkpoint.is_file()):
        print(f"error: checkpoint not found: {args.checkpoint}", file=sys.stderr)
        return 1
    config = PipelineConfig(
        e57_path=args.e57_path,
        checkpoint_path=args.checkpoint,
        perception=args.perception,
        out_dir=args.out_dir,
        chunk_size=args.chunk_size,
        verify_crc=args.verify_crc,
        device=args.device,
        enable_pano_sidecar=args.enable_pano,
        render_qa_plots=args.render_qa_plots,
        debug_dir=args.debug_dir,
    )
    artifact = run_pipeline(config)
    audit = artifact.validation
    print(f"ifc_path: {artifact.ifc_path}")
    print(f"qa_json_path: {artifact.qa_json_path}")
    print(f"qa_markdown_path: {artifact.qa_markdown_path}")
    print(f"levels: {artifact.level_count}")
    print(f"walls: {audit.wall_count_ifc} (curved: {audit.curved_wall_count_ifc})")
    print(f"junctions: {audit.junction_count_ifc}")
    print(f"doors: {audit.door_count_ifc}, windows: {audit.window_count_ifc}")
    print(f"slabs: {audit.slab_count_ifc}, stair_voids: {audit.stair_void_count_ifc}")
    print(f"spaces: {audit.space_count_ifc}, total_area_m2: {artifact.total_room_area_m2:.2f}")
    print(
        f"schema_valid: {audit.schema_valid}, brep_fallback_count: {audit.brep_fallback_count}, "
        f"geometry_roundtrip_valid: {audit.geometry_roundtrip_valid}"
    )
    print(
        f"elapsed_s: {artifact.elapsed_total_s:.2f}, "
        f"peak_python_alloc_mb: {artifact.peak_python_alloc_mb:.2f}, "
        f"peak_process_rss_mb: {artifact.peak_process_rss_mb:.2f}"
    )
    if audit.qa_warnings:
        print("QA warnings:", ", ".join(audit.qa_warnings), file=sys.stderr)
    return audit.exit_code(args.strict_qa)


def _cmd_qa(args: argparse.Namespace) -> int:
    if not args.ifc_path.is_file():
        print(f"error: IFC file not found: {args.ifc_path}", file=sys.stderr)
        return 1
    audit = audit_ifc_file_only(args.ifc_path)
    payload = {
        **dataclasses.asdict(audit),
        "passed": audit.passed,
        "exit_code": audit.exit_code(args.strict_qa),
    }
    if args.out_dir is not None:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        (args.out_dir / "qa_audit.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if args.as_json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"ifc_path: {args.ifc_path}")
        print(f"schema_valid: {audit.schema_valid}")
        print(f"express_errors: {len(audit.express_errors)}")
        print(f"brep_fallback_count: {audit.brep_fallback_count}")
        print(f"missing_qa_pset_count: {audit.missing_qa_pset_count}")
        print(f"orphan_filling_count: {audit.orphan_filling_count}")
        print(f"walls: {audit.wall_count_ifc}, spaces: {audit.space_count_ifc}")
        if audit.qa_warnings:
            print("QA warnings:", ", ".join(audit.qa_warnings), file=sys.stderr)
    return audit.exit_code(args.strict_qa)


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "inspect":
            return _cmd_inspect(args)
        if args.command == "convert":
            return _cmd_convert(args)
        return _cmd_qa(args)
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
