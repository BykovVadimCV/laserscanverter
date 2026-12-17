from __future__ import annotations

import ctypes
import dataclasses
import gc
import json
import logging
import sys
import time
import tracemalloc
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull

from laserscanverter.contracts import (
    IngestManifest,
    OpeningCandidateLog,
    ParametricBIMArtifact,
    PipelineConfig,
    ScanTopology,
    SemanticBEVBundle,
    WallTopologyGraph,
)
from laserscanverter.export.ifc4_archicad import export_ifc4_archicad
from laserscanverter.export.qa_report import (
    audit_ifc_export,
    render_diagnostic_overlay,
    write_qa_report,
)
from laserscanverter.geometry.cellplan_milp import (
    CellPlanConfig,
    align_duplex_perimeter_walls,
    solve_cellplan_milp,
)
from laserscanverter.geometry.hysac_fit import extract_hysac_wall_faces, fit_curved_bay_arcs
from laserscanverter.geometry.openings_uz import (
    StreamingOpeningProfiler,
    extract_wall_openings,
    reconcile_facade_windows,
)
from laserscanverter.ingest.stream import E57Stream
from laserscanverter.perception.bev_raster import rasterize_level_bev
from laserscanverter.perception.geometric import geometric_bev, geometry_metadata
from laserscanverter.perception.infer_bev import infer_bev
from laserscanverter.perception.model_registry import load_bev_model
from laserscanverter.preprocess.level_isolation import isolate_levels
from laserscanverter.preprocess.reflect_filter import run_reflection_gate
from laserscanverter.preprocess.voxel_core import StreamingVoxelCore

LOGGER = logging.getLogger(__name__)


def _get_peak_process_rss_mb() -> float:
    """Measure process peak resident set size in MB across Linux, macOS, and Windows."""
    if sys.platform.startswith("linux"):
        status_path = Path("/proc/self/status")
        if status_path.is_file():
            for line in status_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("VmHWM:"):
                    parts = line.split()
                    if len(parts) >= 2 and parts[1].isdigit():
                        return float(int(parts[1])) / 1024.0
    if sys.platform == "win32":

        class _ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = _ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        psapi = ctypes.windll.psapi  # type: ignore[attr-defined]
        proc_handle = kernel32.GetCurrentProcess()
        if psapi.GetProcessMemoryInfo(proc_handle, ctypes.byref(counters), counters.cb):
            return float(counters.PeakWorkingSetSize) / (1024.0 * 1024.0)
        return 0.0

    import resource

    usage = resource.getrusage(resource.RUSAGE_SELF)
    if sys.platform == "darwin":
        return float(usage.ru_maxrss) / (1024.0 * 1024.0)
    return float(usage.ru_maxrss) / 1024.0


def _get_peak_gpu_vram_mb() -> float:
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return 0.0
    cuda = getattr(torch_mod, "cuda", None)
    if cuda is None or not cuda.is_available():
        return 0.0
    return float(cuda.max_memory_allocated()) / (1024.0 * 1024.0)


def _extract_stairwell_voids(
    bundles: list[SemanticBEVBundle],
    *,
    min_void_area_m2: float = 0.50,
) -> dict[int, tuple[np.ndarray, ...]]:
    """Extract CCW stairwell void polygons from verified (sem == 7) pixels on upper stories."""
    voids_by_level: dict[int, tuple[np.ndarray, ...]] = {}
    for bundle in bundles:
        if bundle.level_id < 1:
            continue
        stair_mask = bundle.sem == 7
        if not np.any(stair_mask):
            continue
        labeled, n_comp = ndimage.label(stair_mask)
        min_px = max(16, int(round(min_void_area_m2 / (bundle.pixel_m * bundle.pixel_m))))
        polys: list[np.ndarray] = []
        ox, oy = bundle.origin_xy
        px_m = bundle.pixel_m
        for comp_id in range(1, n_comp + 1):
            ys, xs = np.nonzero(labeled == comp_id)
            if len(xs) < min_px:
                continue
            pts_xy = np.column_stack([ox + (xs + 0.5) * px_m, oy + (ys + 0.5) * px_m])
            if len(pts_xy) >= 3:
                try:
                    hull = ConvexHull(pts_xy)
                    ring = pts_xy[hull.vertices]
                except RuntimeError:
                    ring = np.array(
                        [
                            [float(pts_xy[:, 0].min()), float(pts_xy[:, 1].min())],
                            [float(pts_xy[:, 0].max()), float(pts_xy[:, 1].min())],
                            [float(pts_xy[:, 0].max()), float(pts_xy[:, 1].max())],
                            [float(pts_xy[:, 0].min()), float(pts_xy[:, 1].max())],
                        ],
                        dtype=np.float64,
                    )
                polys.append(ring)
        if polys:
            voids_by_level[bundle.level_id] = tuple(polys)
    return voids_by_level


def _build_other_level_overlap_mask(
    raster: Any,
    target_env: Any,
    all_envs: tuple[Any, ...],
) -> np.ndarray | None:
    """Project other stories' interior hull masks onto the 2 cm BEV raster grid."""
    if len(all_envs) < 2:
        return None
    h_bev, w_bev = raster.shape_hw
    overlap = np.zeros((h_bev, w_bev), dtype=np.bool_)
    tx0, ty0 = raster.origin_xy
    t_cell = raster.pixel_m
    xs = tx0 + (np.arange(w_bev, dtype=np.float64) + 0.5) * t_cell
    ys = ty0 + (np.arange(h_bev, dtype=np.float64) + 0.5) * t_cell
    grid_x, grid_y = np.meshgrid(xs, ys)

    for other in all_envs:
        if other.level_id == target_env.level_id:
            continue
        ox0, oy0 = other.hull_origin_xy
        o_cell = other.hull_cell_m
        oh, ow = other.interior_hull_mask.shape
        ix = np.floor((grid_x - ox0) / o_cell).astype(np.int64)
        iy = np.floor((grid_y - oy0) / o_cell).astype(np.int64)
        inside = (ix >= 0) & (ix < ow) & (iy >= 0) & (iy < oh)
        if np.any(inside):
            overlap[inside] |= other.interior_hull_mask[iy[inside], ix[inside]]
    return overlap


def _save_debug_topology(graph: WallTopologyGraph, out_path: Path) -> None:
    payload = {
        "schema_version": graph.schema_version,
        "level_id": graph.level_id,
        "label": graph.label,
        "local_origin_shift": list(graph.local_origin_shift),
        "wall_count": len(graph.walls),
        "wall_id_remap": graph.wall_id_remap,
        "junction_count": len(graph.junctions),
        "opening_count": len(graph.openings),
        "room_count": len(graph.rooms),
        "milp_status": graph.milp_status,
        "warnings": graph.warnings,
        "milp_mip_gap": graph.milp_mip_gap,
        "median_wall_rmse_m": graph.median_wall_rmse_m,
        "walls": [
            {
                **dataclasses.asdict(wall),
                "fit_rmse_status": wall.fit_rmse_status,
                "thickness_uncertainty_m": wall.thickness_uncertainty_m,
                "needs_review": wall.needs_review,
            }
            for wall in graph.walls
        ],
        "junctions": [dataclasses.asdict(junc) for junc in graph.junctions],
        "openings": [dataclasses.asdict(op) for op in graph.openings],
        "rooms": [
            {
                "room_id": room.room_id,
                "exterior_xy": room.exterior_xy.tolist(),
                "holes_xy": [ring.tolist() for ring in room.holes_xy],
                "name": room.name,
                "area_m2": room.area_m2,
                "perimeter_m": room.perimeter_m,
                "z_floor_m": room.z_floor_m,
                "z_ceil_m": room.z_ceil_m,
                "bounding_wall_ids": list(room.bounding_wall_ids),
                "seeded_by_cameras": room.seeded_by_cameras,
            }
            for room in graph.rooms
        ],
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _record_stage_peak(
    stage_peaks: list[tuple[str, float]],
    stage_name: str,
    started_tracemalloc: bool,
) -> None:
    if not tracemalloc.is_tracing():
        return
    _, peak_bytes = tracemalloc.get_traced_memory()
    stage_peaks.append((stage_name, float(peak_bytes) / (1024.0 * 1024.0)))
    if started_tracemalloc:
        tracemalloc.reset_peak()


def run_pipeline(config: PipelineConfig) -> ParametricBIMArtifact:
    """Execute Tiers 1-5 end-to-end with bounded streaming memory and per-stage profiling."""
    if not config.e57_path.is_file():
        raise FileNotFoundError(f"E57 input file not found: {config.e57_path}")
    if config.perception == "neural" and (
        config.checkpoint_path is None or not config.checkpoint_path.is_file()
    ):
        raise FileNotFoundError(f"Model checkpoint not found: {config.checkpoint_path}")

    t_start = time.perf_counter()
    started_here = not tracemalloc.is_tracing()
    if started_here:
        tracemalloc.start()
    else:
        tracemalloc.reset_peak()

    stage_peaks: list[tuple[str, float]] = []
    config.out_dir.mkdir(parents=True, exist_ok=True)
    if config.debug_dir is not None:
        config.debug_dir.mkdir(parents=True, exist_ok=True)

    try:
        with E57Stream(
            config.e57_path,
            chunk_size=config.chunk_size,
            verify_crc=config.verify_crc,
        ) as stream:
            manifest = stream.manifest
            _record_stage_peak(stage_peaks, "tier1_ingest", started_here)

            if config.debug_dir is not None:
                (config.debug_dir / "manifest.json").write_text(
                    json.dumps(manifest.to_dict(), indent=2), encoding="utf-8"
                )

            # Tier 2: Reflection gate + StreamingVoxelCore + Level Isolation
            reflection_report, reflection_filters = run_reflection_gate(stream)
            voxel_core = StreamingVoxelCore(
                local_origin_shift=manifest.coord_frame.local_origin_shift
            )
            is_structured = manifest.scan_topology in (
                ScanTopology.STRUCTURED_MULTISTATION,
                ScanTopology.SINGLE_STRUCTURED_STATION,
            )
            removed = 0
            for chunk in stream.iter_all_chunks(need_normals=True, reuse_buffers=True):
                filt = reflection_filters.get(chunk.station_id) if is_structured else None
                if filt is not None:
                    n = len(chunk.xyz)
                    chunk = filt.filter_real_points(chunk)
                    removed += n - len(chunk.xyz)
                if len(chunk.xyz):
                    voxel_core.accumulate_chunk(chunk)
                del chunk

            if config.debug_dir is not None:
                (config.debug_dir / "reflection_report.json").write_text(
                    json.dumps(
                        {
                            "executed": reflection_report.executed,
                            "skipped_reason": reflection_report.skipped_reason,
                            "stations_evaluated": reflection_report.stations_evaluated,
                            "total_virtual_points_removed": removed,
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )

            voxel_field = voxel_core.finalize(manifest=manifest)
            del voxel_core
            envelopes = isolate_levels(voxel_field, manifest)
            _record_stage_peak(stage_peaks, "tier2_preprocess", started_here)

            if config.debug_dir is not None:
                for env in envelopes:
                    np.savez_compressed(
                        config.debug_dir / f"level_{env.level_id}_envelope.npz",
                        hf_origin_xy=env.hf_origin_xy,
                        hf_cell_m=env.hf_cell_m,
                        hull_origin_xy=env.hull_origin_xy,
                        hull_cell_m=env.hull_cell_m,
                        z_floor_observed_mask=env.z_floor_observed_mask,
                        z_ceil_observed_mask=env.z_ceil_observed_mask,
                        z_floor_median_m=env.z_floor_median_m,
                        z_ceil_median_m=env.z_ceil_median_m,
                        z_floor_grid=env.z_floor_grid,
                        z_ceil_grid=env.z_ceil_grid,
                        interior_hull_mask=env.interior_hull_mask,
                        bev_context_mask=env.bev_context_mask,
                    )

            # Tier 3: BEV Rasterization & Neural Inference
            if config.perception == "geometry":
                model, model_meta = None, geometry_metadata()
            else:
                assert config.checkpoint_path is not None
                model, model_meta = load_bev_model(config.checkpoint_path, device=config.device)
            bev_bundles: list[SemanticBEVBundle] = []
            density_maps: list[np.ndarray] = []
            for env in envelopes:
                raster = rasterize_level_bev(
                    stream,
                    env,
                    voxel_field=voxel_field,
                    reflection_filters=reflection_filters if is_structured else None,
                    channels=model_meta.channel_names,
                    pixel_m=model_meta.pixel_m,
                )
                if config.perception == "geometry":
                    bundle = geometric_bev(raster)
                else:
                    overlap_mask = _build_other_level_overlap_mask(raster, env, envelopes)
                    bundle = infer_bev(
                        raster,
                        model,
                        model_meta,
                        n_levels=len(envelopes),
                        overlap_other_level_mask=overlap_mask,
                        device=config.device,
                    )
                if config.debug_dir is not None:
                    density_maps.append(raster.tensor[5].copy())
                bev_bundles.append(bundle)
                if config.debug_dir is not None:
                    np.savez_compressed(
                        config.debug_dir / f"level_{env.level_id}_bev.npz",
                        perception=config.perception,
                        origin_xy=bundle.origin_xy,
                        pixel_m=bundle.pixel_m,
                        sem=bundle.sem,
                        entropy=bundle.entropy,
                        seen_mask=bundle.seen_mask,
                        raw_seen_mask=raster.seen_mask,
                    )
                del raster
            del model
            _record_stage_peak(stage_peaks, "tier3_perception", started_here)

            # Tier 4: HYSAC + MILP + Streaming Opening Extraction
            raw_graphs: list[WallTopologyGraph] = []
            for lvl_idx, (env, bundle) in enumerate(zip(envelopes, bev_bundles, strict=True)):
                trace: dict[str, np.ndarray] | None = {} if config.debug_dir else None
                faces = extract_hysac_wall_faces(voxel_field, bundle, env, trace=trace)
                if config.debug_dir is not None and trace is not None:
                    np.savez_compressed(
                        config.debug_dir / f"level_{env.level_id}_gates.npz", **trace
                    )
                    del trace
                arcs = fit_curved_bay_arcs(voxel_field, bundle, env, faces)
                edge_diag: list[tuple[tuple[float, float], tuple[float, float], float]] | None = (
                    [] if config.debug_dir is not None else None
                )
                selection_diag: dict[str, object] | None = (
                    {} if config.debug_dir is not None else None
                )
                if selection_diag is not None:
                    selection_diag["faces"] = [dataclasses.asdict(f) for f in faces]
                graph = solve_cellplan_milp(
                    faces,
                    arcs,
                    bundle,
                    env,
                    voxel_field=voxel_field,
                    config=CellPlanConfig(tau_edge=config.tau_edge),
                    edge_diagnostics=edge_diag,
                    selection_diagnostics=selection_diag,
                )
                if config.debug_dir is not None and selection_diag is not None:
                    (config.debug_dir / f"level_{env.level_id}_cellplan_selection.json").write_text(
                        json.dumps(selection_diag, indent=2, allow_nan=False), encoding="utf-8"
                    )
                if config.debug_dir is not None and edge_diag is not None:
                    render_diagnostic_overlay(
                        density_maps[lvl_idx],
                        bundle,
                        faces,
                        edge_diag,
                        config.debug_dir / f"diagnostic_overlay_{env.label}.png",
                    )
                raw_graphs.append(graph)
            del density_maps

            # Duplex perimeter alignment when >= 2 levels exist
            if len(raw_graphs) >= 2:
                aligned_graphs = [raw_graphs[0]]
                for idx in range(1, len(raw_graphs)):
                    aligned_graphs.append(
                        align_duplex_perimeter_walls(aligned_graphs[0], raw_graphs[idx])
                    )
                raw_graphs = aligned_graphs

            # Pass 4: Single streaming pass for openings across all levels
            profilers = [
                StreamingOpeningProfiler(graph.walls, env)
                for graph, env in zip(raw_graphs, envelopes, strict=True)
            ]
            if any(len(graph.walls) > 0 for graph in raw_graphs):
                for chunk in stream.iter_all_chunks(
                    need_normals=bool(reflection_filters), reuse_buffers=True
                ):
                    filt = reflection_filters.get(chunk.station_id) if is_structured else None
                    if filt is not None:
                        chunk = filt.filter_real_points(chunk)
                        if not len(chunk.xyz):
                            continue
                    for profiler in profilers:
                        profiler.accumulate_chunk(chunk)
                    del chunk

            final_graphs: list[WallTopologyGraph] = []
            for graph, profiler, bundle in zip(raw_graphs, profilers, bev_bundles, strict=True):
                candidates: list[OpeningCandidateLog] | None = (
                    [] if config.debug_dir is not None else None
                )
                openings = extract_wall_openings(profiler, bundle, candidate_log=candidates)
                if candidates is not None and config.debug_dir is not None:
                    path = config.debug_dir / f"level_{graph.level_id}_opening_candidates.json"
                    path.write_text(
                        json.dumps(
                            [dataclasses.asdict(c) for c in candidates], indent=2, allow_nan=False
                        ),
                        encoding="utf-8",
                    )
                final_graph = reconcile_facade_windows(
                    dataclasses.replace(graph, openings=openings)
                )
                final_graphs.append(final_graph)
                if config.debug_dir is not None:
                    _save_debug_topology(
                        final_graph,
                        config.debug_dir / f"level_{final_graph.level_id}_topology.json",
                    )

            stair_voids_by_level = _extract_stairwell_voids(bev_bundles)
            _record_stage_peak(stage_peaks, "tier4_geometry", started_here)

        # Explicitly free Tier 2/3 large arrays before Tier 5 IFC authoring
        del voxel_field, bev_bundles, envelopes, profilers
        gc.collect()

        # Tier 5: IFC4 Archicad export + automated EXPRESS & round-trip QA audit
        return _publish_artifact(
            config,
            tuple(final_graphs),
            manifest,
            stair_voids_by_level,
            stage_peaks,
            started_here,
            t_start,
        )
    finally:
        if started_here and tracemalloc.is_tracing():
            tracemalloc.stop()


def _publish_artifact(
    config: PipelineConfig,
    graphs_tuple: tuple[WallTopologyGraph, ...],
    manifest: IngestManifest,
    stair_voids_by_level: dict[int, tuple[np.ndarray, ...]] | None,
    stage_peaks: list[tuple[str, float]],
    started_here: bool,
    t_start: float,
) -> ParametricBIMArtifact:
    """Stage and audit the output before replacing the previous IFC."""
    if not graphs_tuple or any(not graph.walls for graph in graphs_tuple):
        raise RuntimeError("Empty wall solution, refusing to export")
    final_ifc = config.out_dir / f"{config.e57_path.stem}.ifc"
    staging = TemporaryDirectory(dir=config.out_dir, prefix=".tmp_")
    with staging as stage:
        ifc_path = Path(stage) / final_ifc.name
        export_ifc4_archicad(
            graphs_tuple,
            manifest,
            ifc_path,
            stair_voids_by_level=stair_voids_by_level,
        )
        validation = audit_ifc_export(
            ifc_path,
            graphs_tuple,
            manifest,
            stair_voids_by_level=stair_voids_by_level,
        )
        if not validation.passed:
            raise RuntimeError(f"IFC validation failed: {validation}")
        _record_stage_peak(stage_peaks, "tier5_export", started_here)

        elapsed_s = time.perf_counter() - t_start
        peak_py_mb = max((mb for _, mb in stage_peaks), default=0.0)
        peak_rss_mb = _get_peak_process_rss_mb()
        peak_vram_mb = _get_peak_gpu_vram_mb()

        artifact = write_qa_report(
            graphs_tuple,
            validation,
            final_ifc,
            Path(stage),
            elapsed_total_s=elapsed_s,
            peak_host_ram_mb=peak_py_mb,
            render_plots=config.render_qa_plots or (config.debug_dir is not None),
            peak_python_alloc_mb=peak_py_mb,
            peak_process_rss_mb=peak_rss_mb,
            peak_gpu_vram_mb=peak_vram_mb,
            stage_python_alloc_mb=tuple(stage_peaks),
        )
        # Publish complete files only, with the validated IFC as the last rename.
        for path in Path(stage).iterdir():
            if path != ifc_path:
                path.replace(config.out_dir / path.name)
        ifc_path.replace(final_ifc)
        return dataclasses.replace(
            artifact,
            qa_json_path=str(config.out_dir / Path(artifact.qa_json_path).name),
            qa_markdown_path=str(config.out_dir / Path(artifact.qa_markdown_path).name),
            qa_plot_paths=tuple(
                str(config.out_dir / Path(path).name) for path in artifact.qa_plot_paths
            ),
        )
