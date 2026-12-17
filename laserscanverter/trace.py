"""Replay debug artifacts without loading the checkpoint or rerunning conversion."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import shapely as sh
from scipy import ndimage


def _cell(c, edges):
    if "polygon_xy" in c:
        return sh.Polygon(c["polygon_xy"])
    # Older runs retained directed cell incidence but omitted rings.
    lines = [
        sh.LineString([e["p1_xy"], e["p2_xy"]])
        for e in edges
        if c["cell_id"] in (e["cell_left"], e["cell_right"])
    ]
    matches = [p for p in sh.get_parts(sh.polygonize(lines)) if abs(p.area - c["area_m2"]) < 1e-5]
    if len(matches) != 1:
        raise ValueError(f"Cannot resolve polygon for cell {c['cell_id']}")
    return matches[0]


def _frame(env, bev):
    if "origin_xy" in bev:
        return bev["origin_xy"], float(bev["pixel_m"])
    # Legacy 0d4e4cd defaults. Never infer alignment from predicted walls.
    r, c = np.nonzero(env["bev_context_mask"])
    step = float(env["hull_cell_m"])
    size = np.array([np.ptp(r) + 1, np.ptp(c) + 1]) * step + 1
    if np.max(np.abs(size / 0.02 - np.array(bev["sem"].shape))) > 1.001:
        raise ValueError("Legacy BEV shape does not match 20 mm grid")
    return env["hull_origin_xy"] + np.array([c.min(), r.min()]) * step - 0.5, 0.02


def _floor(env, bev, cells, edges, rooms):
    mask = env["z_floor_observed_mask"]
    r, c = np.nonzero(mask)
    h = float(env["hf_cell_m"])
    x, y = env["hf_origin_xy"][:, None] + (np.array([c, r]) + 0.5) * h
    stage = np.zeros(len(r), dtype=int)
    for cell in cells:
        inside = sh.intersects_xy(_cell(cell, edges), x, y)
        code = 3 if cell["selected_after_cleanup"] else 2 if cell["selected_by_solver"] else 1
        stage[inside] = np.maximum(stage[inside], code)
    for room in rooms:
        poly = sh.Polygon(room["exterior_xy"], room.get("holes_xy", []))
        stage[sh.intersects_xy(poly, x, y)] = 4
    origin, p = _frame(env, bev)
    sem = bev["sem"]
    j = np.floor((x - origin[0]) / p).astype(int)
    i = len(sem) - 1 - np.floor((y - origin[1]) / p).astype(int)
    ok = (i >= 0) & (i < len(sem)) & (j >= 0) & (j < sem.shape[1])
    labels = np.full(len(i), -1)
    labels[ok] = sem[i[ok], j[ok]]
    names = ["no_cell", "solver_off", "cleanup_off", "no_room", "covered"]
    records = []
    areas = {}
    for k, name in enumerate(names):
        areas[name + "_m2"] = round(float((stage == k).sum() * h * h), 4)
        if k == 4:
            continue
        grid = np.zeros(mask.shape, bool)
        grid[r, c] = stage == k
        groups, n = ndimage.label(grid)
        ids = groups[r, c]
        for idx in range(1, n + 1):
            m = ids == idx
            records.append(
                dict(
                    stage=name,
                    area_m2=round(float(m.sum() * h * h), 4),
                    centers_xy=np.stack([x[m], y[m]], axis=1).round(4).tolist(),
                    semantic_ids=labels[m].tolist(),
                )
            )
    return areas, sorted(records, key=lambda g: -g["area_m2"])


def _lineage(face, selection, walls):
    fid = face["face_id"]

    def linked(rows):
        return [a for a in rows if fid in a["source_face_ids"]]

    edges = linked(selection.get("edges", []))
    adjacent = [e for e in edges if max(e["cell_left"], e["cell_right"]) >= 0]
    selected = [e for e in edges if e["selected_by_solver"]]
    cleaned = [e for e in edges if e["selected_after_cleanup"]]
    final = linked(walls)
    segments = selection.get("segments")
    if final:
        status = "final"
    elif cleaned:
        status = "after_cleanup"
    elif selected:
        status = "cleanup_off"
    elif adjacent:
        status = "solver_off"
    elif edges:
        status = "no_adjacent_cell"
    elif segments is not None and not linked(segments):
        status = "no_segment"
    else:
        status = "no_recorded_edge"
    return dict(
        face=face,
        status=status,
        segment_ids=None
        if segments is None
        else [i for i, s in enumerate(segments) if fid in s["source_face_ids"]],
        edges=[e["edge_id"] for e in edges],
        adjacent=[e["edge_id"] for e in adjacent],
        selected=[e["edge_id"] for e in selected],
        cleaned=[e["edge_id"] for e in cleaned],
        walls=[w["wall_id"] for w in final],
    )


def _wall_regions(env, bev, faces):
    """Locate wall-class pixels outside a 10 cm corridor of every fitted face."""
    sem = bev["sem"]
    origin, p = _frame(env, bev)
    i, j = np.nonzero(sem == 2)
    x = origin[0] + (j + 0.5) * p
    y = origin[1] + (len(sem) - i - 0.5) * p
    missing = sem == 2
    if faces and len(i):
        tree = sh.STRtree([sh.LineString([f["p1_xy"], f["p2_xy"]]) for f in faces])
        points = sh.points(x, y)
        nearest = tree.nearest(points)
        covered = sh.distance(points, tree.geometries[nearest]) <= 0.10
        missing[i[covered], j[covered]] = False
    labels, n = ndimage.label(missing, structure=np.ones((3, 3)))
    counts = np.bincount(labels.ravel())
    regions = []
    for idx, (rows, cols) in enumerate(ndimage.find_objects(labels), 1):
        regions.append(
            dict(
                pixels=int(counts[idx]),
                bbox_xy=[
                    float(origin[0] + cols.start * p),
                    float(origin[1] + (len(sem) - rows.stop) * p),
                    float(origin[0] + cols.stop * p),
                    float(origin[1] + (len(sem) - rows.start) * p),
                ],
            )
        )
    return sorted(regions, key=lambda t: -t["pixels"])


def replay(path):
    prefix = path.name.removesuffix("_topology.json")

    def file(suffix):
        return path.with_name(f"{prefix}_{suffix}")

    graph = json.loads(path.read_text())
    sel = json.loads(file("cellplan_selection.json").read_text())
    cells = sel.get("cells", [])
    edges = sel.get("edges", [])
    empty = "EMPTY_ARRANGEMENT" in graph["warnings"]
    if not empty and "cells" not in sel:
        raise ValueError("Missing solver trace")
    if "faces" in sel:
        faces, rooms = sel["faces"], graph["rooms"]
    else:
        observer = json.loads(file("topology_observer.json").read_text())
        faces, rooms = observer["face_candidates"], observer["rooms"]
    if len(rooms) != graph["room_count"]:
        raise ValueError("Room trace mismatch")
    gates = {}
    if file("gates.npz").exists():
        with np.load(file("gates.npz")) as counts:
            gates = {key: int(counts[key].sum()) for key in counts.files}
    with np.load(file("envelope.npz")) as env, np.load(file("bev.npz")) as bev:
        areas, gaps = _floor(env, bev, cells, edges, rooms)
        regions = _wall_regions(env, bev, faces)
        summary = dict(
            wall_px_no_face_10cm=sum(t["pixels"] for t in regions),
            level=graph["level_id"],
            height_m=round(float(env["z_ceil_median_m"] - env["z_floor_median_m"]), 3),
            seen_px=int(bev["raw_seen_mask" if "raw_seen_mask" in bev else "seen_mask"].sum()),
            solver_support_px=int(bev["seen_mask"].sum()),
            wall_px=int((bev["sem"] == 2).sum()),
            vertical=gates.get("vertical"),
            semantic_gate=gates.get("semantic_gate"),
            after_rescue=gates.get("after_rescue"),
            faces=len(faces),
            cells=len(cells),
            empty_arrangement=empty,
            milp_status=graph["milp_status"],
            candidate_m2=round(sum(c["area_m2"] for c in cells), 4),
            solver_m2=round(sum(c["area_m2"] for c in cells if c["selected_by_solver"]), 4),
            walls=graph["wall_count"],
            rooms=len(rooms),
            **areas,
        )
    return dict(
        summary=summary,
        gaps=gaps,
        wall_regions_no_face_10cm=regions,
        face_paths=[_lineage(f, sel, graph["walls"]) for f in faces],
        cells=cells,
        edges=edges,
        warnings=graph["warnings"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    paths = sorted(args.root.rglob("level_*_topology.json"))
    if not paths:
        parser.error("No debug topology files found")
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    errors = []
    for path in paths:
        rel = path.relative_to(args.root)
        try:
            record = replay(path)
            dest = args.out / rel.with_name(rel.name.replace("_topology", "_trace"))
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(json.dumps(record, indent=2, allow_nan=False))
            rows.append(dict(source=str(rel), **record["summary"]))
        except (ValueError, KeyError, OSError, IndexError, TypeError) as exc:
            errors.append(f"{rel}: {exc}")
    with (args.out / "summary.csv").open("w", newline="") as stream:
        if rows:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (args.out / "errors.json").write_text(json.dumps(errors))
    if errors:
        raise SystemExit("\n".join(errors))


if __name__ == "__main__":
    main()
