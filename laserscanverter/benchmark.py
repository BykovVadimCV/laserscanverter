"""Compare regression notebook outputs with frozen scan evidence."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import shapely as sh
from scipy.spatial import cKDTree


def meshes(path):
    import ifcopenshell
    import ifcopenshell.geom

    model = ifcopenshell.open(str(path))
    settings = ifcopenshell.geom.settings()
    settings.set(settings.USE_WORLD_COORDS, True)
    result = []
    for kind in ("IfcWall", "IfcDoor", "IfcWindow"):
        for obj in model.by_type(kind):
            shape = ifcopenshell.geom.create_shape(settings, obj)
            vertices = np.asarray(shape.geometry.verts).reshape(-1, 3)
            faces = np.asarray(shape.geometry.faces).reshape(-1, 3)
            if not len(faces) or not np.isfinite(vertices).all():
                raise ValueError("Invalid IFC mesh")
            result.append(vertices[faces])
    return result


def section(parts, z):
    for tri in parts:
        heights = tri[:, :, 2]
        t = tri[(heights.min(1) <= z) & (heights.max(1) > z)]
        other = np.roll(t, -1, axis=1)
        crosses = (t[:, :, 2] > z) != (other[:, :, 2] > z)
        a, b = t[crosses], other[crosses]
        ratio = (z - a[:, 2]) / (b[:, 2] - a[:, 2])
        xy = a[:, :2] + (b[:, :2] - a[:, :2]) * ratio[:, None]
        yield from xy.reshape(-1, 2, 2)


def geometry(parts, spec, ref):
    from PIL import Image, ImageDraw

    w, h, x, y, p = spec["grid"]
    mask = Image.new("L", (w, h))
    pen = ImageDraw.Draw(mask)
    reverse = []
    evidence = np.column_stack((ref["row"], ref["col"]))
    if not len(evidence):
        raise ValueError("No reference evidence")
    tree = cKDTree(evidence)
    for line in section(parts, spec["z"]):
        uv = ((line - [x, y]) / [p, -p]).round(3)
        length = np.linalg.norm(uv[1] - uv[0])
        if length <= 0.01:
            continue
        pen.line(tuple(uv.ravel()), fill=1)
        # Include off-grid geometry in reverse support.
        n = int(np.ceil(length))
        if n > 100000:
            raise ValueError("Implausible IFC segment length")
        pts = uv[0] + (uv[1] - uv[0]) * ((np.arange(n) + 0.5) / n)[:, None]
        reverse.append((length, float(np.mean(tree.query(pts[:, ::-1])[0] * p <= 0.1))))
    pix = np.argwhere(np.asarray(mask))
    if not len(pix):
        raise ValueError("Empty IFC slice")
    dist = cKDTree(pix).query(evidence)[0] * p
    return dict(
        near5_pct=100 * np.mean(dist <= 0.05),
        near10_pct=100 * np.mean(dist <= 0.1),
        median_mm=1000 * np.median(dist),
        p90_mm=1000 * np.quantile(dist, 0.9),
        supported_pct=100 * sum(leng * v for leng, v in reverse) / sum(leng for leng, _ in reverse),
    )


def topology(graph, rooms, floor):
    ids = {w["wall_id"] for w in graph["walls"]}
    if len(ids) != len(graph["walls"]):
        raise ValueError("Duplicate wall ID")
    links = {i: set() for i in ids}
    ends = set()
    for j in graph["junctions"]:
        a, b = j["wall_a_id"], j["wall_b_id"]
        links[a].add(b)
        links[b].add(a)
        for k in ("a", "b"):
            if j["end_" + k] in ("ATSTART", "ATEND"):
                ends.add((j[f"wall_{k}_id"], j["end_" + k]))
    unseen = ids.copy()
    components = 0
    while unseen:
        stack = [unseen.pop()]
        components += 1
        while stack:
            new = links[stack.pop()] & unseen
            unseen -= new
            stack.extend(new)
    polygons = [sh.Polygon(r["exterior_xy"], r["holes_xy"]) for r in rooms]
    if len(rooms) != graph["room_count"] or any(not r.is_valid for r in polygons):
        raise ValueError("Invalid room geometry")
    covered = sh.intersects_xy(sh.union_all(polygons), *floor.T)
    return dict(
        floor_pct=100 * covered.mean(),
        rooms=len(rooms),
        walls=len(ids),
        components=components,
        free_ends=2 * len(ids) - len(ends),
        weak_closures=sum(bool(w.get("unsupported_closure")) for w in graph["walls"]),
        orphan_openings=sum(o["host_wall_id"] not in ids for o in graph["openings"]),
        doors=sum(o["kind"] == "door" for o in graph["openings"]),
        windows=sum(o["kind"] == "window" for o in graph["openings"]),
    )


def evaluate(folder, spec, ref, cache):
    contract = json.loads((folder / "contract.json").read_text())
    if contract["input_hash"] != spec["input_hash"] or contract["scan"] != spec["scan"]:
        raise ValueError("Wrong scan identity")
    receipt = json.loads((folder / "receipt.json").read_text())
    if receipt["contract"] != contract or folder.name != f"r{contract['repeat']}":
        raise ValueError("Inconsistent run contract")
    prefix = folder / "debug" / f"level_{spec['level']}_topology"
    graph = json.loads(prefix.with_suffix(".json").read_text())
    if graph["level_id"] != spec["level"]:
        raise ValueError("Wrong level")
    rooms = graph["rooms"]
    if rooms and "exterior_xy" not in rooms[0]:
        rooms = json.loads(Path(str(prefix) + "_observer.json").read_text())["rooms"]
    row = topology(graph, rooms, ref["floor"])
    row.update(commit=contract["commit"], checkpoint=contract["checkpoint_hash"], export=False)
    paths = list((folder / "output").glob("*.ifc"))
    if not paths:
        return row
    if not receipt["complete"] or receipt["exit_code"] not in (0, 2):
        raise ValueError("Incomplete run with stale IFC")
    if len(paths) != 1:
        raise ValueError("Ambiguous IFC")
    qa = json.loads((folder / "output/qa_summary.json").read_text())
    v = qa["validation"]
    row["export"] = bool(qa["passed"] and v["schema_valid"] and v["geometry_roundtrip_valid"])
    if folder not in cache:
        cache[folder] = meshes(paths[0])
    row.update(geometry(cache[folder], spec, ref))
    return row


def compare(row, base):
    if "error" in row:
        return ["ERROR"]
    issues = []
    if base["export"] and not row["export"]:
        issues.append("export")
    for metric in ("floor_pct", "near5_pct", "near10_pct", "supported_pct"):
        if metric in base and (metric not in row or row[metric] < base[metric] - 2):
            issues.append(metric)
    for metric in ("median_mm", "p90_mm"):
        if metric in base and (metric not in row or row[metric] > base[metric] + 20):
            issues.append(metric)
    for metric in ("components", "free_ends", "orphan_openings", "weak_closures"):
        if row[metric] > base[metric]:
            issues.append(metric)
    for metric in ("rooms", "doors", "windows"):
        if row[metric] < base[metric]:
            issues.append(metric)
    if base["walls"] and not row["walls"]:
        issues.append("empty")
    return issues


def run(root, reference, repeat=1):
    hashes = {
        "manifest.json": "a68c90e8c6d98fa5d935c31a2480597e2ae7c23013f90586b1bdafb93a502a73",
        "baseline.json": "4426e4b074375ca41136ed5b9267a72e9b20110f746f4edf1c648273d55c58f4",
    }
    for name, digest in hashes.items():
        if hashlib.sha256((reference / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected benchmark version: {name}")
    specs = json.loads((reference / "manifest.json").read_text())
    if len(specs) != 11 or len({s["scan"] for s in specs.values()}) != 9:
        raise ValueError("Incomplete benchmark manifest")
    rows = {}
    cache = {}
    for key, spec in specs.items():
        folder = root / spec["scan"] / f"r{repeat}"
        path = reference / f"{key}.npz"
        if hashlib.sha256(path.read_bytes()).hexdigest() != spec["sha"]:
            raise ValueError(f"Reference mismatch {key}")
        try:
            with np.load(path) as data:
                rows[key] = evaluate(folder, spec, data, cache)
        except Exception as exc:
            rows[key] = dict(error=f"{type(exc).__name__}: {exc}")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--repeat", type=int, default=1)
    args = parser.parse_args()
    baseline = json.loads((args.reference / "baseline.json").read_text())
    rows = run(args.root, args.reference, args.repeat)
    if set(rows) != set(baseline):
        raise ValueError("Baseline inventory mismatch")
    for key, row in rows.items():
        row["flags"] = ",".join(compare(row, baseline[key]))
        for metric, value in baseline[key].items():
            if metric in row and type(value) in (int, float):
                row["delta_" + metric] = round(row[metric] - value, 4)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "levels.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["level", *sorted(set().union(*rows.values()))])
        writer.writeheader()
        for key, row in rows.items():
            writer.writerow(dict(level=key, **row))
    flagged = [k for k, v in rows.items() if v["flags"]]
    invalid = [k for k, v in rows.items() if not v.get("export")]
    result = dict(levels=len(rows), review=flagged, no_valid_export=invalid)
    (args.output / "summary.json").write_text(json.dumps(result, indent=2))
    print(result)
    if flagged:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
