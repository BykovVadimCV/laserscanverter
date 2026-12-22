from __future__ import annotations

import json
import logging
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from laserscanverter.contracts import (
    IFCValidationResult,
    IngestManifest,
    ParametricBIMArtifact,
    SemanticBEVBundle,
    WallFaceCandidate,
    WallSegment,
    WallTopologyGraph,
    wall_is_inferred_connector,
    wall_needs_review,
)

LOGGER = logging.getLogger(__name__)

WALL_QA_KEYS: tuple[str, ...] = (
    "WallID",
    "ThicknessSource",
    "FitRMSE_mm",
    "TileSupportFrac",
    "MeanEntropy",
    "IsExternal",
    "IsCurved",
)
OPENING_QA_KEYS: tuple[str, ...] = (
    "OpeningID",
    "HostWallID",
    "OpeningSource",
    "Confidence",
    "PanoramaCount",
)
WALL_AXIS_TOL_M: float = 0.001
SPACE_AREA_REL_TOL: float = 0.01


def _import_ifcopenshell_audit() -> tuple[Any, Any, Any, Any, Any, Any]:
    try:
        import ifcopenshell
        import ifcopenshell.geom as ifc_geom
        import ifcopenshell.util.element as util_element
        import ifcopenshell.util.geolocation as util_geolocation
        import ifcopenshell.util.placement as util_placement
        import ifcopenshell.validate as ifc_validate
    except ImportError as exc:
        raise ImportError(
            "ifcopenshell>=0.8.0 is required for IFC4 QA auditing; "
            "install via 'pip install laserscanverter[export]'"
        ) from exc
    return (
        ifcopenshell,
        ifc_validate,
        ifc_geom,
        util_element,
        util_placement,
        util_geolocation,
    )


def _check_brep_and_axis(ifc_model: Any) -> tuple[int, int]:
    """Return (brep_fallback_count, curved_wall_count_ifc)."""
    brep_count = 0
    curved_count = 0
    forbidden_types = {"Brep", "FacetedBrep", "Tessellation", "Clipping", "CSG"}
    forbidden_items = {
        "IfcFacetedBrep",
        "IfcTriangulatedFaceSet",
        "IfcPolygonalFaceSet",
        "IfcBooleanClippingResult",
    }

    for cls_name in ("IfcWall", "IfcSlab", "IfcSpace"):
        for product in ifc_model.by_type(cls_name):
            rep = getattr(product, "Representation", None)
            if rep is None or not rep.Representations:
                brep_count += 1
                continue
            has_body = False
            has_axis = False
            is_curved_wall = False
            for shape_rep in rep.Representations:
                ident = getattr(shape_rep, "RepresentationIdentifier", "")
                rep_type = getattr(shape_rep, "RepresentationType", "")
                if ident == "Body":
                    has_body = True
                    if rep_type != "SweptSolid" or rep_type in forbidden_types:
                        brep_count += 1
                    for geom_entity in shape_rep.Items or ():
                        if geom_entity.is_a() in forbidden_items or not geom_entity.is_a(
                            "IfcExtrudedAreaSolid"
                        ):
                            brep_count += 1
                elif ident == "Axis" and cls_name == "IfcWall":
                    has_axis = True
                    if rep_type != "Curve2D":
                        brep_count += 1
                    for geom_entity in shape_rep.Items or ():
                        if geom_entity.is_a("IfcTrimmedCurve"):
                            is_curved_wall = True
                        elif not geom_entity.is_a("IfcPolyline"):
                            brep_count += 1
            if not has_body:
                brep_count += 1
            if cls_name == "IfcWall":
                if not has_axis:
                    brep_count += 1
                if is_curved_wall:
                    curved_count += 1
    return brep_count, curved_count


def _check_qa_psets(ifc_model: Any, util_element: Any) -> int:
    missing = 0
    for wall_el in ifc_model.by_type("IfcWall"):
        pset = util_element.get_pset(wall_el, "Pset_LaserScanverterQA")
        if not _pset_has_valid_keys(pset, WALL_QA_KEYS):
            missing += 1
    for cls_name in ("IfcOpeningElement", "IfcDoor", "IfcWindow"):
        for product in ifc_model.by_type(cls_name):
            pset = util_element.get_pset(product, "Pset_LaserScanverterQA")
            if not _pset_has_valid_keys(pset, OPENING_QA_KEYS):
                missing += 1
    return missing


def _pset_has_valid_keys(pset: dict[str, Any] | None, required_keys: tuple[str, ...]) -> bool:
    if not pset:
        return False
    for key in required_keys:
        if key not in pset:
            return False
        prop = pset[key]
        if isinstance(prop, float) and not math.isfinite(prop):
            return False
    return True


def _check_orphan_fillings(ifc_model: Any) -> int:
    orphans = 0
    for cls_name in ("IfcDoor", "IfcWindow"):
        for filling in ifc_model.by_type(cls_name):
            fills_rels = getattr(filling, "FillsVoids", None) or ()
            if not fills_rels:
                orphans += 1
                continue
            linked_valid = False
            for rel in fills_rels:
                opening = getattr(rel, "RelatingOpeningElement", None)
                if opening is not None and (getattr(opening, "VoidsElements", None) or ()):
                    linked_valid = True
                    break
            if not linked_valid:
                orphans += 1
    return orphans


def _count_stair_voids(ifc_model: Any) -> int:
    count = 0
    for opening in ifc_model.by_type("IfcOpeningElement"):
        voids_rels = getattr(opening, "VoidsElements", None) or ()
        for rel in voids_rels:
            host = getattr(rel, "RelatingBuildingElement", None)
            if host is not None and host.is_a("IfcSlab"):
                name = str(getattr(opening, "Name", "") or "")
                if name.startswith("StairwellVoid"):
                    count += 1
    return count


def _eval_wall_axis_world(
    wall_el: Any,
    util_placement: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Analytically evaluate a wall's Plan/Axis (start, mid, end) in world metres."""
    rep = getattr(wall_el, "Representation", None)
    if rep is None:
        return None
    axis_rep = None
    for shape_rep in rep.Representations or ():
        if getattr(shape_rep, "RepresentationIdentifier", "") == "Axis":
            axis_rep = shape_rep
            break
    if axis_rep is None or not axis_rep.Items:
        return None
    curve = axis_rep.Items[0]
    mat = np.asarray(util_placement.get_local_placement(wall_el.ObjectPlacement), dtype=np.float64)

    def to_world(local_xy: tuple[float, float]) -> np.ndarray:
        vec = np.array([local_xy[0], local_xy[1], 0.0, 1.0], dtype=np.float64)
        return (mat @ vec)[:3]

    if curve.is_a("IfcPolyline"):
        pts = [pt.Coordinates for pt in curve.Points]
        if len(pts) < 2:
            return None
        p_start = to_world((float(pts[0][0]), float(pts[0][1])))
        p_end = to_world((float(pts[-1][0]), float(pts[-1][1])))
        p_mid = 0.5 * (p_start + p_end)
        return p_start, p_mid, p_end

    if curve.is_a("IfcTrimmedCurve") and curve.BasisCurve.is_a("IfcCircle"):
        circle = curve.BasisCurve
        radius = float(circle.Radius)
        t1 = float(curve.Trim1[0].wrappedValue)
        t2 = float(curve.Trim2[0].wrappedValue)
        sense = bool(curve.SenseAgreement)
        two_pi = 2.0 * math.pi
        if sense:
            sweep = (t2 - t1) % two_pi
            t_mid = t1 + 0.5 * sweep
        else:
            sweep = (t1 - t2) % two_pi
            t_mid = t1 - 0.5 * sweep
        p_start = to_world((radius * math.cos(t1), radius * math.sin(t1)))
        p_mid = to_world((radius * math.cos(t_mid), radius * math.sin(t_mid)))
        p_end = to_world((radius * math.cos(t2), radius * math.sin(t2)))
        return p_start, p_mid, p_end

    return None


def _expected_wall_endpoints_and_mid(
    wall: WallSegment,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    z_bot = float(wall.z_bottom_m)
    p1 = np.array([wall.p1_xy[0], wall.p1_xy[1], z_bot], dtype=np.float64)
    p2 = np.array([wall.p2_xy[0], wall.p2_xy[1], z_bot], dtype=np.float64)
    if wall.arc_radius_m is None:
        return p1, 0.5 * (p1 + p2), p2
    cx, cy = float(wall.arc_center_xy[0]), float(wall.arc_center_xy[1])  # type: ignore[index]
    radius = float(wall.arc_radius_m)
    a1 = math.atan2(wall.p1_xy[1] - cy, wall.p1_xy[0] - cx)
    a2 = math.atan2(wall.p2_xy[1] - cy, wall.p2_xy[0] - cx)
    two_pi = 2.0 * math.pi
    if wall.arc_ccw:
        sweep = (a2 - a1) % two_pi
        a_mid = a1 + 0.5 * sweep
    else:
        sweep = (a1 - a2) % two_pi
        a_mid = a1 - 0.5 * sweep
    p_mid = np.array([cx + radius * math.cos(a_mid), cy + radius * math.sin(a_mid), z_bot])
    return p1, p_mid, p2


def _compute_space_floor_area_geom(space_el: Any, ifc_geom: Any) -> float | None:
    settings = ifc_geom.settings()
    try:
        shape = ifc_geom.create_shape(settings, space_el)
    except RuntimeError:
        return None
    verts = np.asarray(shape.geometry.verts, dtype=np.float64).reshape(-1, 3)
    faces = np.asarray(shape.geometry.faces, dtype=np.int64).reshape(-1, 3)
    if len(verts) == 0 or len(faces) == 0:
        return None
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    norms = np.linalg.norm(cross, axis=1)
    valid = norms > 1e-12
    if not np.any(valid):
        return None
    nz = cross[valid, 2] / norms[valid]
    # Bottom faces have outward normal pointing down (nz < -0.9)
    bottom_area = 0.5 * float(np.sum(norms[valid][nz < -0.9]))
    if bottom_area > 1e-6:
        return bottom_area
    top_area = 0.5 * float(np.sum(norms[valid][nz > 0.9]))
    return top_area if top_area > 1e-6 else None


def _run_roundtrip_geometry_audit(
    ifc_model: Any,
    graphs: tuple[WallTopologyGraph, ...],
    ifc_geom: Any,
    util_element: Any,
    util_placement: Any,
) -> tuple[bool, float, float, tuple[str, ...]]:
    """Verify IFC geometry round-trips cleanly against Tier 4 WallTopologyGraphs."""
    errors: list[str] = []
    max_wall_err = 0.0
    max_space_rel_err = 0.0

    from laserscanverter.contracts import OpeningElement
    from laserscanverter.export.ifc4_archicad import compute_clear_room_geometry

    # Map expected objects by (storey_name, id/name)
    wall_by_key: dict[tuple[str, int], WallSegment] = {}
    opening_by_key: dict[tuple[str, int], OpeningElement] = {}
    room_by_key: dict[tuple[str, str], list[tuple[float, np.ndarray, tuple[np.ndarray, ...]]]] = {}
    for graph in graphs:
        storey_label = graph.label or f"L{graph.level_id + 1}"
        for wall in graph.walls:
            w_key = (storey_label, int(wall.wall_id))
            if w_key in wall_by_key:
                errors.append(f"Expected graph duplicate WallID {wall.wall_id} on {storey_label}")
            wall_by_key[w_key] = wall
        for op in graph.openings:
            o_key = (storey_label, int(op.opening_id))
            if o_key in opening_by_key:
                errors.append(
                    f"Expected graph duplicate OpeningID {op.opening_id} on {storey_label}"
                )
            opening_by_key[o_key] = op
        for room in graph.rooms:
            room_name = room.name or f"Room_{graph.level_id}_{room.room_id}"
            clear_ext, clear_holes, net_area_m2, _ = compute_clear_room_geometry(room, graph.walls)
            room_by_key.setdefault((storey_label, room_name), []).append(
                (float(net_area_m2), clear_ext, clear_holes)
            )

    axis_world_by_ifc_id: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    seen_walls: set[tuple[str, int]] = set()

    for wall_el in ifc_model.by_type("IfcWall"):
        pset = util_element.get_pset(wall_el, "Pset_LaserScanverterQA") or {}
        wall_id = pset.get("WallID")
        container = util_element.get_container(wall_el)
        storey_name = str(getattr(container, "Name", "") or "")
        axis_pts = _eval_wall_axis_world(wall_el, util_placement)
        if axis_pts is None:
            errors.append(f"Wall {wall_el.Name}: missing or unreadable Plan/Axis curve")
            continue
        axis_world_by_ifc_id[wall_el.id()] = axis_pts
        if wall_id is None:
            errors.append(f"Wall {wall_el.Name}: missing WallID in Pset_LaserScanverterQA")
            continue
        w_key = (storey_name, int(wall_id))
        if w_key not in wall_by_key:
            errors.append(f"Unexpected extra IfcWall {wall_el.Name} ({storey_name}, id={wall_id})")
            continue
        if w_key in seen_walls:
            errors.append(f"Duplicate IfcWall {wall_el.Name} ({storey_name}, id={wall_id})")
            continue
        seen_walls.add(w_key)
        expected = wall_by_key[w_key]
        exp_p1, exp_mid, exp_p2 = _expected_wall_endpoints_and_mid(expected)
        got_p1, got_mid, got_p2 = axis_pts

        # Allow p1<->p2 reversal on normalized CW curved walls, while midpoint MUST match
        err_direct = max(
            float(np.linalg.norm(got_p1 - exp_p1)),
            float(np.linalg.norm(got_p2 - exp_p2)),
            float(np.linalg.norm(got_mid - exp_mid)),
        )
        err_flipped = max(
            float(np.linalg.norm(got_p1 - exp_p2)),
            float(np.linalg.norm(got_p2 - exp_p1)),
            float(np.linalg.norm(got_mid - exp_mid)),
        )
        wall_err = err_flipped if (expected.arc_ccw is False) else err_direct
        max_wall_err = max(max_wall_err, wall_err)
        if wall_err > WALL_AXIS_TOL_M:
            errors.append(
                f"Wall {wall_el.Name} axis round-trip error {wall_err * 1000.0:.2f} mm > 1.0 mm"
            )

    for missing_w in sorted(set(wall_by_key) - seen_walls):
        errors.append(f"Missing expected IfcWall on {missing_w[0]} (WallID={missing_w[1]})")

    # Verify IfcRelConnectsPathElements ATSTART/ATEND match Tier 4 WallJunction world endpoints
    junction_lookup: dict[tuple[str, int, int], list[tuple[str, str]]] = {}
    for graph in graphs:
        storey_label = graph.label or f"L{graph.level_id + 1}"
        for junc in graph.junctions:
            junction_lookup.setdefault(
                (storey_label, int(junc.wall_a_id), int(junc.wall_b_id)), []
            ).append((junc.end_a, junc.end_b))

    for rel in ifc_model.by_type("IfcRelConnectsPathElements"):
        el_a = rel.RelatingElement
        el_b = rel.RelatedElement
        if el_a.id() not in axis_world_by_ifc_id or el_b.id() not in axis_world_by_ifc_id:
            errors.append("IfcRelConnectsPathElements references wall without valid axis")
            continue
        pset_a = util_element.get_pset(el_a, "Pset_LaserScanverterQA") or {}
        pset_b = util_element.get_pset(el_b, "Pset_LaserScanverterQA") or {}
        wid_a = pset_a.get("WallID")
        wid_b = pset_b.get("WallID")
        storey_name = str(getattr(util_element.get_container(el_a), "Name", "") or "")
        if wid_a is None or wid_b is None:
            errors.append("IfcRelConnectsPathElements references wall missing WallID")
            continue
        t4_ends = junction_lookup.get((storey_name, int(wid_a), int(wid_b)))
        if not t4_ends:
            errors.append(
                f"Unexpected extra IfcRelConnectsPathElements on {storey_name} ({wid_a}->{wid_b})"
            )
            continue
        exp_end_a, exp_end_b = t4_ends.pop(0)
        a_start, _, a_end = axis_world_by_ifc_id[el_a.id()]
        b_start, _, b_end = axis_world_by_ifc_id[el_b.id()]
        seg_a = wall_by_key.get((storey_name, int(wid_a)))
        seg_b = wall_by_key.get((storey_name, int(wid_b)))
        if seg_a is not None and rel.RelatingConnectionType in ("ATSTART", "ATEND"):
            got_a = a_start[:2] if rel.RelatingConnectionType == "ATSTART" else a_end[:2]
            exp_a = np.array(seg_a.p1_xy if exp_end_a == "ATSTART" else seg_a.p2_xy)
            err_a = float(np.linalg.norm(got_a - exp_a))
            if err_a > WALL_AXIS_TOL_M:
                errors.append(
                    f"Junction {el_a.Name}({rel.RelatingConnectionType}) endpoint error "
                    f"{err_a * 1000.0:.2f} mm > 1.0 mm"
                )
        if seg_b is not None and rel.RelatedConnectionType in ("ATSTART", "ATEND"):
            got_b = b_start[:2] if rel.RelatedConnectionType == "ATSTART" else b_end[:2]
            exp_b = np.array(seg_b.p1_xy if exp_end_b == "ATSTART" else seg_b.p2_xy)
            err_b = float(np.linalg.norm(got_b - exp_b))
            if err_b > WALL_AXIS_TOL_M:
                errors.append(
                    f"Junction {el_b.Name}({rel.RelatedConnectionType}) endpoint error "
                    f"{err_b * 1000.0:.2f} mm > 1.0 mm"
                )

    for j_key, rem in sorted(junction_lookup.items()):
        for _ in rem:
            errors.append(
                f"Missing expected IfcRelConnectsPathElements on {j_key[0]} "
                f"({j_key[1]}->{j_key[2]})"
            )

    # Verify wall-hosted IfcOpeningElement parity + host, width, sill, head, and overcut depth
    seen_openings: set[tuple[str, int]] = set()
    for opening_el in ifc_model.by_type("IfcOpeningElement"):
        voids_rels = getattr(opening_el, "VoidsElements", None) or ()
        for rel in voids_rels:
            host = getattr(rel, "RelatingBuildingElement", None)
            if host is None or not host.is_a("IfcWall"):
                continue
            host_pset = util_element.get_pset(host, "Pset_LaserScanverterQA") or {}
            wall_id = host_pset.get("WallID")
            op_pset = util_element.get_pset(opening_el, "Pset_LaserScanverterQA") or {}
            op_id = op_pset.get("OpeningID")
            pset_host_id = op_pset.get("HostWallID")
            container = util_element.get_container(host)
            storey_name = str(getattr(container, "Name", "") or "")
            if op_id is None:
                errors.append(f"Opening {opening_el.Name}: missing OpeningID in QA pset")
                continue
            o_key = (storey_name, int(op_id))
            if o_key not in opening_by_key:
                errors.append(
                    f"Unexpected extra IfcOpeningElement {opening_el.Name} "
                    f"({storey_name}, OpeningID={op_id})"
                )
                continue
            if o_key in seen_openings:
                errors.append(
                    f"Duplicate IfcOpeningElement {opening_el.Name} "
                    f"({storey_name}, OpeningID={op_id})"
                )
                continue
            seen_openings.add(o_key)
            exp_op = opening_by_key[o_key]
            if wall_id is None or int(wall_id) != int(exp_op.host_wall_id):
                errors.append(
                    f"Opening {opening_el.Name}: host WallID {wall_id} != expected "
                    f"{exp_op.host_wall_id}"
                )
                continue
            if pset_host_id is not None and int(pset_host_id) != int(exp_op.host_wall_id):
                errors.append(
                    f"Opening {opening_el.Name}: QA HostWallID {pset_host_id} != expected "
                    f"{exp_op.host_wall_id}"
                )
            wall_seg = wall_by_key.get((storey_name, int(wall_id)))
            rep = getattr(opening_el, "Representation", None)
            if rep is None or not rep.Representations:
                errors.append(f"Opening {opening_el.Name}: missing Body representation")
                continue
            solid = rep.Representations[0].Items[0]
            pts = [pt.Coordinates for pt in solid.SweptArea.OuterCurve.Points]
            xs = [float(pt[0]) for pt in pts]
            ys = [float(pt[1]) for pt in pts]
            width_x = max(xs) - min(xs)
            depth_y = max(ys) - min(ys)
            height_z = float(solid.Depth)
            op_mat = np.asarray(
                util_placement.get_local_placement(opening_el.ObjectPlacement), dtype=np.float64
            )
            host_mat = np.asarray(
                util_placement.get_local_placement(host.ObjectPlacement), dtype=np.float64
            )
            got_sill_z = float(op_mat[2, 3])
            got_head_z = got_sill_z + height_z
            exp_w = float(exp_op.u_end_m - exp_op.u_start_m)
            if abs(width_x - exp_w) > WALL_AXIS_TOL_M:
                errors.append(
                    f"Opening {opening_el.Name}: width {width_x:.4f} m != expected {exp_w:.4f} m"
                )
            if abs(got_sill_z - float(exp_op.z_sill_m)) > WALL_AXIS_TOL_M:
                errors.append(
                    f"Opening {opening_el.Name}: sill Z {got_sill_z:.4f} m != expected "
                    f"{exp_op.z_sill_m:.4f} m"
                )
            if abs(got_head_z - float(exp_op.z_head_m)) > WALL_AXIS_TOL_M:
                errors.append(
                    f"Opening {opening_el.Name}: head Z {got_head_z:.4f} m != expected "
                    f"{exp_op.z_head_m:.4f} m"
                )
            if wall_seg is not None and wall_seg.arc_radius_m is None:
                rel_mat = np.linalg.inv(host_mat) @ op_mat
                got_u_start = float(rel_mat[0, 3]) + min(xs)
                got_u_end = float(rel_mat[0, 3]) + max(xs)
                got_v_mid = float(rel_mat[1, 3]) + 0.5 * (min(ys) + max(ys))
                if (
                    abs(got_u_start - float(exp_op.u_start_m)) > WALL_AXIS_TOL_M
                    or abs(got_u_end - float(exp_op.u_end_m)) > WALL_AXIS_TOL_M
                    or abs(got_v_mid) > WALL_AXIS_TOL_M
                ):
                    errors.append(
                        f"Opening {opening_el.Name}: host-local placement "
                        f"u=[{got_u_start:.4f},{got_u_end:.4f}] v={got_v_mid:.4f} != expected "
                        f"u=[{exp_op.u_start_m:.4f},{exp_op.u_end_m:.4f}] v=0"
                    )
            if wall_seg is not None and depth_y <= wall_seg.thickness_m + 1e-4:
                errors.append(
                    f"Opening {opening_el.Name}: depth {depth_y:.3f} m <= wall thickness "
                    f"{wall_seg.thickness_m:.3f} m"
                )

    for missing_o in sorted(set(opening_by_key) - seen_openings):
        errors.append(
            f"Missing expected IfcOpeningElement on {missing_o[0]} (OpeningID={missing_o[1]})"
        )

    # Verify IfcDoor and IfcWindow parity + host, dimensions, and placement vs opening cut
    for ifc_cls, exp_kind in (("IfcDoor", "door"), ("IfcWindow", "window")):
        expected_fillings = {k: op for k, op in opening_by_key.items() if op.kind == exp_kind}
        seen_fillings: set[tuple[str, int]] = set()
        for fill_el in ifc_model.by_type(ifc_cls):
            f_pset = util_element.get_pset(fill_el, "Pset_LaserScanverterQA") or {}
            op_id = f_pset.get("OpeningID")
            host_id = f_pset.get("HostWallID")
            container = util_element.get_container(fill_el)
            storey_name = str(getattr(container, "Name", "") or "")
            if op_id is None:
                errors.append(f"{ifc_cls} {fill_el.Name}: missing OpeningID in QA pset")
                continue
            f_key = (storey_name, int(op_id))
            if f_key not in expected_fillings:
                errors.append(
                    f"Unexpected extra {ifc_cls} {fill_el.Name} ({storey_name}, OpeningID={op_id})"
                )
                continue
            if f_key in seen_fillings:
                errors.append(
                    f"Duplicate {ifc_cls} {fill_el.Name} ({storey_name}, OpeningID={op_id})"
                )
                continue
            seen_fillings.add(f_key)
            exp_op = expected_fillings[f_key]
            if host_id is None or int(host_id) != int(exp_op.host_wall_id):
                errors.append(
                    f"{ifc_cls} {fill_el.Name}: HostWallID {host_id} != expected "
                    f"{exp_op.host_wall_id}"
                )
            exp_w = float(exp_op.u_end_m - exp_op.u_start_m)
            exp_h = float(exp_op.z_head_m - exp_op.z_sill_m)
            got_w = float(getattr(fill_el, "OverallWidth", 0.0) or 0.0)
            got_h = float(getattr(fill_el, "OverallHeight", 0.0) or 0.0)
            if abs(got_w - exp_w) > WALL_AXIS_TOL_M or abs(got_h - exp_h) > WALL_AXIS_TOL_M:
                errors.append(
                    f"{ifc_cls} {fill_el.Name}: size ({got_w:.4f}, {got_h:.4f}) != expected "
                    f"({exp_w:.4f}, {exp_h:.4f})"
                )
            fills_rels = getattr(fill_el, "FillsVoids", None) or ()
            if fills_rels:
                rel_op = getattr(fills_rels[0], "RelatingOpeningElement", None)
                if rel_op is not None and rel_op.ObjectPlacement is not None:
                    op_mat = np.asarray(
                        util_placement.get_local_placement(rel_op.ObjectPlacement), dtype=np.float64
                    )
                    fill_mat = np.asarray(
                        util_placement.get_local_placement(fill_el.ObjectPlacement),
                        dtype=np.float64,
                    )
                    rel_f = np.linalg.inv(op_mat) @ fill_mat
                    wall_seg = wall_by_key.get((storey_name, int(exp_op.host_wall_id)))
                    exp_y = -0.5 * float(wall_seg.thickness_m) if wall_seg is not None else 0.0
                    if (
                        abs(float(rel_f[0, 3])) > WALL_AXIS_TOL_M
                        or abs(float(rel_f[2, 3])) > WALL_AXIS_TOL_M
                        or (wall_seg is not None and abs(float(rel_f[1, 3]) - exp_y) > 0.005)
                    ):
                        errors.append(
                            f"{ifc_cls} {fill_el.Name}: placement offset "
                            f"({rel_f[0, 3]:.4f}, {rel_f[1, 3]:.4f}, {rel_f[2, 3]:.4f}) "
                            "misaligned with opening cut"
                        )
        for missing_f in sorted(set(expected_fillings) - seen_fillings):
            errors.append(
                f"Missing expected {ifc_cls} on {missing_f[0]} (OpeningID={missing_f[1]})"
            )

    # Verify IfcSpace parity, triangulated floor area, and world-space footprint placement
    try:
        from shapely.geometry import Polygon as ShPolygon
        from shapely.ops import unary_union as sh_unary_union

        has_shapely = True
    except ImportError:
        has_shapely = False

    def _curve_pts_h(curve: Any) -> np.ndarray:
        if curve.is_a("IfcIndexedPolyCurve"):
            coords = curve.Points.CoordList
            return np.array(
                [(float(pt[0]), float(pt[1]), 0.0, 1.0) for pt in coords],
                dtype=np.float64,
            )
        return np.array(
            [(float(p.Coordinates[0]), float(p.Coordinates[1]), 0.0, 1.0) for p in curve.Points],
            dtype=np.float64,
        )

    for space_el in ifc_model.by_type("IfcSpace"):
        parent = util_element.get_aggregate(space_el)
        storey_name = str(getattr(parent, "Name", "") or "")
        room_key = (storey_name, str(space_el.Name or ""))
        expected_list = room_by_key.get(room_key)
        if not expected_list:
            errors.append(
                f"Unexpected or duplicate IfcSpace {space_el.Name} on storey '{storey_name}'"
            )
            continue
        got_area = _compute_space_floor_area_geom(space_el, ifc_geom)
        if got_area is None:
            errors.append(f"IfcSpace {space_el.Name}: failed to tessellate via ifcopenshell.geom")
            continue
        best_idx = min(range(len(expected_list)), key=lambda i: abs(got_area - expected_list[i][0]))
        expected_area, exp_ext, exp_holes = expected_list.pop(best_idx)
        if expected_area <= 1e-4:
            continue
        rel_err = abs(got_area - expected_area) / expected_area
        max_space_rel_err = max(max_space_rel_err, rel_err)
        if rel_err > SPACE_AREA_REL_TOL:
            errors.append(
                f"IfcSpace {space_el.Name}: area {got_area:.3f} m2 vs expected "
                f"{expected_area:.3f} m2 (rel_err={rel_err:.4f} > 0.01)"
            )
        if has_shapely and space_el.ObjectPlacement is not None:
            sp_mat = np.asarray(
                util_placement.get_local_placement(space_el.ObjectPlacement), dtype=np.float64
            )
            sp_rep = getattr(space_el, "Representation", None)
            if sp_rep and sp_rep.Representations:
                sp_solid = sp_rep.Representations[0].Items[0]
                prof = getattr(sp_solid, "SweptArea", None)
                if prof is not None and prof.is_a("IfcArbitraryClosedProfileDef"):
                    local_pts = _curve_pts_h(prof.OuterCurve)
                    world_pts = (local_pts @ sp_mat.T)[:, :2]
                    got_holes_w: list[list[tuple[float, float]]] = []
                    if prof.is_a("IfcArbitraryProfileDefWithVoids") and prof.InnerCurves:
                        for ic in prof.InnerCurves:
                            hp = _curve_pts_h(ic)
                            got_holes_w.append([tuple(pt) for pt in (hp @ sp_mat.T)[:, :2]])
                    got_poly = ShPolygon(world_pts.tolist(), got_holes_w).buffer(0.0)
                    exp_poly = ShPolygon(exp_ext.tolist(), [h.tolist() for h in exp_holes]).buffer(
                        0.0
                    )
                    sym_diff = float(got_poly.symmetric_difference(exp_poly).area)
                    if sym_diff > max(0.02 * expected_area, 0.02):
                        errors.append(
                            f"IfcSpace {space_el.Name}: world footprint symmetric difference "
                            f"{sym_diff:.3f} m2 exceeds tolerance"
                        )

    for room_key, rem_items in sorted(room_by_key.items()):
        for rem_a, _, _ in rem_items:
            errors.append(
                f"Missing expected IfcSpace '{room_key[1]}' on storey '{room_key[0]}' "
                f"(expected net area {rem_a:.3f} m2)"
            )

    # Verify IfcSlab top/bottom tessellated faces match 2D profile minus voids within 0.01 m2
    if has_shapely:
        slab_settings = ifc_geom.settings()
        for slab_el in ifc_model.by_type("IfcSlab"):
            rep = getattr(slab_el, "Representation", None)
            if rep is None or not rep.Representations:
                continue
            solid = rep.Representations[0].Items[0]
            prof = getattr(solid, "SweptArea", None)
            if prof is None or not prof.is_a("IfcArbitraryClosedProfileDef"):
                continue
            sl_mat = np.asarray(
                util_placement.get_local_placement(slab_el.ObjectPlacement), dtype=np.float64
            )
            pts_l = _curve_pts_h(prof.OuterCurve)
            holes_l: list[list[tuple[float, float]]] = []
            if prof.is_a("IfcArbitraryProfileDefWithVoids") and prof.InnerCurves:
                for ic in prof.InnerCurves:
                    hp = _curve_pts_h(ic)
                    holes_l.append([tuple(pt) for pt in (hp @ sl_mat.T)[:, :2]])
            prof_poly = ShPolygon((pts_l @ sl_mat.T)[:, :2].tolist(), holes_l).buffer(0.0)
            for vrel in getattr(slab_el, "HasOpenings", None) or ():
                vel = getattr(vrel, "RelatedOpeningElement", None)
                if vel is None or not getattr(vel, "Representation", None):
                    continue
                v_solid = vel.Representation.Representations[0].Items[0]
                v_prof = getattr(v_solid, "SweptArea", None)
                if v_prof is not None and v_prof.is_a("IfcArbitraryClosedProfileDef"):
                    v_mat = np.asarray(
                        util_placement.get_local_placement(vel.ObjectPlacement), dtype=np.float64
                    )
                    vp = _curve_pts_h(v_prof.OuterCurve)
                    prof_poly = prof_poly.difference(
                        ShPolygon((vp @ v_mat.T)[:, :2].tolist()).buffer(0.0)
                    )
            try:
                shape = ifc_geom.create_shape(slab_settings, slab_el)
            except RuntimeError:
                errors.append(f"IfcSlab {slab_el.Name}: failed to tessellate")
                continue
            verts = np.asarray(shape.geometry.verts, dtype=np.float64).reshape(-1, 3)
            faces = np.asarray(shape.geometry.faces, dtype=np.int64).reshape(-1, 3)
            if len(verts) == 0 or len(faces) == 0:
                continue
            verts_h = np.hstack([verts, np.ones((len(verts), 1), dtype=np.float64)])
            verts_w = (verts_h @ sl_mat.T)[:, :3]
            v0, v1, v2 = verts_w[faces[:, 0]], verts_w[faces[:, 1]], verts_w[faces[:, 2]]
            cross = np.cross(v1 - v0, v2 - v0)
            norms = np.linalg.norm(cross, axis=1)
            valid = norms > 1e-12
            nz = np.zeros(len(faces), dtype=np.float64)
            nz[valid] = cross[valid, 2] / norms[valid]
            for face_lbl, mask in (("top", nz > 0.9), ("bottom", nz < -0.9)):
                tri_polys = [
                    ShPolygon(
                        [
                            (float(verts_w[f[0], 0]), float(verts_w[f[0], 1])),
                            (float(verts_w[f[1], 0]), float(verts_w[f[1], 1])),
                            (float(verts_w[f[2], 0]), float(verts_w[f[2], 1])),
                        ]
                    )
                    for f in faces[mask]
                ]
                if not tri_polys:
                    continue
                mesh_face = sh_unary_union(tri_polys).buffer(0.0)
                sym_err = float(mesh_face.symmetric_difference(prof_poly).area)
                if sym_err > 0.01:
                    errors.append(
                        f"IfcSlab {slab_el.Name} {face_lbl} face mismatch "
                        f"{sym_err:.4f} m2 > 0.01 m2"
                    )

    return len(errors) == 0, max_wall_err, max_space_rel_err, tuple(errors)


def _check_georeferencing(
    ifc_model: Any,
    manifest: IngestManifest,
    util_placement: Any,
    util_geolocation: Any,
) -> bool:
    shift = manifest.coord_frame.local_origin_shift
    needs_geo = any(abs(float(coord)) > 0.0 for coord in shift)

    # Confirm IfcSite stays at local (0, 0, 0)
    for site in ifc_model.by_type("IfcSite"):
        if site.ObjectPlacement is not None:
            mat = np.asarray(
                util_placement.get_local_placement(site.ObjectPlacement), dtype=np.float64
            )
            if float(np.linalg.norm(mat[:3, 3])) > 1e-6:
                return False

    if not needs_geo:
        return True

    map_convs = ifc_model.by_type("IfcMapConversion")
    if not map_convs:
        return False
    conv = map_convs[0]
    global_mat = util_geolocation.local2global(
        np.eye(4, dtype=np.float64),
        float(conv.Eastings),
        float(conv.Northings),
        float(conv.OrthogonalHeight),
        float(conv.XAxisAbscissa or 1.0),
        float(conv.XAxisOrdinate or 0.0),
        float(conv.Scale or 1.0),
    )
    expected = np.array([float(shift[0]), float(shift[1]), float(shift[2])], dtype=np.float64)
    return bool(np.max(np.abs(np.asarray(global_mat, dtype=np.float64)[:3, 3] - expected)) <= 1e-6)


def audit_ifc_export(
    ifc_path: Path | str,
    graphs: tuple[WallTopologyGraph, ...],
    manifest: IngestManifest,
    *,
    stair_voids_by_level: dict[int, tuple[np.ndarray, ...]] | None = None,
) -> IFCValidationResult:
    """Validate an exported IFC4 file against EXPRESS rules, Archicad DTV invariants, and Tier 4."""
    path = Path(ifc_path)
    if not path.is_file():
        raise FileNotFoundError(f"IFC file not found: {path}")

    (
        ifcopenshell,
        ifc_validate,
        ifc_geom,
        util_element,
        util_placement,
        util_geolocation,
    ) = _import_ifcopenshell_audit()

    ifc_model = ifcopenshell.open(str(path))
    logger = ifc_validate.json_logger()
    ifc_validate.validate(ifc_model, logger, express_rules=True)
    express_errors = tuple(
        json.dumps(stmt, default=str) if isinstance(stmt, dict) else str(stmt)
        for stmt in logger.statements
    )
    schema_valid = len(express_errors) == 0

    brep_fallback_count, curved_wall_count_ifc = _check_brep_and_axis(ifc_model)
    missing_qa_pset_count = _check_qa_psets(ifc_model, util_element)
    orphan_filling_count = _check_orphan_fillings(ifc_model)
    stair_void_count_ifc = _count_stair_voids(ifc_model)
    georeference_valid = _check_georeferencing(
        ifc_model, manifest, util_placement, util_geolocation
    )
    geom_ok, max_wall_err, max_space_rel_err, geom_errors = _run_roundtrip_geometry_audit(
        ifc_model, graphs, ifc_geom, util_element, util_placement
    )

    wall_expected = sum(len(g.walls) for g in graphs)
    junction_expected = sum(len(g.junctions) for g in graphs)
    wall_openings_expected = sum(len(g.openings) for g in graphs)
    door_expected = sum(1 for g in graphs for op in g.openings if op.kind == "door")
    window_expected = sum(1 for g in graphs for op in g.openings if op.kind == "window")
    space_expected = sum(len(g.rooms) for g in graphs)

    recon_issues: list[str] = []
    for g in graphs:
        lbl = g.label or f"L{g.level_id + 1}"
        if "EMPTY_ARRANGEMENT" in g.warnings:
            recon_issues.append(f"{lbl}: EMPTY_ARRANGEMENT (no closed DCEL cells formed)")
        if "INCOMPLETE_ROOM_CLOSURE" in g.warnings:
            recon_issues.append(f"{lbl}: INCOMPLETE_ROOM_CLOSURE (partial open-bay walls retained)")
        if len(g.walls) == 0:
            recon_issues.append(f"{lbl}: 0 walls reconstructed")
        if len(g.rooms) == 0:
            recon_issues.append(f"{lbl}: 0 rooms reconstructed")
    reconstruction_complete = len(recon_issues) == 0

    return IFCValidationResult(
        schema_valid=schema_valid,
        express_errors=express_errors,
        wall_count_expected=wall_expected,
        wall_count_ifc=len(ifc_model.by_type("IfcWall")),
        curved_wall_count_ifc=curved_wall_count_ifc,
        junction_count_expected=junction_expected,
        junction_count_ifc=len(ifc_model.by_type("IfcRelConnectsPathElements")),
        opening_count_expected=wall_openings_expected,
        opening_count_ifc=sum(
            1
            for op in ifc_model.by_type("IfcOpeningElement")
            if getattr(op, "VoidsElements", None)
            and op.VoidsElements[0].RelatingBuildingElement.is_a("IfcWall")
        ),
        door_count_expected=door_expected,
        door_count_ifc=len(ifc_model.by_type("IfcDoor")),
        window_count_expected=window_expected,
        window_count_ifc=len(ifc_model.by_type("IfcWindow")),
        slab_count_ifc=len(ifc_model.by_type("IfcSlab")),
        stair_void_count_ifc=stair_void_count_ifc,
        space_count_expected=space_expected,
        space_count_ifc=len(ifc_model.by_type("IfcSpace")),
        brep_fallback_count=brep_fallback_count,
        missing_qa_pset_count=missing_qa_pset_count,
        orphan_filling_count=orphan_filling_count,
        georeference_valid=georeference_valid,
        geometry_roundtrip_valid=geom_ok,
        max_wall_axis_err_m=max_wall_err,
        max_space_area_rel_err=max_space_rel_err,
        geometry_errors=geom_errors,
        reconstruction_complete=reconstruction_complete,
        reconstruction_issues=tuple(recon_issues),
    )


def audit_ifc_file_only(ifc_path: Path | str) -> IFCValidationResult:
    """Run standalone EXPRESS, editability, and QA-pset audit on any .ifc file."""
    path = Path(ifc_path)
    if not path.is_file():
        raise FileNotFoundError(f"IFC file not found: {path}")

    ifcopenshell, ifc_validate, _, util_element, util_placement, _ = _import_ifcopenshell_audit()
    ifc_model = ifcopenshell.open(str(path))
    logger = ifc_validate.json_logger()
    ifc_validate.validate(ifc_model, logger, express_rules=True)
    express_errors = tuple(
        json.dumps(stmt, default=str) if isinstance(stmt, dict) else str(stmt)
        for stmt in logger.statements
    )
    brep_fallback_count, curved_wall_count_ifc = _check_brep_and_axis(ifc_model)
    missing_qa_pset_count = _check_qa_psets(ifc_model, util_element)
    orphan_filling_count = _check_orphan_fillings(ifc_model)
    stair_void_count_ifc = _count_stair_voids(ifc_model)

    site_at_origin = True
    for site in ifc_model.by_type("IfcSite"):
        if site.ObjectPlacement is not None:
            mat = np.asarray(
                util_placement.get_local_placement(site.ObjectPlacement), dtype=np.float64
            )
            if float(np.linalg.norm(mat[:3, 3])) > 1e-6:
                site_at_origin = False

    wall_count = len(ifc_model.by_type("IfcWall"))
    junction_count = len(ifc_model.by_type("IfcRelConnectsPathElements"))
    opening_count = len(ifc_model.by_type("IfcOpeningElement"))
    door_count = len(ifc_model.by_type("IfcDoor"))
    window_count = len(ifc_model.by_type("IfcWindow"))
    space_count = len(ifc_model.by_type("IfcSpace"))

    return IFCValidationResult(
        schema_valid=len(express_errors) == 0,
        express_errors=express_errors,
        wall_count_expected=wall_count,
        wall_count_ifc=wall_count,
        curved_wall_count_ifc=curved_wall_count_ifc,
        junction_count_expected=junction_count,
        junction_count_ifc=junction_count,
        opening_count_expected=opening_count,
        opening_count_ifc=opening_count,
        door_count_expected=door_count,
        door_count_ifc=door_count,
        window_count_expected=window_count,
        window_count_ifc=window_count,
        slab_count_ifc=len(ifc_model.by_type("IfcSlab")),
        stair_void_count_ifc=stair_void_count_ifc,
        space_count_expected=space_count,
        space_count_ifc=space_count,
        brep_fallback_count=brep_fallback_count,
        missing_qa_pset_count=missing_qa_pset_count,
        orphan_filling_count=orphan_filling_count,
        georeference_valid=site_at_origin,
    )


def render_level_qa_plot(graph: WallTopologyGraph, out_png_path: Path | str) -> Path:
    """Render side-by-side ThicknessSource and FitRMSE/Entropy 2D QA plan overlay."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError(
            "matplotlib>=3.8 is required for QA plan plots; "
            "install via 'pip install laserscanverter[qa]'"
        ) from exc

    out_path = Path(out_png_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    source_colors = {
        "twin_face_measured": "#1b9e77",
        "reveal_estimated": "#386cb0",
        "perimeter_consensus": "#7570b3",
        "prior_default": "#d95f02",
    }

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(14, 6), dpi=150)
    ax_a.set_title(f"{graph.label}: ThicknessSource & Rooms")
    ax_b.set_title(f"{graph.label}: FitRMSE (mm) & Entropy Hotspots")

    for room in graph.rooms:
        ring = np.vstack([room.exterior_xy, room.exterior_xy[0:1]])
        ax_a.fill(ring[:, 0], ring[:, 1], color="#e8f1f5", alpha=0.5, edgecolor="none")
        cx, cy = float(np.mean(room.exterior_xy[:, 0])), float(np.mean(room.exterior_xy[:, 1]))
        ax_a.text(
            cx, cy, f"{room.name}\n{room.area_m2:.1f} m2", ha="center", va="center", fontsize=7
        )

    for wall in graph.walls:
        xs, ys = _sample_wall_xy(wall)
        color_a = source_colors.get(wall.thickness_source, "#333333")
        lw = max(1.5, wall.thickness_m * 10.0)
        ax_a.plot(xs, ys, color=color_a, linewidth=lw, solid_capstyle="round")

        rmse_mm = wall.fit_rmse_m * 1000.0
        if rmse_mm > 15.0 or wall.mean_entropy > 0.45:
            color_b = "#e41a1c"
        elif rmse_mm > 8.0 or wall.mean_entropy > 0.30:
            color_b = "#ff7f00"
        else:
            color_b = "#2c7fb8"
        ax_b.plot(xs, ys, color=color_b, linewidth=lw, solid_capstyle="round")

    for ax in (ax_a, ax_b):
        ax.set_aspect("equal", adjustable="datalim")
        ax.grid(True, linestyle=":", alpha=0.4)
        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")

    fig.tight_layout()
    fig.savefig(str(out_path))
    plt.close(fig)
    return out_path


def render_diagnostic_overlay(
    density_2cm: np.ndarray,
    semantic_bev: SemanticBEVBundle,
    faces: Sequence[WallFaceCandidate],
    edge_costs: Sequence[tuple[tuple[float, float], tuple[float, float], float]],
    out_png_path: Path | str,
) -> Path:
    """Render 4-layer diagnostic overlay: density, semantics, HYSAC faces, and DCEL edge costs."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D
        from matplotlib.patches import Patch
    except ImportError as exc:
        raise ImportError(
            "matplotlib>=3.8 is required for diagnostic plots; "
            "install via 'pip install laserscanverter[qa]'"
        ) from exc

    out_path = Path(out_png_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    height, width = semantic_bev.shape_hw
    px = float(semantic_bev.pixel_m)
    ox, oy = semantic_bev.origin_xy
    # _xy_to_bev_ij maps row 0 -> y_max and row H-1 -> y_min, matching origin='upper'.
    extent = (ox, ox + width * px, oy, oy + height * px)

    fig, ax = plt.subplots(figsize=(10, 8), dpi=150)
    ax.imshow(density_2cm, cmap="gray", vmin=0.0, vmax=1.0, origin="upper", extent=extent)

    sem_rgba = np.zeros((height, width, 4), dtype=np.float32)
    wall_mask = semantic_bev.seen_mask & (semantic_bev.sem == 2)
    open_mask = semantic_bev.seen_mask & np.isin(semantic_bev.sem, (3, 4, 5))
    sem_rgba[wall_mask] = (0.0, 1.0, 1.0, 0.55)
    sem_rgba[open_mask] = (1.0, 1.0, 0.0, 0.65)
    ax.imshow(sem_rgba, origin="upper", extent=extent)

    for face in faces:
        sup = face.tile_support_frac
        face_color = "#ff2a2a" if sup < 0.30 else ("#ff9900" if sup <= 0.60 else "#00cc44")
        ax.plot(
            (face.p1_xy[0], face.p2_xy[0]),
            (face.p1_xy[1], face.p2_xy[1]),
            color=face_color,
            linewidth=1.6,
            solid_capstyle="round",
        )

    for p0, p1, c_edge in edge_costs:
        edge_color = "#00ff66" if c_edge < 0.0 else "#ff3366"
        ax.plot(
            (p0[0], p1[0]),
            (p0[1], p1[1]),
            color=edge_color,
            linestyle="--",
            linewidth=1.1,
        )

    handles = [
        Patch(facecolor=(0.0, 1.0, 1.0, 0.55), label="sem == 2 (wall)"),
        Patch(facecolor=(1.0, 1.0, 0.0, 0.65), label="sem in (3,4,5) (openings)"),
        Line2D([0], [0], color="#00cc44", lw=1.6, label="HYSAC >0.60"),
        Line2D([0], [0], color="#ff9900", lw=1.6, label="HYSAC 0.30..0.60"),
        Line2D([0], [0], color="#ff2a2a", lw=1.6, label="HYSAC <0.30"),
        Line2D([0], [0], color="#00ff66", lw=1.1, ls="--", label="DCEL c_edge < 0 (ON)"),
        Line2D([0], [0], color="#ff3366", lw=1.1, ls="--", label="DCEL c_edge >= 0 (OFF)"),
    ]
    ax.legend(handles=handles, loc="upper right", fontsize=7, framealpha=0.85)
    ax.set_title(f"{semantic_bev.label}: 4-Layer Diagnostic Overlay")
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")

    fig.tight_layout()
    fig.savefig(str(out_path))
    plt.close(fig)
    return out_path


def _sample_wall_xy(wall: WallSegment) -> tuple[np.ndarray, np.ndarray]:
    if wall.arc_radius_m is None or wall.arc_center_xy is None:
        return (
            np.array([wall.p1_xy[0], wall.p2_xy[0]], dtype=np.float64),
            np.array([wall.p1_xy[1], wall.p2_xy[1]], dtype=np.float64),
        )
    cx, cy = wall.arc_center_xy
    radius = wall.arc_radius_m
    a1 = math.atan2(wall.p1_xy[1] - cy, wall.p1_xy[0] - cx)
    a2 = math.atan2(wall.p2_xy[1] - cy, wall.p2_xy[0] - cx)
    two_pi = 2.0 * math.pi
    if wall.arc_ccw:
        sweep = (a2 - a1) % two_pi
        angles = np.linspace(a1, a1 + sweep, 24)
    else:
        sweep = (a1 - a2) % two_pi
        angles = np.linspace(a1, a1 - sweep, 24)
    return cx + radius * np.cos(angles), cy + radius * np.sin(angles)


def audit_room_accessibility(graphs: Sequence[WallTopologyGraph]) -> dict[str, Any]:
    """Build per-storey room-passage connectivity graphs via opposite-side normal probes."""
    from laserscanverter.export.ifc4_archicad import compute_clear_room_geometry

    levels_out: list[dict[str, Any]] = []
    total_isolated = 0

    for graph in graphs:
        lbl = graph.label or f"L{graph.level_id + 1}"
        rooms = list(graph.rooms)
        n_rooms = len(rooms)
        if n_rooms == 0:
            levels_out.append(
                {
                    "level": lbl,
                    "room_count": 0,
                    "connected_component_count": 0,
                    "isolated_room_count": 0,
                    "isolated_rooms": [],
                    "passage_edge_count": 0,
                }
            )
            continue

        wall_by_id = {int(w.wall_id): w for w in graph.walls}
        adj: dict[int, set[int]] = {i: set() for i in range(n_rooms)}
        has_external_entry = [False] * n_rooms
        passage_edges: list[tuple[str, str, int, str]] = []

        try:
            from shapely.geometry import Point, Polygon

            room_polys = []
            for r in rooms:
                c_ext, c_holes, _, _ = compute_clear_room_geometry(r, graph.walls)
                rp = Polygon(c_ext.tolist(), [h.tolist() for h in c_holes if len(h) >= 3])
                if not rp.is_valid:
                    rp = rp.buffer(0.0)
                room_polys.append(rp)
            has_shapely = True
        except ImportError:
            room_polys = []
            has_shapely = False

        def _probe_side_room(
            p1: np.ndarray,
            t_vec: np.ndarray,
            n_vec: np.ndarray,
            half_t: float,
            u0: float,
            u1: float,
            sign: float,
            r_polys: list[Any] = room_polys,
        ) -> int | None:
            votes: dict[int, int] = {}
            for u_frac in (0.25, 0.50, 0.75):
                u_pos = u0 + u_frac * (u1 - u0)
                base_pt = p1 + u_pos * t_vec
                for off_m in (0.05, 0.10, 0.15):
                    pt = base_pt + sign * (half_t + off_m) * n_vec
                    shp = Point(float(pt[0]), float(pt[1]))
                    for r_idx, rp in enumerate(r_polys):
                        if rp.covers(shp):
                            votes[r_idx] = votes.get(r_idx, 0) + 1
                            break
            if not votes:
                return None
            return max(votes.items(), key=lambda kv: kv[1])[0]

        for op in graph.openings:
            if op.kind not in ("door", "full_opening"):
                continue
            host = wall_by_id.get(int(op.host_wall_id))
            if host is None:
                continue
            if has_shapely and host.arc_radius_m is None:
                p1 = np.asarray(host.p1_xy, dtype=np.float64)
                p2 = np.asarray(host.p2_xy, dtype=np.float64)
                axis = p2 - p1
                wlen = float(np.hypot(axis[0], axis[1]))
                if wlen < 1e-6:
                    continue
                t_vec = axis / wlen
                n_vec = np.array([-t_vec[1], t_vec[0]], dtype=np.float64)
                half_t = 0.5 * float(host.thickness_m)
                r_pos = _probe_side_room(
                    p1, t_vec, n_vec, half_t, float(op.u_start_m), float(op.u_end_m), +1.0
                )
                r_neg = _probe_side_room(
                    p1, t_vec, n_vec, half_t, float(op.u_start_m), float(op.u_end_m), -1.0
                )
                if r_pos is not None and r_neg is not None and r_pos != r_neg:
                    adj[r_pos].add(r_neg)
                    adj[r_neg].add(r_pos)
                    passage_edges.append(
                        (rooms[r_pos].name, rooms[r_neg].name, int(op.opening_id), str(op.kind))
                    )
                elif r_pos is not None and r_neg is None:
                    has_external_entry[r_pos] = True
                elif r_neg is not None and r_pos is None:
                    has_external_entry[r_neg] = True
            else:
                touching = [
                    r_idx
                    for r_idx, room in enumerate(rooms)
                    if int(host.wall_id) in room.bounding_wall_ids
                ]
                if len(touching) == 2:
                    ri, rj = touching[0], touching[1]
                    adj[ri].add(rj)
                    adj[rj].add(ri)
                    passage_edges.append(
                        (rooms[ri].name, rooms[rj].name, int(op.opening_id), str(op.kind))
                    )
                elif len(touching) == 1:
                    has_external_entry[touching[0]] = True

        visited: set[int] = set()
        comp_count = 0
        for i in range(n_rooms):
            if i in visited:
                continue
            comp_count += 1
            stack = [i]
            visited.add(i)
            while stack:
                cur = stack.pop()
                for nb in adj[cur]:
                    if nb not in visited:
                        visited.add(nb)
                        stack.append(nb)

        isolated = [
            rooms[i].name
            for i in range(n_rooms)
            if (n_rooms > 1 and len(adj[i]) == 0 and not has_external_entry[i])
        ]
        total_isolated += len(isolated)
        levels_out.append(
            {
                "level": lbl,
                "room_count": n_rooms,
                "connected_component_count": comp_count,
                "isolated_room_count": len(isolated),
                "isolated_rooms": isolated,
                "passage_edge_count": len(passage_edges),
            }
        )

    return {
        "isolated_room_count": total_isolated,
        "levels": levels_out,
    }


def audit_fitting_slab_clearances(
    ifc_path: Path | str,
    *,
    min_overlap_litres: float = 1.0,
) -> list[dict[str, Any]]:
    """Audit IfcDoor and IfcWindow solids against IfcSlab solids for >1 L overlaps."""
    try:
        from shapely.geometry import Polygon as ShPolygon

        ifcopenshell, _, _, util_element, util_placement, _ = _import_ifcopenshell_audit()
    except ImportError:
        return []

    path = Path(ifc_path)
    if not path.is_file():
        return []
    ifc_model = ifcopenshell.open(str(path))

    slabs: list[tuple[str, float, float, Any]] = []
    for slab_el in ifc_model.by_type("IfcSlab"):
        rep = getattr(slab_el, "Representation", None)
        if not rep or not rep.Representations:
            continue
        solid = rep.Representations[0].Items[0]
        prof = getattr(solid, "SweptArea", None)
        if prof is None or not prof.is_a("IfcArbitraryClosedProfileDef"):
            continue
        mat = np.asarray(
            util_placement.get_local_placement(slab_el.ObjectPlacement), dtype=np.float64
        )

        def _curve_pts_h(curve: Any) -> np.ndarray:
            if curve.is_a("IfcIndexedPolyCurve"):
                return np.array(
                    [(float(pt[0]), float(pt[1]), 0.0, 1.0) for pt in curve.Points.CoordList],
                    dtype=np.float64,
                )
            return np.array(
                [
                    (float(p.Coordinates[0]), float(p.Coordinates[1]), 0.0, 1.0)
                    for p in curve.Points
                ],
                dtype=np.float64,
            )

        pts_l = _curve_pts_h(prof.OuterCurve)
        holes_l: list[list[tuple[float, float]]] = []
        if prof.is_a("IfcArbitraryProfileDefWithVoids") and prof.InnerCurves:
            for ic in prof.InnerCurves:
                hp = _curve_pts_h(ic)
                holes_l.append([tuple(pt) for pt in (hp @ mat.T)[:, :2]])
        poly = ShPolygon((pts_l @ mat.T)[:, :2].tolist(), holes_l).buffer(0.0)
        for vrel in getattr(slab_el, "HasOpenings", None) or ():
            vel = getattr(vrel, "RelatedOpeningElement", None)
            if vel is None or not getattr(vel, "Representation", None):
                continue
            v_solid = vel.Representation.Representations[0].Items[0]
            v_prof = getattr(v_solid, "SweptArea", None)
            if v_prof is not None and v_prof.is_a("IfcArbitraryClosedProfileDef"):
                v_mat = np.asarray(
                    util_placement.get_local_placement(vel.ObjectPlacement), dtype=np.float64
                )
                vp = _curve_pts_h(v_prof.OuterCurve)
                poly = poly.difference(ShPolygon((vp @ v_mat.T)[:, :2].tolist()).buffer(0.0))
        z0 = float(mat[2, 3])
        z1 = z0 + float(solid.Depth)
        slabs.append((str(slab_el.Name or "Slab"), z0, z1, poly))

    if not slabs:
        return []

    overlaps: list[dict[str, Any]] = []
    for cls_name in ("IfcDoor", "IfcWindow"):
        for fill_el in ifc_model.by_type(cls_name):
            w_m = float(getattr(fill_el, "OverallWidth", 0.0) or 0.0)
            h_m = float(getattr(fill_el, "OverallHeight", 0.0) or 0.0)
            if w_m <= 1e-4 or h_m <= 1e-4 or fill_el.ObjectPlacement is None:
                continue
            pset_lin = (
                util_element.get_pset(
                    fill_el,
                    "Pset_DoorLiningProperties"
                    if cls_name == "IfcDoor"
                    else "Pset_WindowLiningProperties",
                )
                or {}
            )
            depth_m = float(pset_lin.get("LiningDepth") or 0.15)
            mat = np.asarray(
                util_placement.get_local_placement(fill_el.ObjectPlacement), dtype=np.float64
            )
            corners_l = np.array(
                [
                    [0.0, 0.0, 0.0, 1.0],
                    [w_m, 0.0, 0.0, 1.0],
                    [w_m, depth_m, 0.0, 1.0],
                    [0.0, depth_m, 0.0, 1.0],
                ],
                dtype=np.float64,
            )
            f_poly = ShPolygon((corners_l @ mat.T)[:, :2].tolist()).buffer(0.0)
            fz0 = float(mat[2, 3])
            fz1 = fz0 + h_m
            for slab_name, sz0, sz1, s_poly in slabs:
                z_ov = min(fz1, sz1) - max(fz0, sz0)
                if z_ov <= 1e-4:
                    continue
                area_ov = float(f_poly.intersection(s_poly).area)
                vol_l = area_ov * z_ov * 1000.0
                if vol_l > min_overlap_litres:
                    overlaps.append(
                        {
                            "fitting": str(fill_el.Name or cls_name),
                            "kind": "door" if cls_name == "IfcDoor" else "window",
                            "slab": slab_name,
                            "overlap_litres": round(vol_l, 3),
                        }
                    )
    return overlaps


def write_qa_report(
    graphs: tuple[WallTopologyGraph, ...],
    validation: IFCValidationResult,
    ifc_path: Path | str,
    out_dir: Path | str,
    *,
    elapsed_total_s: float,
    peak_host_ram_mb: float,
    render_plots: bool = False,
    peak_python_alloc_mb: float | None = None,
    peak_process_rss_mb: float = 0.0,
    peak_gpu_vram_mb: float = 0.0,
    stage_python_alloc_mb: tuple[tuple[str, float], ...] = (),
    provenance: dict[str, Any] | None = None,
    opening_mutations: Sequence[dict[str, Any]] | None = None,
    coverage_by_level: Sequence[dict[str, Any]] | None = None,
) -> ParametricBIMArtifact:
    """Write qa_summary.json, QA_REPORT.md, and optional PNG plan overlays."""
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    py_alloc_mb = float(peak_host_ram_mb if peak_python_alloc_mb is None else peak_python_alloc_mb)

    all_walls = [wall for graph in graphs for wall in graph.walls]
    all_openings = [opening for graph in graphs for opening in graph.openings]
    all_rooms = [room for graph in graphs for room in graph.rooms]

    thickness_counts: dict[str, int] = {}
    for wall in all_walls:
        thickness_counts[wall.thickness_source] = thickness_counts.get(wall.thickness_source, 0) + 1

    opening_source_counts: dict[str, int] = {}
    for opening in all_openings:
        opening_source_counts[opening.source] = opening_source_counts.get(opening.source, 0) + 1

    measured_walls = [wall for wall in all_walls if not wall_is_inferred_connector(wall)]
    inferred_connector_count = len(all_walls) - len(measured_walls)
    if measured_walls:
        rmse_arr = np.array([wall.fit_rmse_m for wall in measured_walls], dtype=np.float64)
        median_rmse_m = float(np.median(rmse_arr))
        p90_rmse_m = float(np.percentile(rmse_arr, 90.0))
        max_rmse_m = float(np.max(rmse_arr))
    else:
        median_rmse_m = 0.0
        p90_rmse_m = 0.0
        max_rmse_m = 0.0

    if all_walls:
        support_arr = np.array([wall.tile_support_frac for wall in all_walls], dtype=np.float64)
        median_support = float(np.median(support_arr))
        min_support = float(np.min(support_arr))
    else:
        median_support = 0.0
        min_support = 0.0

    from laserscanverter.export.ifc4_archicad import (
        _room_wall_overlap_area,
        compute_clear_room_geometry,
    )
    from laserscanverter.geometry.openings_uz import audit_opening_clearances

    prior_default_count = sum(1 for wall in all_walls if wall.thickness_source == "prior_default")
    high_entropy_count = sum(1 for wall in all_walls if wall.mean_entropy >= 0.45)
    needs_review_count = sum(1 for wall in all_walls if wall_needs_review(wall))
    total_room_area_m2 = float(sum(room.area_m2 for room in all_rooms))
    room_net_areas: list[tuple[WallTopologyGraph, Any, float, float]] = []
    for graph in graphs:
        for room in graph.rooms:
            clear_ext, clear_holes, net_calc, _ = compute_clear_room_geometry(room, graph.walls)
            net_a = float(room.net_area_m2) if room.net_area_m2 is not None else float(net_calc)
            wall_ov = _room_wall_overlap_area(clear_ext, clear_holes, graph.walls)
            room_net_areas.append((graph, room, net_a, wall_ov))
    total_room_net_area_m2 = float(sum(net_a for _, _, net_a, _ in room_net_areas))
    total_room_wall_overlap_m2 = float(sum(ov for _, _, _, ov in room_net_areas))
    room_wall_conflict_count = sum(1 for _, _, _, ov in room_net_areas if ov > 0.01)

    opening_clearance_items: list[dict[str, Any]] = []
    for graph in graphs:
        for item in audit_opening_clearances(graph.openings, graph.walls):
            opening_clearance_items.append({"level": graph.label, **item})
    clearance_unavailable = any(
        item.get("clearance_check_available") is False for item in opening_clearance_items
    )
    opening_conflict_items = [
        item
        for item in opening_clearance_items
        if item.get("clearance_check_available") is True
        and (
            float(item["occupied_frac"]) > 0.05  # type: ignore[arg-type]
            or float(item["clear_strip_m"]) <= 0.0  # type: ignore[arg-type]
        )
    ]
    opening_conflict_count: int | None = (
        None if clearance_unavailable else len(opening_conflict_items)
    )
    room_access = audit_room_accessibility(graphs)
    fitting_slab_overlaps = audit_fitting_slab_clearances(ifc_path)

    if coverage_by_level:
        tot_obs = sum(int(c.get("observed_hull_cells", 0)) for c in coverage_by_level)
        tot_in = sum(int(c.get("covered_hull_cells", 0)) for c in coverage_by_level)
        overall_cov = round(tot_in / tot_obs, 4) if tot_obs > 0 else None
        coverage_payload: dict[str, Any] = {
            "status": "measured_from_interior_hull" if overall_cov is not None else "unassessed",
            "floor_coverage_frac": overall_cov,
            "levels": list(coverage_by_level),
        }
    else:
        coverage_payload = {
            "status": "unassessed",
            "floor_coverage_frac": None,
            "levels": [],
        }

    plot_paths: list[str] = []
    if render_plots:
        for graph in graphs:
            safe_label = (graph.label or f"L{graph.level_id + 1}").replace(" ", "_")
            png_path = render_level_qa_plot(graph, out_root / f"qa_plan_{safe_label}.png")
            plot_paths.append(str(png_path))

    qa_json_path = out_root / "qa_summary.json"
    summary_payload = {
        "schema_version": "1.0",
        "ifc_path": str(ifc_path),
        "provenance": provenance or {},
        "elapsed_total_s": round(float(elapsed_total_s), 3),
        "peak_host_ram_mb": round(py_alloc_mb, 2),
        "peak_python_alloc_mb": round(py_alloc_mb, 2),
        "peak_process_rss_mb": round(float(peak_process_rss_mb), 2),
        "peak_gpu_vram_mb": round(float(peak_gpu_vram_mb), 2),
        "stage_python_alloc_mb": {stage: round(mb, 2) for stage, mb in stage_python_alloc_mb},
        "validation": {
            "schema_valid": validation.schema_valid,
            "express_errors": list(validation.express_errors),
            "reconstruction_complete": validation.reconstruction_complete,
            "reconstruction_issues": list(validation.reconstruction_issues),
            "wall_count_expected": validation.wall_count_expected,
            "wall_count_ifc": validation.wall_count_ifc,
            "curved_wall_count_ifc": validation.curved_wall_count_ifc,
            "junction_count_expected": validation.junction_count_expected,
            "junction_count_ifc": validation.junction_count_ifc,
            "opening_count_expected": validation.opening_count_expected,
            "opening_count_ifc": validation.opening_count_ifc,
            "door_count_expected": validation.door_count_expected,
            "door_count_ifc": validation.door_count_ifc,
            "window_count_expected": validation.window_count_expected,
            "window_count_ifc": validation.window_count_ifc,
            "slab_count_ifc": validation.slab_count_ifc,
            "stair_void_count_ifc": validation.stair_void_count_ifc,
            "space_count_expected": validation.space_count_expected,
            "space_count_ifc": validation.space_count_ifc,
            "brep_fallback_count": validation.brep_fallback_count,
            "missing_qa_pset_count": validation.missing_qa_pset_count,
            "orphan_filling_count": validation.orphan_filling_count,
            "georeference_valid": validation.georeference_valid,
            "geometry_roundtrip_valid": validation.geometry_roundtrip_valid,
            "max_wall_axis_err_m": round(validation.max_wall_axis_err_m, 6),
            "max_space_area_rel_err": round(validation.max_space_area_rel_err, 6),
            "geometry_errors": list(validation.geometry_errors),
        },
        "geometry_conflicts": {
            "clearance_check_available": not clearance_unavailable,
            "opening_clearance_conflict_count": opening_conflict_count,
            "opening_clearance_conflicts": opening_conflict_items,
            "room_wall_overlap_count": room_wall_conflict_count,
            "room_wall_overlap_total_m2": round(total_room_wall_overlap_m2, 4),
            "isolated_room_count": int(room_access["isolated_room_count"]),
            "fitting_slab_overlap_count": len(fitting_slab_overlaps),
            "fitting_slab_overlaps": fitting_slab_overlaps,
        },
        "room_accessibility": room_access,
        "coverage": coverage_payload,
        "walls": {
            "count": len(all_walls),
            "measured_count": len(measured_walls),
            "inferred_connector_count": inferred_connector_count,
            "needs_review_count": needs_review_count,
            "by_thickness_source": thickness_counts,
            "fit_rmse_mm": {
                "median": round(median_rmse_m * 1000.0, 3),
                "p90": round(p90_rmse_m * 1000.0, 3),
                "max": round(max_rmse_m * 1000.0, 3),
            },
            "tile_support_frac": {
                "median": round(median_support, 4),
                "min": round(min_support, 4),
            },
            "high_entropy_count": high_entropy_count,
        },
        "openings": {
            "count": len(all_openings),
            "by_source": opening_source_counts,
            "clearance_audit": opening_clearance_items,
            "mutations": list(opening_mutations or ()),
        },
        "rooms": {
            "count": len(all_rooms),
            "total_area_m2": round(total_room_area_m2, 3),
            "total_net_area_m2": round(total_room_net_area_m2, 3),
            "items": [
                {
                    "level": graph.label,
                    "room_id": room.room_id,
                    "name": room.name,
                    "area_m2": round(room.area_m2, 3),
                    "net_area_m2": round(net_a, 3),
                    "wall_overlap_m2": round(wall_ov, 4),
                    "perimeter_m": round(room.perimeter_m, 3),
                    "z_floor_m": round(room.z_floor_m, 3),
                    "z_ceil_m": round(room.z_ceil_m, 3),
                    "seeded_by_cameras": room.seeded_by_cameras,
                }
                for graph, room, net_a, wall_ov in room_net_areas
            ],
        },
    }
    qa_json_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    # Markdown report (4 architect tables)
    md_lines: list[str] = [
        "# LaserScanverter IFC4 QA Report",
        "",
        f"- IFC Path: `{ifc_path}`",
        f"- Elapsed: `{elapsed_total_s:.2f} s`",
        f"- Peak Python Alloc (`tracemalloc`): `{py_alloc_mb:.2f} MB`",
        f"- Peak Process RSS: `{peak_process_rss_mb:.2f} MB`",
        f"- Peak GPU VRAM: `{peak_gpu_vram_mb:.2f} MB`",
        "",
        "## 1. IFC4 Export & Editability Audit",
        "",
        "| Check | Value |",
        "| --- | --- |",
        f"| schema_valid | {validation.schema_valid} |",
        f"| reconstruction_complete | {validation.reconstruction_complete} |",
        f"| reconstruction_issues | {len(validation.reconstruction_issues)} |",
        f"| brep_fallback_count | {validation.brep_fallback_count} |",
        f"| missing_qa_pset_count | {validation.missing_qa_pset_count} |",
        f"| orphan_filling_count | {validation.orphan_filling_count} |",
        f"| georeference_valid | {validation.georeference_valid} |",
        f"| geometry_roundtrip_valid | {validation.geometry_roundtrip_valid} |",
        f"| max_wall_axis_err_mm | {validation.max_wall_axis_err_m * 1000.0:.3f} |",
        f"| max_space_area_rel_err | {validation.max_space_area_rel_err:.4f} |",
        f"| walls (ifc / expected) | {validation.wall_count_ifc} / "
        f"{validation.wall_count_expected} |",
        f"| inferred_connector_walls | {inferred_connector_count} |",
        f"| needs_review_walls | {needs_review_count} |",
        f"| curved_walls | {validation.curved_wall_count_ifc} |",
        f"| junctions (ifc / expected) | {validation.junction_count_ifc} / "
        f"{validation.junction_count_expected} |",
        f"| doors (ifc / expected) | {validation.door_count_ifc} / "
        f"{validation.door_count_expected} |",
        f"| windows (ifc / expected) | {validation.window_count_ifc} / "
        f"{validation.window_count_expected} |",
        f"| slabs / stair_voids | {validation.slab_count_ifc} / "
        f"{validation.stair_void_count_ifc} |",
        f"| spaces (ifc / expected) | {validation.space_count_ifc} / "
        f"{validation.space_count_expected} |",
        "",
        "## 2. Wall QA Flags",
        "",
        "| Level | WallID | ThicknessSource | Inferred | FitRMSE_mm | MeanEntropy | TileSupport |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    flagged_walls = 0
    for graph in graphs:
        for wall in graph.walls:
            if wall_needs_review(wall):
                rmse_mm = wall.fit_rmse_m * 1000.0
                flagged_walls += 1
                md_lines.append(
                    f"| {graph.label} | {wall.wall_id} | {wall.thickness_source} | "
                    f"{wall_is_inferred_connector(wall)} | {rmse_mm:.2f} | "
                    f"{wall.mean_entropy:.3f} | {wall.tile_support_frac:.3f} |"
                )
    if flagged_walls == 0:
        md_lines.append("| - | None | - | - | - | - | - |")

    md_lines.extend(
        [
            "",
            "## 3. Opening QA Flags",
            "",
            "| Level | OpeningID | HostWallID | Kind | OpeningSource | Confidence |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
    )
    flagged_openings = 0
    for graph in graphs:
        for opening in graph.openings:
            if opening.source in ("pano_prior_only", "semantic_heights_fallback"):
                flagged_openings += 1
                md_lines.append(
                    f"| {graph.label} | {opening.opening_id} | {opening.host_wall_id} | "
                    f"{opening.kind} | {opening.source} | {opening.confidence:.3f} |"
                )
    if flagged_openings == 0:
        md_lines.append("| - | None | - | - | - | - |")

    md_lines.extend(
        [
            "",
            "## 4. Room Area Schedule",
            "",
            "| Level | RoomID | Name | Area (m2) | Perimeter (m) | "
            "Z Floor (m) | Z Ceil (m) | Camera Seeded |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for graph in graphs:
        for room in graph.rooms:
            md_lines.append(
                f"| {graph.label} | {room.room_id} | {room.name} | {room.area_m2:.2f} | "
                f"{room.perimeter_m:.2f} | {room.z_floor_m:.3f} | {room.z_ceil_m:.3f} | "
                f"{room.seeded_by_cameras} |"
            )

    qa_md_path = out_root / "QA_REPORT.md"
    qa_md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    return ParametricBIMArtifact(
        schema_version="1.0",
        ifc_path=str(ifc_path),
        qa_json_path=str(qa_json_path),
        qa_markdown_path=str(qa_md_path),
        qa_plot_paths=tuple(plot_paths),
        validation=validation,
        level_count=len(graphs),
        total_room_area_m2=total_room_area_m2,
        wall_prior_default_count=prior_default_count,
        wall_high_entropy_count=high_entropy_count,
        median_wall_rmse_m=median_rmse_m,
        p90_wall_rmse_m=p90_rmse_m,
        elapsed_total_s=float(elapsed_total_s),
        peak_host_ram_mb=py_alloc_mb,
        peak_python_alloc_mb=py_alloc_mb,
        peak_process_rss_mb=float(peak_process_rss_mb),
        peak_gpu_vram_mb=float(peak_gpu_vram_mb),
        stage_python_alloc_mb=stage_python_alloc_mb,
    )
