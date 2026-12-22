from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any

import numpy as np

from laserscanverter.contracts import (
    IngestManifest,
    OpeningElement,
    RoomPolygon,
    WallSegment,
    WallTopologyGraph,
    wall_is_inferred_connector,
    wall_needs_review,
)

LOGGER = logging.getLogger(__name__)

DEFAULT_SLAB_THICKNESS_M: float = 0.25
SLAB_STEP_TOLERANCE_M: float = 0.15
OPENING_OVERCUT_M: float = 0.20


def _import_ifcopenshell() -> tuple[Any, dict[str, Any]]:
    try:
        import ifcopenshell
        import ifcopenshell.api.aggregate as api_aggregate
        import ifcopenshell.api.context as api_context
        import ifcopenshell.api.feature as api_feature
        import ifcopenshell.api.geometry as api_geometry
        import ifcopenshell.api.georeference as api_georeference
        import ifcopenshell.api.material as api_material
        import ifcopenshell.api.project as api_project
        import ifcopenshell.api.pset as api_pset
        import ifcopenshell.api.root as api_root
        import ifcopenshell.api.spatial as api_spatial
        import ifcopenshell.api.type as api_type
        import ifcopenshell.api.unit as api_unit
    except ImportError as exc:
        raise ImportError(
            "ifcopenshell>=0.8.0 is required for IFC4 export; "
            "install via 'pip install laserscanverter[export]'"
        ) from exc
    return ifcopenshell, {
        "aggregate": api_aggregate,
        "context": api_context,
        "feature": api_feature,
        "geometry": api_geometry,
        "georeference": api_georeference,
        "material": api_material,
        "project": api_project,
        "pset": api_pset,
        "root": api_root,
        "spatial": api_spatial,
        "type": api_type,
        "unit": api_unit,
    }


def _placement_matrix(origin_xyz: tuple[float, float, float], yaw_rad: float) -> np.ndarray:
    cos_a = math.cos(yaw_rad)
    sin_a = math.sin(yaw_rad)
    mat = np.eye(4, dtype=np.float64)
    mat[0, 0] = cos_a
    mat[0, 1] = -sin_a
    mat[1, 0] = sin_a
    mat[1, 1] = cos_a
    mat[0, 3] = float(origin_xyz[0])
    mat[1, 3] = float(origin_xyz[1])
    mat[2, 3] = float(origin_xyz[2])
    return mat


def _signed_area_2d(ring_xy: np.ndarray) -> float:
    pts = np.asarray(ring_xy, dtype=np.float64)
    if len(pts) < 3:
        return 0.0
    xs = pts[:, 0]
    ys = pts[:, 1]
    return 0.5 * float(np.sum(xs * np.roll(ys, -1) - np.roll(xs, -1) * ys))


def _orient_ring(ring_xy: np.ndarray, *, ccw: bool) -> np.ndarray:
    pts = np.asarray(ring_xy, dtype=np.float64)
    if len(pts) >= 2 and np.allclose(pts[0], pts[-1], atol=1e-9):
        pts = pts[:-1]
    area = _signed_area_2d(pts)
    if ccw and area < 0.0:
        return pts[::-1].copy()
    if not ccw and area > 0.0:
        return pts[::-1].copy()
    return pts.copy()


def _inset_ring_by_walls(
    ring_xy: np.ndarray,
    walls: tuple[WallSegment, ...],
    *,
    is_hole: bool = False,
    match_tol_m: float = 0.05,
) -> np.ndarray | None:
    """Offset a simple CCW exterior (or CW hole) ring inward by half-thickness of matching walls."""
    pts = _orient_ring(ring_xy, ccw=not is_hole)
    n = len(pts)
    if n < 3 or not walls:
        return pts

    straight_walls = [w for w in walls if w.arc_radius_m is None]
    if not straight_walls:
        return pts

    # Drop near-zero-length consecutive edges before computing normals.
    clean: list[np.ndarray] = []
    for k in range(n):
        p_curr = pts[k]
        p_next = pts[(k + 1) % n]
        if float(np.hypot(*(p_next - p_curr))) > 1e-5:
            clean.append(p_curr)
    if len(clean) < 3:
        return None
    pts = np.asarray(clean, dtype=np.float64)
    n = len(pts)

    offsets = np.zeros(n, dtype=np.float64)
    edge_dirs = np.zeros((n, 2), dtype=np.float64)
    edge_normals = np.zeros((n, 2), dtype=np.float64)

    for k in range(n):
        a = pts[k]
        b = pts[(k + 1) % n]
        d = b - a
        elen = float(np.hypot(d[0], d[1]))
        u = d / max(elen, 1e-9)
        # Left-hand normal points inward for CCW exterior and outward for CW hole.
        inward_n = np.array([-u[1], u[0]], dtype=np.float64)
        edge_dirs[k] = u
        edge_normals[k] = inward_n

        best_thick = 0.0
        best_ov = 0.0
        for w in straight_walls:
            w0 = np.array(w.p1_xy, dtype=np.float64)
            w1 = np.array(w.p2_xy, dtype=np.float64)
            wd = w1 - w0
            wl = float(np.hypot(wd[0], wd[1]))
            if wl < 1e-4:
                continue
            wu = wd / wl
            if abs(float(np.dot(wu, u))) < 0.995:
                continue
            wn = np.array([-wu[1], wu[0]], dtype=np.float64)
            if (
                abs(float(np.dot(a - w0, wn))) <= match_tol_m
                and abs(float(np.dot(b - w0, wn))) <= match_tol_m
            ):
                t0 = float(np.dot(a - w0, wu))
                t1 = float(np.dot(b - w0, wu))
                ov = min(wl, max(t0, t1)) - max(0.0, min(t0, t1))
                if ov > max(0.05, best_ov):
                    best_ov = ov
                    best_thick = float(w.thickness_m)
        if best_thick > 0.0:
            offsets[k] = 0.5 * best_thick

    if not np.any(offsets > 0.0):
        return pts

    shifted_pts = np.empty((n, 2), dtype=np.float64)
    for k in range(n):
        prev_k = (k - 1) % n
        p_prev = pts[prev_k] + offsets[prev_k] * edge_normals[prev_k]
        d_prev = edge_dirs[prev_k]
        p_curr = pts[k] + offsets[k] * edge_normals[k]
        d_curr = edge_dirs[k]
        denom = float(d_prev[0] * d_curr[1] - d_prev[1] * d_curr[0])
        if abs(denom) > 1e-6:
            diff = p_curr - p_prev
            t = float(diff[0] * d_curr[1] - diff[1] * d_curr[0]) / denom
            cand = p_prev + t * d_prev
            # Guard against extreme miter spikes at near-parallel corners.
            if float(np.hypot(*(cand - pts[k]))) > max(offsets[prev_k], offsets[k]) * 4.0 + 0.25:
                return None
            shifted_pts[k] = cand
        else:
            shifted_pts[k] = pts[k] + 0.5 * (
                offsets[prev_k] * edge_normals[prev_k] + offsets[k] * edge_normals[k]
            )

    # Reject inverted edges (niche narrower than combined wall half-thicknesses).
    for k in range(n):
        new_d = shifted_pts[(k + 1) % n] - shifted_pts[k]
        if float(np.dot(new_d, edge_dirs[k])) <= 1e-4:
            return None

    new_area = _signed_area_2d(shifted_pts)
    if (not is_hole and new_area <= 1e-4) or (is_hole and new_area >= -1e-4):
        return None
    return shifted_pts


def _clip_room_by_wall_footprints(
    ext_ccw: np.ndarray,
    holes_cw: tuple[np.ndarray, ...],
    walls: tuple[WallSegment, ...],
) -> tuple[np.ndarray, tuple[np.ndarray, ...], float, float] | None:
    """Locally subtract same-storey straight wall footprints from a room polygon."""
    try:
        from shapely.geometry import LineString, Polygon
        from shapely.ops import unary_union
    except ImportError:
        return None

    room_poly = Polygon(ext_ccw.tolist(), [h.tolist() for h in holes_cw])
    if not room_poly.is_valid:
        room_poly = room_poly.buffer(0.0)
    if room_poly.is_empty or room_poly.area <= 1e-4:
        return None

    wall_boxes = []
    for w in walls:
        if w.arc_radius_m is not None:
            continue
        p1 = np.asarray(w.p1_xy, dtype=np.float64)
        p2 = np.asarray(w.p2_xy, dtype=np.float64)
        if float(np.hypot(*(p2 - p1))) < 1e-4:
            continue
        half_t = 0.5 * float(w.thickness_m)
        if half_t <= 1e-4:
            continue
        wb = LineString([tuple(p1), tuple(p2)]).buffer(
            half_t, cap_style="square", join_style="mitre"
        )
        if not wb.is_empty and wb.intersects(room_poly):
            wall_boxes.append(wb)

    if not wall_boxes:
        return None

    clipped = room_poly.difference(unary_union(wall_boxes))
    if clipped.is_empty:
        return None

    if clipped.geom_type == "MultiPolygon":
        best_poly = max(clipped.geoms, key=lambda g: g.area)
    elif clipped.geom_type == "GeometryCollection":
        polys = [g for g in clipped.geoms if g.geom_type == "Polygon"]
        if not polys:
            return None
        best_poly = max(polys, key=lambda g: g.area)
    elif clipped.geom_type == "Polygon":
        best_poly = clipped
    else:
        return None

    if not best_poly.is_valid:
        best_poly = best_poly.buffer(0.0)
        if best_poly.geom_type == "MultiPolygon":
            best_poly = max(best_poly.geoms, key=lambda g: g.area)
    if best_poly.is_empty or best_poly.area <= 1e-4:
        return None

    ext_coords = np.asarray(best_poly.exterior.coords, dtype=np.float64)
    if len(ext_coords) >= 2 and np.allclose(ext_coords[0], ext_coords[-1], atol=1e-9):
        ext_coords = ext_coords[:-1]
    if len(ext_coords) < 3:
        return None
    clear_ext = _orient_ring(ext_coords, ccw=True)

    clear_holes: list[np.ndarray] = []
    for interior in best_poly.interiors:
        hc = np.asarray(interior.coords, dtype=np.float64)
        if len(hc) >= 2 and np.allclose(hc[0], hc[-1], atol=1e-9):
            hc = hc[:-1]
        if len(hc) >= 3:
            clear_holes.append(_orient_ring(hc, ccw=False))

    net_area = float(best_poly.area)
    net_perim = float(best_poly.exterior.length)
    return clear_ext, tuple(clear_holes), net_area, net_perim


def _room_wall_overlap_area(
    ext_ccw: np.ndarray,
    holes_cw: tuple[np.ndarray, ...],
    walls: tuple[WallSegment, ...],
) -> float:
    """Return total 2D overlap area (m²) between a room polygon and same-storey straight walls."""
    try:
        from shapely.geometry import LineString, Polygon
        from shapely.ops import unary_union
    except ImportError:
        return 0.0

    room_poly = Polygon(ext_ccw.tolist(), [h.tolist() for h in holes_cw])
    if not room_poly.is_valid:
        room_poly = room_poly.buffer(0.0)
    if room_poly.is_empty or room_poly.area <= 1e-6:
        return 0.0

    wall_boxes = []
    for w in walls:
        if w.arc_radius_m is not None:
            continue
        p1 = np.asarray(w.p1_xy, dtype=np.float64)
        p2 = np.asarray(w.p2_xy, dtype=np.float64)
        if float(np.hypot(*(p2 - p1))) < 1e-4 or float(w.thickness_m) <= 1e-4:
            continue
        wb = LineString([tuple(p1), tuple(p2)]).buffer(
            0.5 * float(w.thickness_m), cap_style="square", join_style="mitre"
        )
        if not wb.is_empty and wb.intersects(room_poly):
            wall_boxes.append(wb)
    if not wall_boxes:
        return 0.0
    return float(room_poly.intersection(unary_union(wall_boxes)).area)


def _normalize_slab_polygon(
    poly: Any,
    *,
    grid_size_m: float = 1e-5,
    min_area_m2: float = 0.05,
) -> list[tuple[np.ndarray, tuple[np.ndarray, ...], Any]]:
    """Snap slab polygon to a 0.01 mm grid while validating topology, holes, and area."""
    import shapely
    from shapely.geometry import Polygon

    if not poly.is_valid:
        poly = poly.buffer(0.0)
    if poly.is_empty or poly.area < min_area_m2:
        return []

    orig_area = float(poly.area)
    snapped = shapely.set_precision(poly, grid_size_m)
    if not snapped.is_valid:
        snapped = snapped.buffer(0.0)
    if snapped.is_empty or abs(float(snapped.area) - orig_area) > max(0.01 * orig_area, 0.01):
        snapped = poly

    geoms: list[Any]
    if snapped.geom_type == "Polygon":
        geoms = [snapped]
    elif snapped.geom_type in ("MultiPolygon", "GeometryCollection"):
        geoms = [g for g in snapped.geoms if g.geom_type == "Polygon"]
    else:
        return []

    out: list[tuple[np.ndarray, tuple[np.ndarray, ...], Any]] = []
    for g in geoms:
        if g.is_empty or g.area < min_area_m2:
            continue
        ec = np.asarray(g.exterior.coords, dtype=np.float64)
        if len(ec) >= 2 and np.allclose(ec[0], ec[-1], atol=1e-9):
            ec = ec[:-1]
        # Drop any consecutive near-duplicate points
        dedup_ec = [ec[0]]
        for pt in ec[1:]:
            if float(np.hypot(*(pt - dedup_ec[-1]))) > 1e-6:
                dedup_ec.append(pt)
        if len(dedup_ec) >= 2 and float(np.hypot(*(dedup_ec[0] - dedup_ec[-1]))) <= 1e-6:
            dedup_ec.pop()
        if len(dedup_ec) < 3:
            continue
        ext_ring = _orient_ring(np.asarray(dedup_ec, dtype=np.float64), ccw=True)
        h_list: list[np.ndarray] = []
        for interior in g.interiors:
            hc = np.asarray(interior.coords, dtype=np.float64)
            if len(hc) >= 2 and np.allclose(hc[0], hc[-1], atol=1e-9):
                hc = hc[:-1]
            if len(hc) >= 3 and Polygon(hc.tolist()).area >= min_area_m2:
                h_list.append(_orient_ring(hc, ccw=False))
        out.append((ext_ring, tuple(h_list), g))
    return out


def _clip_slab_against_claimed(
    ext_ccw: np.ndarray,
    holes_cw: tuple[np.ndarray, ...],
    claimed_polys: list[object],
    min_area_m2: float = 0.05,
) -> tuple[list[tuple[np.ndarray, tuple[np.ndarray, ...]]], list[object]]:
    """Subtract already-assigned stepped slab footprints so shared walls are assigned once."""
    try:
        from shapely.geometry import Polygon
        from shapely.ops import unary_union
    except ImportError:
        return [(ext_ccw, holes_cw)], claimed_polys

    poly = Polygon(ext_ccw.tolist(), [h.tolist() for h in holes_cw])
    if not poly.is_valid:
        poly = poly.buffer(0.0)
    if poly.is_empty or poly.area < min_area_m2:
        return [], claimed_polys

    diff = poly.difference(unary_union(claimed_polys)) if claimed_polys else poly
    if diff.is_empty:
        return [], claimed_polys

    out_polys: list[tuple[np.ndarray, tuple[np.ndarray, ...]]] = []
    new_claimed = list(claimed_polys)
    for ext_ring, holes_tup, norm_geom in _normalize_slab_polygon(diff, min_area_m2=min_area_m2):
        out_polys.append((ext_ring, holes_tup))
        new_claimed.append(norm_geom)
    return out_polys, new_claimed


def compute_clear_room_geometry(
    room: RoomPolygon,
    walls: tuple[WallSegment, ...],
    *,
    max_wall_overlap_m2: float = 0.005,
) -> tuple[np.ndarray, tuple[np.ndarray, ...], float, float]:
    """Compute wall-face-clipped clear interior polygon and (net_area_m2, net_perimeter_m)."""
    ext_ccw = _orient_ring(room.exterior_xy, ccw=True)
    holes_cw = tuple(_orient_ring(h, ccw=False) for h in room.holes_xy)
    gross_area = abs(_signed_area_2d(ext_ccw)) - sum(abs(_signed_area_2d(h)) for h in holes_cw)

    clear_ext = _inset_ring_by_walls(ext_ccw, walls, is_hole=False)
    if clear_ext is not None:
        clear_holes: list[np.ndarray] = []
        for h in holes_cw:
            ch = _inset_ring_by_walls(h, walls, is_hole=True)
            clear_holes.append(ch if ch is not None else h)
        net_area = abs(_signed_area_2d(clear_ext)) - sum(
            abs(_signed_area_2d(h)) for h in clear_holes
        )
        overlap_m2 = _room_wall_overlap_area(clear_ext, tuple(clear_holes), walls)
        if 1e-4 < net_area <= gross_area + 1e-4 and overlap_m2 <= max_wall_overlap_m2:
            net_perim = float(
                np.sum(
                    np.hypot(
                        np.diff(clear_ext[:, 0], append=clear_ext[0, 0]),
                        np.diff(clear_ext[:, 1], append=clear_ext[0, 1]),
                    )
                )
            )
            return clear_ext, tuple(clear_holes), float(net_area), net_perim

    # Local wall-footprint subtraction handles narrow recesses, pilasters, and wall-solid overlaps.
    clipped = _clip_room_by_wall_footprints(ext_ccw, holes_cw, walls)
    if clipped is not None and 1e-4 < clipped[2] <= gross_area + 1e-4:
        return clipped

    return ext_ccw, holes_cw, float(room.area_m2), float(room.perimeter_m)


def _create_closed_polyline_2d(ifc_file: Any, ring_xy: np.ndarray) -> Any:
    pts = [
        ifc_file.create_entity("IfcCartesianPoint", (float(pt[0]), float(pt[1]))) for pt in ring_xy
    ]
    pts.append(pts[0])
    return ifc_file.create_entity("IfcPolyline", pts)


def _create_extruded_box_rep(
    ifc_file: Any,
    body_ctx: Any,
    *,
    width_m: float,
    depth_m: float,
    height_m: float,
) -> Any:
    """Create IfcExtrudedAreaSolid box X:[0, width], Y:[-depth/2, +depth/2], Z:[0, height]."""
    half_d = 0.5 * float(depth_m)
    ring = np.array(
        [
            [0.0, -half_d],
            [float(width_m), -half_d],
            [float(width_m), half_d],
            [0.0, half_d],
        ],
        dtype=np.float64,
    )
    profile = ifc_file.create_entity(
        "IfcArbitraryClosedProfileDef",
        ProfileType="AREA",
        OuterCurve=_create_closed_polyline_2d(ifc_file, ring),
    )
    solid_pos = ifc_file.create_entity(
        "IfcAxis2Placement3D",
        Location=ifc_file.create_entity("IfcCartesianPoint", (0.0, 0.0, 0.0)),
    )
    extrude_dir = ifc_file.create_entity("IfcDirection", (0.0, 0.0, 1.0))
    solid = ifc_file.create_entity(
        "IfcExtrudedAreaSolid",
        SweptArea=profile,
        Position=solid_pos,
        ExtrudedDirection=extrude_dir,
        Depth=float(height_m),
    )
    return ifc_file.create_entity(
        "IfcShapeRepresentation",
        ContextOfItems=body_ctx,
        RepresentationIdentifier="Body",
        RepresentationType="SweptSolid",
        Items=[solid],
    )


def _create_relative_placement(
    ifc_file: Any,
    parent_placement: Any,
    origin_xyz: tuple[float, float, float],
    yaw_rad: float = 0.0,
) -> Any:
    cos_a = math.cos(yaw_rad)
    sin_a = math.sin(yaw_rad)
    loc = ifc_file.create_entity(
        "IfcCartesianPoint",
        (float(origin_xyz[0]), float(origin_xyz[1]), float(origin_xyz[2])),
    )
    axis_z = ifc_file.create_entity("IfcDirection", (0.0, 0.0, 1.0))
    ref_x = ifc_file.create_entity("IfcDirection", (cos_a, sin_a, 0.0))
    axis3d = ifc_file.create_entity(
        "IfcAxis2Placement3D",
        Location=loc,
        Axis=axis_z,
        RefDirection=ref_x,
    )
    return ifc_file.create_entity(
        "IfcLocalPlacement",
        PlacementRelTo=parent_placement,
        RelativePlacement=axis3d,
    )


def _curved_wall_params(wall: WallSegment) -> tuple[float, float, float, float, float, bool]:
    """Return (cx, cy, radius_m, alpha_start_ccw, sweep_rad, is_flipped) in normalized CCW frame.

    Normalizing CW arcs (arc_ccw=False) to CCW traversal from p2 -> p1 keeps
    IfcTrimmedCurve.SenseAgreement=True with positive sweep_rad in (0, 2*pi), avoiding
    negative-trim importer quirks while tracking is_flipped so junctions and openings
    preserve exact world coordinates.
    """
    if wall.arc_center_xy is None or wall.arc_radius_m is None or wall.arc_ccw is None:
        raise ValueError(f"Curved WallSegment {wall.wall_id} missing arc parameters")
    radius_m = float(wall.arc_radius_m)
    if radius_m < 2.0:
        raise ValueError(f"Curved WallSegment {wall.wall_id} arc_radius_m={radius_m} < 2.0")
    cx, cy = float(wall.arc_center_xy[0]), float(wall.arc_center_xy[1])
    a1 = math.atan2(wall.p1_xy[1] - cy, wall.p1_xy[0] - cx)
    a2 = math.atan2(wall.p2_xy[1] - cy, wall.p2_xy[0] - cx)
    two_pi = 2.0 * math.pi
    if wall.arc_ccw:
        alpha_start = a1
        sweep_rad = (a2 - a1) % two_pi
        is_flipped = False
    else:
        alpha_start = a2
        sweep_rad = (a1 - a2) % two_pi
        is_flipped = True
    if sweep_rad <= 1e-6 or sweep_rad >= two_pi - 1e-6:
        raise ValueError(f"Curved WallSegment {wall.wall_id} degenerate sweep_rad={sweep_rad}")
    return cx, cy, radius_m, alpha_start, sweep_rad, is_flipped


def _create_curved_wall_reps(
    ifc_file: Any,
    body_ctx: Any,
    axis_ctx: Any,
    *,
    radius_m: float,
    sweep_rad: float,
    thickness_m: float,
    height_m: float,
) -> tuple[Any, Any]:
    """Build native IFC4 Curve2D Axis and concentric-arc SweptSolid Body in normalized CCW frame."""
    origin_2d = ifc_file.create_entity("IfcCartesianPoint", (0.0, 0.0))
    pos_2d = ifc_file.create_entity("IfcAxis2Placement2D", Location=origin_2d)

    axis_circle = ifc_file.create_entity("IfcCircle", Position=pos_2d, Radius=float(radius_m))
    axis_arc = ifc_file.create_entity(
        "IfcTrimmedCurve",
        BasisCurve=axis_circle,
        Trim1=[ifc_file.create_entity("IfcParameterValue", 0.0)],
        Trim2=[ifc_file.create_entity("IfcParameterValue", float(sweep_rad))],
        SenseAgreement=True,
        MasterRepresentation="PARAMETER",
    )
    axis_rep = ifc_file.create_entity(
        "IfcShapeRepresentation",
        ContextOfItems=axis_ctx,
        RepresentationIdentifier="Axis",
        RepresentationType="Curve2D",
        Items=[axis_arc],
    )

    r_out = float(radius_m + 0.5 * thickness_m)
    r_in = float(radius_m - 0.5 * thickness_m)
    if r_in <= 0.05:
        raise ValueError(f"Curved wall inner radius too small: R={radius_m}, t={thickness_m}")

    cos_s = math.cos(sweep_rad)
    sin_s = math.sin(sweep_rad)

    outer_circle = ifc_file.create_entity("IfcCircle", Position=pos_2d, Radius=r_out)
    outer_arc = ifc_file.create_entity(
        "IfcTrimmedCurve",
        BasisCurve=outer_circle,
        Trim1=[ifc_file.create_entity("IfcParameterValue", 0.0)],
        Trim2=[ifc_file.create_entity("IfcParameterValue", float(sweep_rad))],
        SenseAgreement=True,
        MasterRepresentation="PARAMETER",
    )
    end_cap = ifc_file.create_entity(
        "IfcPolyline",
        [
            ifc_file.create_entity("IfcCartesianPoint", (r_out * cos_s, r_out * sin_s)),
            ifc_file.create_entity("IfcCartesianPoint", (r_in * cos_s, r_in * sin_s)),
        ],
    )
    inner_circle = ifc_file.create_entity("IfcCircle", Position=pos_2d, Radius=r_in)
    inner_arc = ifc_file.create_entity(
        "IfcTrimmedCurve",
        BasisCurve=inner_circle,
        Trim1=[ifc_file.create_entity("IfcParameterValue", 0.0)],
        Trim2=[ifc_file.create_entity("IfcParameterValue", float(sweep_rad))],
        SenseAgreement=True,
        MasterRepresentation="PARAMETER",
    )
    start_cap = ifc_file.create_entity(
        "IfcPolyline",
        [
            ifc_file.create_entity("IfcCartesianPoint", (r_in, 0.0)),
            ifc_file.create_entity("IfcCartesianPoint", (r_out, 0.0)),
        ],
    )
    segments = [
        ifc_file.create_entity(
            "IfcCompositeCurveSegment",
            Transition="CONTINUOUS",
            SameSense=True,
            ParentCurve=outer_arc,
        ),
        ifc_file.create_entity(
            "IfcCompositeCurveSegment",
            Transition="CONTINUOUS",
            SameSense=True,
            ParentCurve=end_cap,
        ),
        ifc_file.create_entity(
            "IfcCompositeCurveSegment",
            Transition="CONTINUOUS",
            SameSense=False,
            ParentCurve=inner_arc,
        ),
        ifc_file.create_entity(
            "IfcCompositeCurveSegment",
            Transition="CONTINUOUS",
            SameSense=True,
            ParentCurve=start_cap,
        ),
    ]
    composite = ifc_file.create_entity(
        "IfcCompositeCurve",
        Segments=segments,
        SelfIntersect=False,
    )
    profile = ifc_file.create_entity(
        "IfcArbitraryClosedProfileDef",
        ProfileType="AREA",
        OuterCurve=composite,
    )
    solid_pos = ifc_file.create_entity(
        "IfcAxis2Placement3D",
        Location=ifc_file.create_entity("IfcCartesianPoint", (0.0, 0.0, 0.0)),
    )
    extrude_dir = ifc_file.create_entity("IfcDirection", (0.0, 0.0, 1.0))
    solid = ifc_file.create_entity(
        "IfcExtrudedAreaSolid",
        SweptArea=profile,
        Position=solid_pos,
        ExtrudedDirection=extrude_dir,
        Depth=float(height_m),
    )
    body_rep = ifc_file.create_entity(
        "IfcShapeRepresentation",
        ContextOfItems=body_ctx,
        RepresentationIdentifier="Body",
        RepresentationType="SweptSolid",
        Items=[solid],
    )
    return axis_rep, body_rep


def _story_elevation(graph: WallTopologyGraph) -> float:
    if graph.rooms:
        zs = np.array([room.z_floor_m for room in graph.rooms], dtype=np.float64)
        weights = np.array([max(room.area_m2, 1e-3) for room in graph.rooms], dtype=np.float64)
        order = np.argsort(zs)
        cum_w = np.cumsum(weights[order])
        idx = int(np.searchsorted(cum_w, 0.5 * cum_w[-1]))
        return float(zs[order[min(idx, len(order) - 1)]])
    if graph.walls:
        return float(np.median([wall.z_bottom_m for wall in graph.walls]))
    if graph.z_floor_median_m is not None:
        return float(graph.z_floor_median_m)
    return 0.0


def _cluster_rooms_by_z(rooms: tuple[RoomPolygon, ...]) -> list[tuple[float, list[RoomPolygon]]]:
    if not rooms:
        return []
    ordered = sorted(rooms, key=lambda room: room.z_floor_m)
    clusters: list[list[RoomPolygon]] = [[ordered[0]]]
    for room in ordered[1:]:
        anchor_z = float(np.median([member.z_floor_m for member in clusters[-1]]))
        if abs(room.z_floor_m - anchor_z) <= SLAB_STEP_TOLERANCE_M:
            clusters[-1].append(room)
        else:
            clusters.append([room])
    grouped: list[tuple[float, list[RoomPolygon]]] = []
    for cluster in clusters:
        weights = np.array([max(room.area_m2, 1e-3) for room in cluster], dtype=np.float64)
        zs = np.array([room.z_floor_m for room in cluster], dtype=np.float64)
        z_cluster = float(np.sum(zs * weights) / np.sum(weights))
        grouped.append((z_cluster, cluster))
    return grouped


def _wall_footprint_coords(wall: WallSegment) -> np.ndarray:
    """Return CCW 2D polygon vertices for a straight or curved wall footprint."""
    half_t = 0.5 * wall.thickness_m
    if wall.arc_radius_m is None:
        p1 = np.array(wall.p1_xy, dtype=np.float64)
        p2 = np.array(wall.p2_xy, dtype=np.float64)
        seg = p2 - p1
        length = float(np.hypot(seg[0], seg[1]))
        if length <= 1e-6:
            return np.empty((0, 2), dtype=np.float64)
        normal = np.array([-seg[1] / length, seg[0] / length], dtype=np.float64)
        return np.array(
            [
                p1 - normal * half_t,
                p2 - normal * half_t,
                p2 + normal * half_t,
                p1 + normal * half_t,
            ],
            dtype=np.float64,
        )
    cx, cy, radius_m, alpha_start, sweep_rad, _ = _curved_wall_params(wall)
    n_arc = max(12, int(math.ceil(sweep_rad * radius_m / 0.15)))
    angles = np.linspace(alpha_start, alpha_start + sweep_rad, n_arc + 1)
    r_out = radius_m + half_t
    r_in = max(radius_m - half_t, 0.05)
    outer = np.column_stack([cx + r_out * np.cos(angles), cy + r_out * np.sin(angles)])
    inner = np.column_stack([cx + r_in * np.cos(angles[::-1]), cy + r_in * np.sin(angles[::-1])])
    return np.vstack([outer, inner])


def _build_slab_polygons(
    rooms: list[RoomPolygon],
    walls: list[WallSegment],
) -> list[tuple[np.ndarray, list[np.ndarray]]]:
    """Build exact 2D slab (outer_ccw, holes_cw) polygons via Shapely union of rooms + walls.

    Unions room polygons together with their bounding wall footprints so slabs extend
    continuously under interior and exterior walls with zero gaps, zero raster staircasing
    on off-axis buildings, and preserved courtyards / light wells.
    """
    from shapely.geometry import MultiPolygon, Polygon
    from shapely.ops import unary_union

    geoms: list[Any] = []
    for room in rooms:
        ext = _orient_ring(room.exterior_xy, ccw=True)
        holes = [_orient_ring(hole, ccw=False).tolist() for hole in room.holes_xy]
        poly = Polygon(ext.tolist(), holes)
        if not poly.is_valid:
            poly = poly.buffer(0.0)
        if not poly.is_empty and poly.area > 1e-4:
            geoms.append(poly)

    for wall in walls:
        pts = _wall_footprint_coords(wall)
        if len(pts) < 3:
            continue
        poly = Polygon(pts.tolist())
        if not poly.is_valid:
            poly = poly.buffer(0.0)
        if not poly.is_empty and poly.area > 1e-4:
            geoms.append(poly)

    if not geoms:
        return []

    merged = unary_union(geoms)
    if not merged.is_valid:
        merged = merged.buffer(0.0)

    polygons: list[Any]
    if isinstance(merged, Polygon):
        polygons = [merged]
    elif isinstance(merged, MultiPolygon):
        polygons = list(merged.geoms)
    else:
        polygons = [geom for geom in getattr(merged, "geoms", ()) if isinstance(geom, Polygon)]

    out_slabs: list[tuple[np.ndarray, list[np.ndarray]]] = []
    for poly in polygons:
        if poly.is_empty or poly.area < 0.05:
            continue
        cleaned = poly.simplify(0.002, preserve_topology=True)
        if cleaned.is_empty or not isinstance(cleaned, Polygon):
            cleaned = poly
        for ext_ccw, holes_tup, _ in _normalize_slab_polygon(cleaned, min_area_m2=0.05):
            out_slabs.append((ext_ccw, list(holes_tup)))
    return out_slabs


def _polygons_intersect(poly_a: np.ndarray, poly_b: np.ndarray) -> bool:
    from shapely.geometry import Polygon

    ga = Polygon(poly_a.tolist())
    gb = Polygon(poly_b.tolist())
    if not ga.is_valid:
        ga = ga.buffer(0.0)
    if not gb.is_valid:
        gb = gb.buffer(0.0)
    return bool(ga.intersects(gb) and ga.intersection(gb).area > 1e-4)


def _attach_wall_qa_pset(
    ifc_file: Any, api: dict[str, Any], wall_el: Any, wall: WallSegment
) -> None:
    pset_qa = api["pset"].add_pset(ifc_file, product=wall_el, name="Pset_LaserScanverterQA")
    rmse_mm = float(round(wall.fit_rmse_m * 1000.0, 3))
    needs_review = wall_needs_review(wall)
    api["pset"].edit_pset(
        ifc_file,
        pset=pset_qa,
        properties={
            "WallID": int(wall.wall_id),
            "ThicknessSource": str(wall.thickness_source),
            "FitRMSE_mm": rmse_mm,
            "TileSupportFrac": float(round(wall.tile_support_frac, 4)),
            "MeanEntropy": float(round(wall.mean_entropy, 4)),
            "IsExternal": bool(wall.is_external),
            "IsCurved": bool(wall.arc_radius_m is not None),
            "IsInferredConnector": wall_is_inferred_connector(wall),
            "NeedsReview": needs_review,
        },
    )


def _attach_opening_qa_pset(
    ifc_file: Any,
    api: dict[str, Any],
    product: Any,
    opening: OpeningElement,
) -> None:
    pset_qa = api["pset"].add_pset(ifc_file, product=product, name="Pset_LaserScanverterQA")
    assumed_default = (
        "SINGLE_SWING_LEFT"
        if opening.kind == "door"
        else ("SINGLE_PANEL" if opening.kind == "window" else "NONE")
    )
    needs_review = bool(opening.confidence < 0.50 or opening.source == "pano_prior_only")
    api["pset"].edit_pset(
        ifc_file,
        pset=pset_qa,
        properties={
            "OpeningID": int(opening.opening_id),
            "HostWallID": int(opening.host_wall_id),
            "OpeningSource": str(opening.source),
            "Confidence": float(round(opening.confidence, 4)),
            "PanoramaCount": int(len(opening.panorama_image_ids)),
            "NeedsReview": needs_review,
            "SwingOrPanelAssumed": bool(opening.kind in ("door", "window")),
            "AssumedDefaultType": assumed_default,
        },
    )


def _attach_stair_void_qa_pset(
    ifc_file: Any,
    api: dict[str, Any],
    void_el: Any,
    void_id: int,
) -> None:
    pset_qa = api["pset"].add_pset(ifc_file, product=void_el, name="Pset_LaserScanverterQA")
    api["pset"].edit_pset(
        ifc_file,
        pset=pset_qa,
        properties={
            "OpeningID": int(void_id),
            "HostWallID": -1,
            "OpeningSource": "stairwell_void",
            "Confidence": 1.0,
            "PanoramaCount": 0,
        },
    )


def _attach_lining_pset(
    ifc_file: Any,
    api: dict[str, Any],
    product: Any,
    *,
    is_door: bool,
    lining_depth_m: float,
    lining_thickness_m: float = 0.05,
) -> None:
    if is_door:
        lining = ifc_file.create_entity(
            "IfcDoorLiningProperties",
            GlobalId=_new_guid(),
            Name="DoorLining",
            LiningDepth=float(lining_depth_m),
            LiningThickness=float(lining_thickness_m),
        )
        type_el = ifc_file.create_entity(
            "IfcDoorType",
            GlobalId=_new_guid(),
            Name=f"DoorType_{int(round(lining_depth_m * 1000.0))}mm",
            HasPropertySets=[lining],
            PredefinedType="DOOR",
            OperationType="SINGLE_SWING_LEFT",
        )
    else:
        lining = ifc_file.create_entity(
            "IfcWindowLiningProperties",
            GlobalId=_new_guid(),
            Name="WindowLining",
            LiningDepth=float(lining_depth_m),
            LiningThickness=float(lining_thickness_m),
        )
        type_el = ifc_file.create_entity(
            "IfcWindowType",
            GlobalId=_new_guid(),
            Name=f"WindowType_{int(round(lining_depth_m * 1000.0))}mm",
            HasPropertySets=[lining],
            PredefinedType="WINDOW",
            PartitioningType="SINGLE_PANEL",
        )
    api["type"].assign_type(ifc_file, related_objects=[product], relating_type=type_el)


def _new_guid() -> str:
    import ifcopenshell.guid

    return str(ifcopenshell.guid.new())


def _swap_connection_end(end_label: str) -> str:
    if end_label == "ATSTART":
        return "ATEND"
    if end_label == "ATEND":
        return "ATSTART"
    return end_label


def _curved_opening_depth(wall: WallSegment, opening_width_m: float) -> float:
    """Compute rectangular cutter depth with >= 0.10 m clearance on the inner curved face.

    Uses the inner wall radius R_in = R - t/2 so the full sagitta at the tighter inner arc
    is compensated: depth = t + 0.20 + 2 * sagitta(R_in, w).
    """
    radius_m = float(wall.arc_radius_m or 0.0)
    r_in = max(radius_m - 0.5 * wall.thickness_m, 0.05)
    half_w = 0.5 * opening_width_m
    if half_w >= r_in:
        sagitta_in = r_in
    else:
        sagitta_in = r_in - math.sqrt(max(r_in * r_in - half_w * half_w, 0.0))
    return float(wall.thickness_m + OPENING_OVERCUT_M + 2.0 * sagitta_in)


def export_ifc4_archicad(
    graphs: tuple[WallTopologyGraph, ...],
    manifest: IngestManifest,
    out_ifc_path: Path | str,
    *,
    stair_voids_by_level: dict[int, tuple[np.ndarray, ...]] | None = None,
) -> Path:
    """Serialize Tier 4 WallTopologyGraphs and Tier 1 IngestManifest to Archicad 28 IFC4 DTV."""
    if not graphs:
        raise ValueError("graphs must contain at least one WallTopologyGraph")

    for graph in graphs:
        for wall in graph.walls:
            if wall.thickness_m <= 0.0:
                raise ValueError(
                    f"WallSegment {wall.wall_id} thickness_m must be > 0, got {wall.thickness_m}"
                )
            if wall.arc_radius_m is not None and wall.arc_radius_m < 2.0:
                raise ValueError(
                    f"WallSegment {wall.wall_id} arc_radius_m must be >= 2.0, "
                    f"got {wall.arc_radius_m}"
                )

    _, api = _import_ifcopenshell()

    # Phase 1: Project hierarchy
    ifc_file = api["project"].create_file(version="IFC4")
    project_name = Path(manifest.path).stem or "LaserScanverterProject"
    project = api["root"].create_entity(ifc_file, ifc_class="IfcProject", name=project_name)
    site = api["root"].create_entity(ifc_file, ifc_class="IfcSite", name="Site")
    building = api["root"].create_entity(ifc_file, ifc_class="IfcBuilding", name="Building")
    api["aggregate"].assign_object(ifc_file, products=[site], relating_object=project)
    api["aggregate"].assign_object(ifc_file, products=[building], relating_object=site)

    # Phase 2: SI metre units (unit_scale == 1.0)
    unit_len = api["unit"].add_si_unit(ifc_file, unit_type="LENGTHUNIT", prefix=None)
    unit_area = api["unit"].add_si_unit(ifc_file, unit_type="AREAUNIT", prefix=None)
    unit_vol = api["unit"].add_si_unit(ifc_file, unit_type="VOLUMEUNIT", prefix=None)
    unit_angle = api["unit"].add_si_unit(ifc_file, unit_type="PLANEANGLEUNIT", prefix=None)
    api["unit"].assign_unit(ifc_file, units=[unit_len, unit_area, unit_vol, unit_angle])

    # Phase 3: Geometric representation contexts
    model_ctx = api["context"].add_context(ifc_file, context_type="Model")
    body_ctx = api["context"].add_context(
        ifc_file,
        context_type="Model",
        context_identifier="Body",
        target_view="MODEL_VIEW",
        parent=model_ctx,
    )
    plan_ctx = api["context"].add_context(ifc_file, context_type="Plan")
    axis_ctx = api["context"].add_context(
        ifc_file,
        context_type="Plan",
        context_identifier="Axis",
        target_view="GRAPH_VIEW",
        parent=plan_ctx,
    )

    # Phase 4: IfcMapConversion georeferencing (IfcSite remains at 0,0,0)
    shift = manifest.coord_frame.local_origin_shift
    crs_wkt = manifest.coord_frame.crs_wkt
    if any(abs(float(coord)) > 0.0 for coord in shift) or crs_wkt is not None:
        crs_name = "EPSG:LOCAL"
        if crs_wkt:
            crs_name = crs_wkt[:64]
        api["georeference"].add_georeferencing(ifc_file, ifc_class="IfcMapConversion")
        api["georeference"].edit_georeferencing(
            ifc_file,
            coordinate_operation={
                "Eastings": float(shift[0]),
                "Northings": float(shift[1]),
                "OrthogonalHeight": float(shift[2]),
                "XAxisAbscissa": 1.0,
                "XAxisOrdinate": 0.0,
                "Scale": 1.0,
            },
            projected_crs={
                "Name": crs_name,
                "Description": crs_wkt or "Local shifted frame",
            },
        )

    # Phase 5: Story stack and deduplicated wall/slab types
    ordered_graphs = tuple(sorted(graphs, key=lambda g: g.level_id))
    shared_material = api["material"].add_material(ifc_file, name="StructuralWallMaterial")
    slab_material = api["material"].add_material(ifc_file, name="StructuralSlabMaterial")

    wall_types: dict[tuple[float, bool], tuple[Any, Any]] = {}
    storey_by_level: dict[int, Any] = {}
    wall_el_by_key: dict[tuple[int, int], Any] = {}
    wall_seg_by_key: dict[tuple[int, int], WallSegment] = {}
    flipped_walls: set[tuple[int, int]] = set()
    curved_meta_by_key: dict[tuple[int, int], tuple[float, float, float, float, float, bool]] = {}

    for graph in ordered_graphs:
        elev_m = _story_elevation(graph)
        storey = api["root"].create_entity(
            ifc_file,
            ifc_class="IfcBuildingStorey",
            name=graph.label or f"L{graph.level_id + 1}",
        )
        storey.Elevation = float(elev_m)
        api["geometry"].edit_object_placement(
            ifc_file,
            product=storey,
            matrix=_placement_matrix((0.0, 0.0, elev_m), 0.0),
        )
        api["aggregate"].assign_object(ifc_file, products=[storey], relating_object=building)
        storey_by_level[graph.level_id] = storey

        # Phase 6: Walls (straight & curved) with Axis + uncut SweptSolid Body + LayerSetUsage
        for wall in graph.walls:
            type_key = (round(wall.thickness_m, 4), bool(wall.is_external))
            if type_key not in wall_types:
                kind_tag = "Ext" if wall.is_external else "Int"
                wt = api["root"].create_entity(
                    ifc_file,
                    ifc_class="IfcWallType",
                    name=f"Wall_{kind_tag}_{int(round(wall.thickness_m * 1000.0))}mm",
                    predefined_type="STANDARD",
                )
                mat_rel = api["material"].assign_material(
                    ifc_file,
                    products=[wt],
                    type="IfcMaterialLayerSet",
                )
                layer_set = mat_rel.RelatingMaterial
                layer = api["material"].add_layer(
                    ifc_file,
                    layer_set=layer_set,
                    material=shared_material,
                )
                api["material"].edit_layer(
                    ifc_file,
                    layer=layer,
                    attributes={"LayerThickness": float(wall.thickness_m)},
                )
                wall_types[type_key] = (wt, layer_set)

            wall_type, _ = wall_types[type_key]
            wall_el = api["root"].create_entity(
                ifc_file,
                ifc_class="IfcWall",
                name=f"Wall_{graph.level_id}_{wall.wall_id}",
                predefined_type="STANDARD",
            )
            api["type"].assign_type(ifc_file, related_objects=[wall_el], relating_type=wall_type)
            usage_rel = api["material"].assign_material(
                ifc_file,
                products=[wall_el],
                type="IfcMaterialLayerSetUsage",
            )
            usage = usage_rel.RelatingMaterial
            api["material"].edit_layer_usage(
                ifc_file,
                usage=usage,
                attributes={
                    "LayerSetDirection": "AXIS2",
                    "DirectionSense": "POSITIVE",
                    "OffsetFromReferenceLine": float(-0.5 * wall.thickness_m),
                },
            )

            height_m = float(wall.z_top_m - wall.z_bottom_m)
            key = (graph.level_id, wall.wall_id)
            if wall.arc_radius_m is None:
                dx = wall.p2_xy[0] - wall.p1_xy[0]
                dy = wall.p2_xy[1] - wall.p1_xy[1]
                length_m = float(math.hypot(dx, dy))
                if length_m <= 1e-6:
                    raise ValueError(f"Straight WallSegment {wall.wall_id} has zero length")
                yaw_rad = math.atan2(dy, dx)
                api["geometry"].edit_object_placement(
                    ifc_file,
                    product=wall_el,
                    matrix=_placement_matrix(
                        (wall.p1_xy[0], wall.p1_xy[1], wall.z_bottom_m), yaw_rad
                    ),
                )
                body_rep = api["geometry"].add_wall_representation(
                    ifc_file,
                    context=body_ctx,
                    length=length_m,
                    height=height_m,
                    thickness=float(wall.thickness_m),
                    direction_sense="POSITIVE",
                    offset=float(-0.5 * wall.thickness_m),
                )
                axis_poly = ifc_file.create_entity(
                    "IfcPolyline",
                    [
                        ifc_file.create_entity("IfcCartesianPoint", (0.0, 0.0)),
                        ifc_file.create_entity("IfcCartesianPoint", (length_m, 0.0)),
                    ],
                )
                axis_rep = ifc_file.create_entity(
                    "IfcShapeRepresentation",
                    ContextOfItems=axis_ctx,
                    RepresentationIdentifier="Axis",
                    RepresentationType="Curve2D",
                    Items=[axis_poly],
                )
            else:
                cx, cy, radius_m, alpha_start, sweep_rad, is_flipped = _curved_wall_params(wall)
                curved_meta_by_key[key] = (cx, cy, radius_m, alpha_start, sweep_rad, is_flipped)
                if is_flipped:
                    flipped_walls.add(key)
                api["geometry"].edit_object_placement(
                    ifc_file,
                    product=wall_el,
                    matrix=_placement_matrix((cx, cy, wall.z_bottom_m), alpha_start),
                )
                axis_rep, body_rep = _create_curved_wall_reps(
                    ifc_file,
                    body_ctx,
                    axis_ctx,
                    radius_m=radius_m,
                    sweep_rad=sweep_rad,
                    thickness_m=wall.thickness_m,
                    height_m=height_m,
                )

            api["geometry"].assign_representation(
                ifc_file, product=wall_el, representation=axis_rep
            )
            api["geometry"].assign_representation(
                ifc_file, product=wall_el, representation=body_rep
            )
            api["spatial"].assign_container(
                ifc_file,
                products=[wall_el],
                relating_structure=storey,
            )
            pset_common = api["pset"].add_pset(ifc_file, product=wall_el, name="Pset_WallCommon")
            api["pset"].edit_pset(
                ifc_file,
                pset=pset_common,
                properties={"IsExternal": bool(wall.is_external)},
            )
            _attach_wall_qa_pset(ifc_file, api, wall_el, wall)
            wall_el_by_key[key] = wall_el
            wall_seg_by_key[key] = wall

    # Phase 7: Wall junctions (after ALL wall solids exist; Issue #10054 workaround)
    for graph in ordered_graphs:
        for junction in graph.junctions:
            key_a = (graph.level_id, junction.wall_a_id)
            key_b = (graph.level_id, junction.wall_b_id)
            if key_a not in wall_el_by_key or key_b not in wall_el_by_key:
                raise RuntimeError(
                    f"Junction {junction.junction_id} references missing wall(s): "
                    f"{junction.wall_a_id}, {junction.wall_b_id}"
                )
            end_a = (
                _swap_connection_end(junction.end_a) if key_a in flipped_walls else junction.end_a
            )
            end_b = (
                _swap_connection_end(junction.end_b) if key_b in flipped_walls else junction.end_b
            )
            prio_a = max(0, min(100, int(junction.priority_a)))
            prio_b = max(0, min(100, int(junction.priority_b)))
            ifc_file.create_entity(
                "IfcRelConnectsPathElements",
                GlobalId=_new_guid(),
                RelatingElement=wall_el_by_key[key_a],
                RelatedElement=wall_el_by_key[key_b],
                RelatingPriorities=[prio_a],
                RelatedPriorities=[prio_b],
                RelatingConnectionType=end_a,
                RelatedConnectionType=end_b,
            )

    # Phase 8: Hosted openings, doors, and windows
    for graph in ordered_graphs:
        storey = storey_by_level[graph.level_id]
        for opening in graph.openings:
            host_key = (graph.level_id, opening.host_wall_id)
            if host_key not in wall_el_by_key:
                raise RuntimeError(
                    f"Opening {opening.opening_id} references missing wall {opening.host_wall_id}"
                )
            wall_el = wall_el_by_key[host_key]
            wall = wall_seg_by_key[host_key]
            open_w = float(opening.u_end_m - opening.u_start_m)
            open_h = float(opening.z_head_m - opening.z_sill_m)
            z_rel = float(opening.z_sill_m - wall.z_bottom_m)

            opening_el = api["root"].create_entity(
                ifc_file,
                ifc_class="IfcOpeningElement",
                name=f"Opening_{graph.level_id}_{opening.opening_id}",
                predefined_type="OPENING",
            )

            if wall.arc_radius_m is None:
                open_depth = float(wall.thickness_m + OPENING_OVERCUT_M)
                opening_el.ObjectPlacement = _create_relative_placement(
                    ifc_file,
                    wall_el.ObjectPlacement,
                    (float(opening.u_start_m), 0.0, z_rel),
                    yaw_rad=0.0,
                )
            else:
                _, _, radius_m, _, sweep_rad, is_flipped = curved_meta_by_key[host_key]
                arc_len = radius_m * sweep_rad
                u_mid = 0.5 * (opening.u_start_m + opening.u_end_m)
                u_mid_ifc = (arc_len - u_mid) if is_flipped else u_mid
                theta_mid = u_mid_ifc / radius_m
                open_depth = _curved_opening_depth(wall, open_w)
                tangent_yaw = theta_mid + 0.5 * math.pi
                # Shift origin -open_w/2 along local tangent so X:[0, open_w] centers on arc mid
                ox = radius_m * math.cos(theta_mid) - 0.5 * open_w * math.cos(tangent_yaw)
                oy = radius_m * math.sin(theta_mid) - 0.5 * open_w * math.sin(tangent_yaw)
                opening_el.ObjectPlacement = _create_relative_placement(
                    ifc_file,
                    wall_el.ObjectPlacement,
                    (ox, oy, z_rel),
                    yaw_rad=tangent_yaw,
                )

            open_rep = _create_extruded_box_rep(
                ifc_file,
                body_ctx,
                width_m=open_w,
                depth_m=open_depth,
                height_m=open_h,
            )
            api["geometry"].assign_representation(
                ifc_file, product=opening_el, representation=open_rep
            )
            api["feature"].add_feature(ifc_file, feature=opening_el, element=wall_el)
            _attach_opening_qa_pset(ifc_file, api, opening_el, opening)

            if opening.kind in ("door", "window"):
                is_door = opening.kind == "door"
                ifc_cls = "IfcDoor" if is_door else "IfcWindow"
                predef = "DOOR" if is_door else "WINDOW"
                filling_el = api["root"].create_entity(
                    ifc_file,
                    ifc_class=ifc_cls,
                    name=f"{predef.title()}_{graph.level_id}_{opening.opening_id}",
                    predefined_type=predef,
                )
                filling_el.OverallWidth = open_w
                filling_el.OverallHeight = open_h
                filling_el.ObjectPlacement = _create_relative_placement(
                    ifc_file,
                    opening_el.ObjectPlacement,
                    (0.0, float(-0.5 * wall.thickness_m), 0.0),
                    yaw_rad=0.0,
                )
                lining_dict = {
                    "LiningDepth": float(wall.thickness_m),
                    "LiningThickness": 0.05,
                    "LiningOffset": 0.0,
                }
                if is_door:
                    fill_rep = api["geometry"].add_door_representation(
                        ifc_file,
                        context=body_ctx,
                        overall_width=open_w,
                        overall_height=open_h,
                        operation_type="SINGLE_SWING_LEFT",
                        lining_properties=lining_dict,
                    )
                else:
                    fill_rep = api["geometry"].add_window_representation(
                        ifc_file,
                        context=body_ctx,
                        overall_width=open_w,
                        overall_height=open_h,
                        partition_type="SINGLE_PANEL",
                        lining_properties=lining_dict,
                    )
                api["geometry"].assign_representation(
                    ifc_file, product=filling_el, representation=fill_rep
                )
                api["feature"].add_filling(ifc_file, opening=opening_el, element=filling_el)
                api["spatial"].assign_container(
                    ifc_file,
                    products=[filling_el],
                    relating_structure=storey,
                )
                _attach_lining_pset(
                    ifc_file,
                    api,
                    filling_el,
                    is_door=is_door,
                    lining_depth_m=wall.thickness_m,
                )
                _attach_opening_qa_pset(ifc_file, api, filling_el, opening)

    # Phase 9: Story slabs, stairwell voids, and IfcSpace rooms
    slab_type_floor = api["root"].create_entity(
        ifc_file, ifc_class="IfcSlabType", name="FloorSlab_250mm", predefined_type="FLOOR"
    )
    floor_rel = api["material"].assign_material(
        ifc_file, products=[slab_type_floor], type="IfcMaterialLayerSet"
    )
    floor_ls = floor_rel.RelatingMaterial
    floor_layer = api["material"].add_layer(ifc_file, layer_set=floor_ls, material=slab_material)
    api["material"].edit_layer(
        ifc_file, layer=floor_layer, attributes={"LayerThickness": DEFAULT_SLAB_THICKNESS_M}
    )

    slab_type_roof = api["root"].create_entity(
        ifc_file, ifc_class="IfcSlabType", name="RoofSlab_250mm", predefined_type="ROOF"
    )
    roof_rel = api["material"].assign_material(
        ifc_file, products=[slab_type_roof], type="IfcMaterialLayerSet"
    )
    roof_ls = roof_rel.RelatingMaterial
    roof_layer = api["material"].add_layer(ifc_file, layer_set=roof_ls, material=slab_material)
    api["material"].edit_layer(
        ifc_file, layer=roof_layer, attributes={"LayerThickness": DEFAULT_SLAB_THICKNESS_M}
    )

    stair_void_counter = 0
    top_level_id = ordered_graphs[-1].level_id

    for graph in ordered_graphs:
        storey = storey_by_level[graph.level_id]
        wall_by_id = {wall.wall_id: wall for wall in graph.walls}
        clusters = _cluster_rooms_by_z(graph.rooms)
        level_voids = stair_voids_by_level.get(graph.level_id, ()) if stair_voids_by_level else ()
        emitted_floor_slabs: list[tuple[Any, np.ndarray]] = []

        if clusters:
            claimed_floor_polys: list[object] = []
            for c_idx, (z_floor_m, cluster_rooms) in enumerate(clusters):
                wall_ids: set[int] = set()
                for room in cluster_rooms:
                    wall_ids.update(room.bounding_wall_ids)
                cluster_walls = [wall_by_id[wid] for wid in wall_ids if wid in wall_by_id]
                if not cluster_walls:
                    cluster_walls = list(graph.walls)
                raw_slab_polys = _build_slab_polygons(cluster_rooms, cluster_walls)
                slab_polys: list[tuple[np.ndarray, tuple[np.ndarray, ...]]] = []
                for ext_raw, holes_raw in raw_slab_polys:
                    clipped_list, claimed_floor_polys = _clip_slab_against_claimed(
                        ext_raw, holes_raw, claimed_floor_polys
                    )
                    slab_polys.extend(clipped_list)
                for p_idx, (ext_ccw, courtyard_holes) in enumerate(slab_polys):
                    slab_el = api["root"].create_entity(
                        ifc_file,
                        ifc_class="IfcSlab",
                        name=f"FloorSlab_{graph.level_id}_{c_idx}_{p_idx}",
                        predefined_type="FLOOR",
                    )
                    api["type"].assign_type(
                        ifc_file, related_objects=[slab_el], relating_type=slab_type_floor
                    )
                    z_slab_base = float(z_floor_m - DEFAULT_SLAB_THICKNESS_M)
                    api["geometry"].edit_object_placement(
                        ifc_file,
                        product=slab_el,
                        matrix=_placement_matrix((0.0, 0.0, z_slab_base), 0.0),
                    )
                    slab_rep = api["geometry"].add_slab_representation(
                        ifc_file,
                        context=body_ctx,
                        depth=DEFAULT_SLAB_THICKNESS_M,
                        direction_sense="POSITIVE",
                        polyline=[(float(pt[0]), float(pt[1])) for pt in ext_ccw],
                    )
                    api["geometry"].assign_representation(
                        ifc_file, product=slab_el, representation=slab_rep
                    )
                    api["spatial"].assign_container(
                        ifc_file, products=[slab_el], relating_structure=storey
                    )
                    emitted_floor_slabs.append((slab_el, ext_ccw))

                    # Cut real courtyards / light wells as slab voids so they are never filled
                    for h_idx, hole_cw in enumerate(courtyard_holes):
                        hole_ccw = _orient_ring(hole_cw, ccw=True)
                        void_el = _create_slab_void_opening(
                            ifc_file,
                            api,
                            body_ctx,
                            slab_el,
                            hole_ccw,
                            name=f"CourtyardVoid_{graph.level_id}_{c_idx}_{h_idx}",
                            void_id=-(10_000 + graph.level_id * 100 + h_idx),
                        )
                        _ = void_el
        elif graph.walls:
            z_floor_m = _story_elevation(graph)
            slab_polys = _build_slab_polygons([], list(graph.walls))
            for p_idx, (ext_ccw, _) in enumerate(slab_polys):
                slab_el = api["root"].create_entity(
                    ifc_file,
                    ifc_class="IfcSlab",
                    name=f"FloorSlab_{graph.level_id}_{p_idx}",
                    predefined_type="FLOOR",
                )
                api["type"].assign_type(
                    ifc_file, related_objects=[slab_el], relating_type=slab_type_floor
                )
                api["geometry"].edit_object_placement(
                    ifc_file,
                    product=slab_el,
                    matrix=_placement_matrix((0.0, 0.0, z_floor_m - DEFAULT_SLAB_THICKNESS_M), 0.0),
                )
                slab_rep = api["geometry"].add_slab_representation(
                    ifc_file,
                    context=body_ctx,
                    depth=DEFAULT_SLAB_THICKNESS_M,
                    direction_sense="POSITIVE",
                    polyline=[(float(pt[0]), float(pt[1])) for pt in ext_ccw],
                )
                api["geometry"].assign_representation(
                    ifc_file, product=slab_el, representation=slab_rep
                )
                api["spatial"].assign_container(
                    ifc_file, products=[slab_el], relating_structure=storey
                )
                emitted_floor_slabs.append((slab_el, ext_ccw))

        # Cut duplex stairwell voids into intersecting FLOOR slabs
        for v_idx, void_ring in enumerate(level_voids):
            void_ccw = _orient_ring(void_ring, ccw=True)
            if len(void_ccw) < 3:
                continue
            for slab_el, slab_ext in emitted_floor_slabs:
                if _polygons_intersect(slab_ext, void_ccw):
                    stair_void_counter += 1
                    _create_slab_void_opening(
                        ifc_file,
                        api,
                        body_ctx,
                        slab_el,
                        void_ccw,
                        name=f"StairwellVoid_{graph.level_id}_{v_idx}",
                        void_id=-stair_void_counter,
                    )
                    break

        # Top story ROOF slab
        if graph.level_id == top_level_id and (graph.rooms or graph.walls):
            ceil_cands: list[float] = []
            if graph.rooms:
                ceil_cands.extend(float(room.z_ceil_m) for room in graph.rooms)
            elif graph.walls:
                ceil_cands.append(float(np.median([wall.z_top_m for wall in graph.walls])))
            if graph.openings:
                ceil_cands.extend(float(op.z_head_m) for op in graph.openings)
            z_ceil_m = max(ceil_cands) if ceil_cands else 0.0
            roof_polys = _build_slab_polygons(list(graph.rooms), list(graph.walls))
            for p_idx, (ext_ccw, _) in enumerate(roof_polys):
                roof_el = api["root"].create_entity(
                    ifc_file,
                    ifc_class="IfcSlab",
                    name=f"RoofSlab_{graph.level_id}_{p_idx}",
                    predefined_type="ROOF",
                )
                api["type"].assign_type(
                    ifc_file, related_objects=[roof_el], relating_type=slab_type_roof
                )
                api["geometry"].edit_object_placement(
                    ifc_file,
                    product=roof_el,
                    matrix=_placement_matrix((0.0, 0.0, z_ceil_m), 0.0),
                )
                roof_rep = api["geometry"].add_slab_representation(
                    ifc_file,
                    context=body_ctx,
                    depth=DEFAULT_SLAB_THICKNESS_M,
                    direction_sense="POSITIVE",
                    polyline=[(float(pt[0]), float(pt[1])) for pt in ext_ccw],
                )
                api["geometry"].assign_representation(
                    ifc_file, product=roof_el, representation=roof_rep
                )
                api["spatial"].assign_container(
                    ifc_file, products=[roof_el], relating_structure=storey
                )

        # Spaces (IfcSpace -> Archicad Zone)
        for room in graph.rooms:
            space_el = api["root"].create_entity(
                ifc_file,
                ifc_class="IfcSpace",
                name=room.name or f"Room_{graph.level_id}_{room.room_id}",
                predefined_type="INTERNAL",
            )
            space_el.LongName = room.name or f"Room {room.room_id}"
            api["geometry"].edit_object_placement(
                ifc_file,
                product=space_el,
                matrix=_placement_matrix((0.0, 0.0, room.z_floor_m), 0.0),
            )
            clear_ext, clear_holes, net_area_m2, net_perim_m = compute_clear_room_geometry(
                room, graph.walls
            )
            outer_curve = _create_closed_polyline_2d(ifc_file, clear_ext)
            if clear_holes:
                inner_curves = [_create_closed_polyline_2d(ifc_file, hole) for hole in clear_holes]
                space_profile = ifc_file.create_entity(
                    "IfcArbitraryProfileDefWithVoids",
                    ProfileType="AREA",
                    OuterCurve=outer_curve,
                    InnerCurves=inner_curves,
                )
            else:
                space_profile = ifc_file.create_entity(
                    "IfcArbitraryClosedProfileDef",
                    ProfileType="AREA",
                    OuterCurve=outer_curve,
                )
            space_h = max(float(room.z_ceil_m - room.z_floor_m), 0.10)
            solid_pos = ifc_file.create_entity(
                "IfcAxis2Placement3D",
                Location=ifc_file.create_entity("IfcCartesianPoint", (0.0, 0.0, 0.0)),
            )
            extrude_dir = ifc_file.create_entity("IfcDirection", (0.0, 0.0, 1.0))
            space_solid = ifc_file.create_entity(
                "IfcExtrudedAreaSolid",
                SweptArea=space_profile,
                Position=solid_pos,
                ExtrudedDirection=extrude_dir,
                Depth=space_h,
            )
            space_rep = ifc_file.create_entity(
                "IfcShapeRepresentation",
                ContextOfItems=body_ctx,
                RepresentationIdentifier="Body",
                RepresentationType="SweptSolid",
                Items=[space_solid],
            )
            api["geometry"].assign_representation(
                ifc_file, product=space_el, representation=space_rep
            )
            api["aggregate"].assign_object(ifc_file, products=[space_el], relating_object=storey)
            qto = api["pset"].add_qto(ifc_file, product=space_el, name="Qto_SpaceBaseQuantities")
            api["pset"].edit_qto(
                ifc_file,
                qto=qto,
                properties={
                    "GrossFloorArea": float(room.area_m2),
                    "NetFloorArea": float(net_area_m2),
                    "GrossPerimeter": float(room.perimeter_m),
                    "NetPerimeter": float(net_perim_m),
                    "FinishCeilingHeight": float(space_h),
                },
            )

    # Pre-write 1:1 count parity gate
    expected_walls = sum(len(g.walls) for g in ordered_graphs)
    expected_junctions = sum(len(g.junctions) for g in ordered_graphs)
    expected_doors = sum(1 for g in ordered_graphs for op in g.openings if op.kind == "door")
    expected_windows = sum(1 for g in ordered_graphs for op in g.openings if op.kind == "window")
    expected_spaces = sum(len(g.rooms) for g in ordered_graphs)

    actual_walls = len(ifc_file.by_type("IfcWall"))
    actual_junctions = len(ifc_file.by_type("IfcRelConnectsPathElements"))
    actual_doors = len(ifc_file.by_type("IfcDoor"))
    actual_windows = len(ifc_file.by_type("IfcWindow"))
    actual_spaces = len(ifc_file.by_type("IfcSpace"))

    if (
        actual_walls != expected_walls
        or actual_junctions != expected_junctions
        or actual_doors != expected_doors
        or actual_windows != expected_windows
        or actual_spaces != expected_spaces
    ):
        raise RuntimeError(
            "Pre-write 1:1 parity failure: "
            f"walls={actual_walls}/{expected_walls}, "
            f"junctions={actual_junctions}/{expected_junctions}, "
            f"doors={actual_doors}/{expected_doors}, "
            f"windows={actual_windows}/{expected_windows}, "
            f"spaces={actual_spaces}/{expected_spaces}"
        )

    out_path = Path(out_ifc_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ifc_file.write(str(out_path))
    LOGGER.info(
        "Wrote IFC4 Archicad DTV model to %s (%d walls, %d junctions, %d spaces)",
        out_path,
        actual_walls,
        actual_junctions,
        actual_spaces,
    )
    return out_path


def _create_slab_void_opening(
    ifc_file: Any,
    api: dict[str, Any],
    body_ctx: Any,
    slab_el: Any,
    void_ccw: np.ndarray,
    *,
    name: str,
    void_id: int,
) -> Any:
    void_el = api["root"].create_entity(
        ifc_file,
        ifc_class="IfcOpeningElement",
        name=name,
        predefined_type="OPENING",
    )
    void_el.ObjectPlacement = _create_relative_placement(
        ifc_file,
        slab_el.ObjectPlacement,
        (0.0, 0.0, -0.10),
        yaw_rad=0.0,
    )
    profile = ifc_file.create_entity(
        "IfcArbitraryClosedProfileDef",
        ProfileType="AREA",
        OuterCurve=_create_closed_polyline_2d(ifc_file, void_ccw),
    )
    solid_pos = ifc_file.create_entity(
        "IfcAxis2Placement3D",
        Location=ifc_file.create_entity("IfcCartesianPoint", (0.0, 0.0, 0.0)),
    )
    extrude_dir = ifc_file.create_entity("IfcDirection", (0.0, 0.0, 1.0))
    solid = ifc_file.create_entity(
        "IfcExtrudedAreaSolid",
        SweptArea=profile,
        Position=solid_pos,
        ExtrudedDirection=extrude_dir,
        Depth=float(DEFAULT_SLAB_THICKNESS_M + OPENING_OVERCUT_M),
    )
    void_rep = ifc_file.create_entity(
        "IfcShapeRepresentation",
        ContextOfItems=body_ctx,
        RepresentationIdentifier="Body",
        RepresentationType="SweptSolid",
        Items=[solid],
    )
    api["geometry"].assign_representation(ifc_file, product=void_el, representation=void_rep)
    api["feature"].add_feature(ifc_file, feature=void_el, element=slab_el)
    _attach_stair_void_qa_pset(ifc_file, api, void_el, void_id)
    return void_el
