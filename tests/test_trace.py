import json

import numpy as np
import pytest

from laserscanverter.trace import _cell, _floor, _lineage, _wall_regions, replay


def test_floor_partitions_and_row_direction():
    env = dict(z_floor_observed_mask=np.ones((1, 5), bool), hf_cell_m=1, hf_origin_xy=np.zeros(2))
    bev = dict(origin_xy=np.zeros(2), pixel_m=1, sem=np.array([[0] * 5, [1] * 5]))
    cells = [
        dict(
            polygon_xy=[[i, 0], [i + 1, 0], [i + 1, 1], [i, 1]],
            selected_by_solver=i >= 2,
            selected_after_cleanup=i >= 3,
        )
        for i in range(1, 5)
    ]
    rooms = [dict(exterior_xy=cells[-1]["polygon_xy"])]
    areas, gaps = _floor(env, bev, cells, [], rooms)
    assert list(areas.values()) == [1] * 5
    assert len(gaps) == 4 and all(g["semantic_ids"] == [1] for g in gaps)


def test_legacy_cell_requires_matching_area():
    pts = [[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]
    edges = [
        dict(cell_left=0, cell_right=-1, p1_xy=a, p2_xy=b)
        for a, b in zip(pts[:-1], pts[1:], strict=True)
    ]
    assert _cell(dict(cell_id=0, area_m2=1), edges).area == 1
    with pytest.raises(ValueError):
        _cell(dict(cell_id=0, area_m2=2), edges)


def test_face_paths_and_wall_regions():
    face = dict(face_id=3, p1_xy=[0, 0.5], p2_xy=[1, 0.5])
    bev = dict(origin_xy=np.zeros(2), pixel_m=1, sem=np.array([[2, 2], [2, 0]]))
    assert _wall_regions({}, bev, [face]) == [dict(pixels=2, bbox_xy=[0, 1, 2, 2])]
    e = dict(
        source_face_ids=[3],
        edge_id=1,
        cell_left=-1,
        cell_right=-1,
        selected_by_solver=False,
        selected_after_cleanup=False,
    )
    assert _lineage(face, dict(edges=[e]), [])["status"] == "no_adjacent_cell"
    e["cell_left"] = 0
    assert _lineage(face, dict(edges=[e]), [])["status"] == "solver_off"
    assert _lineage(face, {}, [])["segment_ids"] is None


def test_empty_arrangement_replay(tmp_path):
    base = str(tmp_path / "level_1_")
    graph = dict(
        level_id=1,
        rooms=[],
        room_count=0,
        wall_count=0,
        walls=[],
        warnings=["EMPTY_ARRANGEMENT"],
        milp_status=-1,
    )
    path = tmp_path / "level_1_topology.json"
    path.write_text(json.dumps(graph))
    (tmp_path / "level_1_cellplan_selection.json").write_text('{"faces":[]}')
    np.savez(
        base + "bev.npz",
        sem=np.array([[2]]),
        seen_mask=np.ones((1, 1)),
        origin_xy=np.zeros(2),
        pixel_m=1,
    )
    np.savez(
        base + "envelope.npz",
        z_floor_observed_mask=np.ones((1, 1), bool),
        hf_cell_m=1,
        hf_origin_xy=np.zeros(2),
        z_floor_median_m=0,
        z_ceil_median_m=2,
    )
    assert replay(path)["summary"]["vertical"] is None
    np.savez(base + "gates.npz", vertical=[5], semantic_gate=[0], after_rescue=[1])
    row = replay(path)["summary"]
    assert row["vertical"] == 5 and row["no_cell_m2"] == 1 and row["solver_off_m2"] == 0
