import numpy as np
import pytest

from laserscanverter.benchmark import compare, geometry, run, topology


def test_translation_and_extra_geometry():
    pytest.importorskip("PIL")
    spec = {"grid": [100, 100, 0, 1, 0.01], "z": 0.5}
    ref = dict(row=np.full(81, 50), col=np.arange(10, 91))
    t = np.array(
        [
            [[0.1, 0.5, 0], [0.9, 0.5, 0], [0.9, 0.5, 1]],
            [[0.1, 0.5, 0], [0.9, 0.5, 1], [0.1, 0.5, 1]],
        ]
    )
    a = geometry([t], spec, ref)
    b = geometry([t + [0, 0.2, 0]], spec, ref)
    c = geometry([t, t + [0, 0.2, 0]], spec, ref)
    assert a["near10_pct"] == 100 and b["near10_pct"] == 0
    assert b["median_mm"] == pytest.approx(200)
    assert c["near10_pct"] == 100 and c["supported_pct"] == pytest.approx(50)
    with pytest.raises(ValueError):
        geometry([], spec, ref)


def test_missing_room_and_junction():
    g = dict(
        walls=[dict(wall_id=i) for i in [1, 2]],
        room_count=1,
        openings=[],
        junctions=[dict(wall_a_id=1, wall_b_id=2, end_a="ATEND", end_b="ATSTART")],
    )
    r = dict(
        exterior_xy=[[0, 0], [2, 0], [2, 2], [0, 2]],
        holes_xy=[[[0.5, 0.5], [0.5, 1.5], [1.5, 1.5], [1.5, 0.5]]],
    )
    floor = np.array([[1, 1], [0.25, 0.25]])
    a = dict(topology(g, [r], floor), export=True)
    b = dict(topology(dict(g, room_count=0, junctions=[]), [], floor), export=False)
    assert a["floor_pct"] == 50 and b["floor_pct"] == 0
    assert set(compare(b, a)) == {"components", "free_ends", "rooms", "export", "floor_pct"}
    assert compare(a, a) == []


def test_corrupt_reference(tmp_path):
    (tmp_path / "manifest.json").write_text("{}")
    with pytest.raises(ValueError, match="version"):
        run(tmp_path, tmp_path)


def test_missing_artifacts_are_flagged():
    assert compare({"error": "missing"}, {}) == ["ERROR"]
