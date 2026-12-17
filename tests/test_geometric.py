import json
from types import SimpleNamespace

import numpy as np
import pytest

from laserscanverter.contracts import BEV_CHANNELS_14
from laserscanverter.perception.geometric import geometric_bev


def test_height_evidence_rejects_isolated_and_middle_only_returns():
    a = np.zeros((14, 80, 80), np.float32)
    a[[0, 1, 2, 6, 9, 10, 11], 10:65, 20] = 1
    a[[1, 6, 9, 10, 11], 10:65, 45] = 1
    a[[0, 1, 2, 6, 9, 10, 11], 10, 70] = 1
    mask = np.ones((80, 80), bool)
    r = SimpleNamespace(
        tensor=a,
        channel_names=BEV_CHANNELS_14,
        shape_hw=mask.shape,
        bev_context_mask=mask,
        interior_hull_mask=mask,
        seen_mask=mask,
        pixel_m=0.02,
        level_id=0,
        label="L1",
        origin_xy=(0.0, 0.0),
        local_origin_shift=(0.0, 0.0, 0.0),
    )
    b = geometric_bev(r)
    assert b.sem[30, 20] == 2
    assert b.sem[30, 45] == b.sem[10, 70] == 1
    assert not b.prob[3:].any()
    assert np.allclose(b.prob.sum(0), 1)


def test_geometry_conversion_without_model(tmp_path, monkeypatch):
    pytest.importorskip("ifcopenshell")
    pytest.importorskip("matplotlib")
    from test_pipeline import _build_synthetic_e57

    from laserscanverter.cli import main
    from laserscanverter.trace import replay

    def forbidden(*a, **kw):
        pytest.fail("Geometry path called neural inference")

    monkeypatch.setattr("laserscanverter.pipeline.load_bev_model", forbidden)
    monkeypatch.setattr("laserscanverter.pipeline.infer_bev", forbidden)
    path = _build_synthetic_e57(tmp_path / "room.e57")
    debug = tmp_path / "debug"
    code = main(
        [
            "convert",
            str(path),
            "--out-dir",
            str(tmp_path / "output"),
            "--debug-dir",
            str(debug),
            "--perception",
            "geometry",
        ]
    )
    assert code in (0, 2)
    row = replay(debug / "level_0_topology.json")["summary"]
    assert row["rooms"] == 1 and row["walls"] == 4 and row["vertical"] > 0
    assert json.loads((tmp_path / "output/qa_summary.json").read_text())["passed"]
    assert main(["convert", str(path), "--out-dir", str(tmp_path / "neural")]) == 1
