import json
import sys

import numpy as np
import pytest

from laserscanverter.profile_scan import columns, main, sample, surface


def test_stream_sample_invariant():
    a = np.arange(900, dtype=float).reshape(-1, 3)
    a[0, 1] = np.nan
    x, n = sample([a], 20)
    y, m = sample(np.array_split(a, 19), 20)
    assert n == m == 299
    np.testing.assert_array_equal(x, y)
    with pytest.raises(ValueError):
        sample([a[:1]])


def test_pca_plane_and_noise():
    u, v = np.mgrid[:40, :40] * 0.01
    p = np.column_stack([u.ravel(), v.ravel(), np.zeros(u.size)])
    assert surface(p)["residual_mm"]["quantiles"][2] == 0
    p[:, 2] = np.random.default_rng(0).normal(0, 0.002, len(p))
    assert 1 < surface(p)["residual_mm"]["quantiles"][2] < 3
    assert surface(np.zeros((50, 3)))["valid"] == 0


def test_bracketed_gaps_and_mid_only():
    z = np.arange(10) * 0.2 + 0.25
    points = np.array(
        [
            (x, 0, h)
            for x, hs in [(0, z), (-0.2, z[[0, 1, 8, 9]]), (0.2, z[4:6])]
            for h in hs
            for _ in range(5)
        ]
    )
    row = columns(points, 0, 2.3)
    assert row["bracketed_columns"] == 2
    assert row["interrupted_fraction"] == 0.5
    assert row["mid_only_fraction"] == pytest.approx(1 / 3)
    assert columns(points, 5, 9)["points"] == 0
    with pytest.raises(ValueError):
        columns(points, 3, 2)


def test_e57(tmp_path, monkeypatch):
    from test_pipeline import _build_synthetic_e57

    path = _build_synthetic_e57(tmp_path / "room.e57")
    dest = tmp_path / "result.json"
    monkeypatch.setattr(
        sys, "argv", ["profile", str(path), str(dest), "--level", "0", "2.8", "--limit", "1000"]
    )
    main()
    row = json.loads(dest.read_text())
    assert row["sampled"] == 1000
    assert row["native_levels"][0]["points"] > row["sampled"]
    assert row["levels"][0]["points"] < 1000
