"""Deterministic real/synthetic scan profiles in metres. No checkpoint required."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from laserscanverter.ingest import E57Stream


def distribution(values):
    a = np.asarray(values, dtype=float)
    a = a[np.isfinite(a)]
    return dict(
        n=int(a.size),
        quantiles=np.quantile(a, [0.05, 0.25, 0.5, 0.75, 0.95]).tolist() if a.size else None,
    )


def sample(chunks, limit=2_000_000, seed=2026):
    """Uniform bottom-k sample, invariant to E57 chunk boundaries and buffer reuse."""
    if limit < 1:
        raise ValueError("Positive sample size required")
    rng = np.random.default_rng(seed)
    total = 0
    points = np.empty((0, 3))
    keys = np.empty(0)
    for xyz in chunks:
        a = np.asarray(xyz)
        a = a[np.isfinite(a).all(axis=1)]
        total += len(a)
        scores = rng.random(len(a))
        if len(keys) == limit:
            keep = scores < keys.max()
            a, scores = a[keep], scores[keep]
        points = np.vstack((points, a))
        keys = np.concatenate((keys, scores))
        if len(keys) > limit:
            take = np.argpartition(keys, limit - 1)[:limit]
            points, keys = points[take], keys[take]
    if not total:
        raise ValueError("No finite points")
    return points[np.argsort(keys)], total


def surface(xyz, seed=2026):
    """PCA at point-weighted anchors. Reject rank-one and duplicate neighborhoods."""
    if len(xyz) < 12:
        return dict(anchors=len(xyz), valid=0)
    rng = np.random.default_rng(seed)
    anchors = xyz[rng.choice(len(xyz), min(20000, len(xyz)), replace=False)]
    tree = cKDTree(xyz)
    distance, idx = tree.query(anchors, k=32, distance_upper_bound=0.10)
    ok = idx < len(xyz)
    count = ok.sum(1)
    neighbors = xyz[np.minimum(idx, len(xyz) - 1)]
    mean = (neighbors * ok[:, :, None]).sum(1) / count[:, None]
    delta = (neighbors - mean[:, None]) * ok[:, :, None]
    cov = delta.transpose(0, 2, 1) @ delta / count[:, None, None]
    eig, vec = np.linalg.eigh(cov)
    valid = (count >= 12) & (eig[:, 1] > 1e-10)
    a, b, c = np.maximum(eig[valid], 0).T
    planar = (b - a) / c
    vertical = np.abs(vec[valid, 2, 0]) < 0.25
    return dict(
        anchors=len(anchors),
        valid=int(valid.sum()),
        spacing_mm=distribution(distance[:, 1] * 1000),
        planarity=distribution(planar),
        residual_mm=distribution(np.sqrt(a) * 1000),
        vertical_planar_residual_mm=distribution(np.sqrt(a[vertical & (planar >= 0.3)]) * 1000),
        neighborhood_radius_mm=distribution(
            np.max(np.where(ok, distance, 0), axis=1)[valid] * 1000
        ),
    )


def columns(xyz, lo, hi):
    """10 cm XY columns, ten equal relative-height bins excluding slab faces."""
    if not np.isfinite([lo, hi]).all() or hi - lo <= 0.30:
        raise ValueError("Invalid level bounds")
    low, high = lo + 0.15, hi - 0.15
    a = xyz[(xyz[:, 2] >= low) & (xyz[:, 2] < high)]
    if not len(a):
        return dict(points=0, occupied_columns=0)
    xy = np.floor(a[:, :2] * 10).astype(np.int64)
    _, ids, counts = np.unique(xy, axis=0, return_inverse=True, return_counts=True)
    bins = np.minimum(9, ((a[:, 2] - low) * 10 / (high - low)).astype(int))
    occ = np.zeros((len(counts), 10), bool)
    occ[ids.ravel(), bins] = True
    support = occ.sum(1)
    usable = counts >= 10
    both = occ[:, :2].any(1) & occ[:, -2:].any(1) & usable
    internal = (
        np.maximum.accumulate(occ, axis=1) & np.maximum.accumulate(occ[:, ::-1], axis=1)[:, ::-1]
    )
    gaps = (internal & ~occ).sum(1)
    mid = usable & ~occ[:, :2].any(1) & ~occ[:, -2:].any(1)
    return dict(
        points=len(a),
        occupied_columns=len(counts),
        points_per_occupied_column=distribution(counts),
        occupied_columns_per_height_bin=occ.sum(0).tolist(),
        eligible_columns=int(usable.sum()),
        vertical_support=distribution(support[usable] / 10),
        persistent_fraction=float((support[usable] >= 8).mean()) if usable.any() else None,
        mid_only_fraction=float(mid.sum() / usable.sum()) if usable.any() else None,
        bracketed_columns=int(both.sum()),
        missing_interior_bins=distribution(gaps[both]),
        interrupted_fraction=float((gaps[both] > 0).mean()) if both.any() else None,
    )


def profile(points, levels, seed=2026):
    result = []
    for lo, hi in levels:
        row = columns(points, lo, hi)
        interior = points[(points[:, 2] >= lo + 0.15) & (points[:, 2] < hi - 0.15)]
        result.append(dict(floor_m=lo, ceiling_m=hi, surface=surface(interior, seed), **row))
    return result


def counted_chunks(stream, levels, counters):
    """Count native E57 returns per occupied XY column before uniform sampling."""
    for chunk in stream.iter_all_chunks(reuse_buffers=True):
        a = chunk.xyz
        finite = np.isfinite(a).all(axis=1)
        for (lo, hi), counts in zip(levels, counters, strict=True):
            mask = finite & (a[:, 2] >= lo + 0.15) & (a[:, 2] < hi - 0.15)
            ij = np.floor(a[mask, :2].astype(float) * 10).astype(np.int64)
            if np.any((ij < -(2**31)) | (ij >= 2**31)):
                raise ValueError("XY outside supported 10 cm grid")
            keys = (ij[:, 0] << 32) | (ij[:, 1] & 0xFFFFFFFF)
            keys, n = np.unique(keys, return_counts=True)
            counts.update(dict(zip(keys.tolist(), n.tolist(), strict=True)))
        yield a


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--level", type=float, nargs=2, action="append", required=True, metavar=("FLOOR", "CEILING")
    )
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--limit", type=int, default=2_000_000)
    args = parser.parse_args()
    if args.output.resolve() == args.input.resolve():
        parser.error("Output must differ from input")
    if args.input.suffix.lower() == ".npz":
        with np.load(args.input) as data:
            points, total = sample([data["xyz"]], args.limit, args.seed)
        meta = dict(source="npz", input_finite=total)
    else:
        with E57Stream(args.input, chunk_size=500000) as stream:
            counters = [Counter() for _ in args.level]
            points, total = sample(
                counted_chunks(stream, args.level, counters),
                args.limit,
                args.seed,
            )
            m = stream.manifest
            meta = dict(
                source="e57",
                native_levels=[
                    dict(
                        points=sum(c.values()),
                        points_per_occupied_column=distribution(list(c.values())),
                    )
                    for c in counters
                ],
                input_finite=total,
                topology=m.scan_topology.value,
                stations=len(m.stations),
                origin_shift=m.coord_frame.local_origin_shift,
            )
    report = dict(
        schema=1,
        seed=args.seed,
        limit=args.limit,
        sampled=len(points),
        quantile_order=[0.05, 0.25, 0.50, 0.75, 0.95],
        levels=profile(points, args.level, args.seed),
        **meta,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
