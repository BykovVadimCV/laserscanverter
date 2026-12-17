"""Experimental, checkpoint-free geometric evidence for the shared vectorizer."""

from __future__ import annotations

import time

import numpy as np
from scipy import ndimage

from laserscanverter.contracts import (
    BEV_CHANNELS_14,
    SEM_CLASSES_8,
    BEVRasterBundle,
    ModelMetadata,
    SemanticBEVBundle,
)


def geometry_metadata() -> ModelMetadata:
    return ModelMetadata(
        schema_version="1.0",
        checkpoint_path="",
        sha256="",
        model_role="geometry",
        arch="physical_evidence_v1",
        in_channels=14,
        channel_names=BEV_CHANNELS_14,
        class_names=SEM_CLASSES_8,
        aux_heads=(),
        param_count=0,
        pixel_m=0.02,
        temperature=1.0,
        license_id="N/A",
    )


def geometric_bev(raster: BEVRasterBundle) -> SemanticBEVBundle:
    """Score surfaces from vertical occupancy, normal agreement and slab contact.

    Outputs are heuristic scores for the geometry solver, not calibrated probabilities.
    No learned weights, panorama priors or cached predictions enter this path.
    """
    start = time.perf_counter()
    if raster.channel_names != BEV_CHANNELS_14:
        raise ValueError("Physical evidence requires the 14 geometric channels")
    a = raster.tensor
    size = 2 * max(1, round(0.04 / raster.pixel_m)) + 1

    def peak(x):
        return ndimage.maximum_filter(x, size=size, mode="constant")

    def mean(x):
        return ndimage.uniform_filter(x, size=size, mode="constant")

    # Axial normals are invariant to opposite sides and scanner direction.
    weight = a[9] * a[10]
    coherent = np.hypot(mean(weight * a[11]), mean(weight * a[12])) / np.maximum(mean(weight), 1e-5)
    planar = peak(weight) * np.minimum(1.0, coherent)
    low, mid, high = (peak(a[k]) for k in range(3))
    span = np.clip(peak(a[13]), 0, 1)
    vertical = np.clip(peak(a[6]), 0, 1)
    # Require evidence at separated heights. Allow thin or occluded middle bands.
    across = np.minimum(low, high)
    continuity = np.maximum(np.minimum(across, mid), 0.55 * across)
    height = np.maximum(np.clip(continuity / 0.25, 0, 1), span)
    score = height * (0.2 + 0.55 * np.clip(planar / 0.55, 0, 1) + 0.25 * vertical)
    # Suppress isolated posts and noise, without axis-aligned snapping.
    labels, n = ndimage.label(score >= 0.28, structure=np.ones((3, 3)))
    boxes = ndimage.find_objects(labels)
    keep = np.zeros(n + 1, bool)
    for idx, box in enumerate(boxes, 1):
        if box is not None:
            keep[idx] = np.hypot(*(b.stop - b.start for b in box)) * raster.pixel_m >= 0.30
    wall = np.where(keep[labels] & raster.bev_context_mask, np.minimum(0.97, score), 0.0)
    # Room evidence requires supported interior or observed slab returns.
    slab = peak(a[3]) > 0
    inside = raster.interior_hull_mask | slab
    room = np.where(inside, 0.93, 0.06)
    prob = np.zeros((8, *raster.shape_hw), np.float32)
    prob[2] = wall
    prob[1] = room * (1 - wall)
    prob[0] = 1 - prob[1] - prob[2]
    np.clip(prob, 0, 1, out=prob)
    entropy = -np.sum(prob * np.log(np.maximum(prob, 1e-8)), axis=0) / np.log(8.0)
    ordered = np.sort(prob[:3], axis=0)
    return SemanticBEVBundle(
        schema_version="1.0",
        level_id=raster.level_id,
        label=raster.label,
        origin_xy=raster.origin_xy,
        local_origin_shift=raster.local_origin_shift,
        pixel_m=raster.pixel_m,
        shape_hw=raster.shape_hw,
        class_names=SEM_CLASSES_8,
        model_meta=geometry_metadata(),
        sem=prob.argmax(0).astype(np.uint8),
        prob=prob,
        entropy=entropy.astype(np.float32),
        margin=ordered[-1] - ordered[-2],
        tta_var=np.zeros(raster.shape_hw, np.float32),
        seen_mask=raster.seen_mask | (slab & raster.interior_hull_mask),
        dist_m=None,
        orient_cos2_sin2=None,
        heights_m=None,
        class7_gated_mask=np.zeros(raster.shape_hw, bool),
        class7_blobs_kept=0,
        class7_blobs_suppressed=0,
        inference_device="cpu",
        inference_elapsed_s=time.perf_counter() - start,
        peak_vram_mb=None,
    )
