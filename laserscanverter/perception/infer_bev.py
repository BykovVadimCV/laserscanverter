from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
from scipy import ndimage

from laserscanverter.contracts import (
    BEVRasterBundle,
    ModelMetadata,
    SemanticBEVBundle,
)

DIST_MAX_M = 0.30
D4_VIEWS: tuple[tuple[int, bool], ...] = (
    (0, False),
    (1, False),
    (2, False),
    (3, False),
    (0, True),
    (1, True),
    (2, True),
    (3, True),
)


def make_hann_cola_window(tile_px: int, floor: float = 1e-4) -> np.ndarray:
    """Return 2D periodic Hann COLA window (tile_px, tile_px) in float32."""
    if tile_px <= 0:
        raise ValueError(f"tile_px must be positive, got {tile_px}")
    idx = np.arange(tile_px, dtype=np.float64)
    w1d = 0.5 - 0.5 * np.cos((2.0 * math.pi * idx) / float(tile_px))
    w2d = np.outer(w1d, w1d)
    return np.maximum(w2d, floor).astype(np.float32)


def compute_tile_origins(length: int, tile_px: int, overlap_px: int) -> tuple[int, ...]:
    """Compute 1D tile start coordinates covering [0, length) with the given overlap."""
    if tile_px <= 0 or overlap_px < 0 or overlap_px >= tile_px:
        raise ValueError(f"Invalid tiling geometry: tile_px={tile_px}, overlap_px={overlap_px}")
    if length <= tile_px:
        return (0,)
    stride = tile_px - overlap_px
    starts = list(range(0, length - tile_px, stride))
    last = length - tile_px
    if not starts or starts[-1] != last:
        starts.append(last)
    return tuple(starts)


def apply_d4_forward(
    tensor: np.ndarray,
    k: int,
    hflip: bool,
    *,
    cos2_sin2_indices: tuple[int, int] | None = None,
) -> np.ndarray:
    """Apply forward D4 transform (optional hflip then k*90 deg CCW) to (C, H, W) tensor."""
    view = tensor[:, :, ::-1] if hflip else tensor
    if k % 4 != 0:
        view = np.rot90(view, k=k % 4, axes=(-2, -1))
    transformed = np.ascontiguousarray(view)
    if cos2_sin2_indices is not None:
        c2_idx, s2_idx = cos2_sin2_indices
        c2_sign = -1.0 if (k % 2 == 1) else 1.0
        s2_sign = c2_sign * (-1.0 if hflip else 1.0)
        if c2_sign < 0.0:
            transformed[c2_idx] = -transformed[c2_idx]
        if s2_sign < 0.0:
            transformed[s2_idx] = -transformed[s2_idx]
    return transformed


def apply_d4_inverse_scalar(arr: np.ndarray, k: int, hflip: bool) -> np.ndarray:
    """Invert forward D4 transform on a scalar field (..., H, W)."""
    inv = np.rot90(arr, k=(4 - (k % 4)) % 4, axes=(-2, -1)) if (k % 4 != 0) else arr
    if hflip:
        inv = inv[..., :, ::-1]
    return inv


def apply_d4_inverse_orient(orient: np.ndarray, k: int, hflip: bool) -> np.ndarray:
    """Invert forward D4 transform on 180-deg periodic (cos 2theta, sin 2theta) field (2, H, W)."""
    inv = apply_d4_inverse_scalar(orient, k, hflip).copy()
    c2_sign = -1.0 if (k % 2 == 1) else 1.0
    s2_sign = c2_sign * (-1.0 if hflip else 1.0)
    if c2_sign < 0.0:
        inv[0] = -inv[0]
    if s2_sign < 0.0:
        inv[1] = -inv[1]
    return inv


def resolve_amp_policy(device: Any, amp_mode: str) -> tuple[Any | None, str]:
    """Select hardware-appropriate AMP dtype without allowing emulated BF16 on Turing GPUs."""
    import torch

    if amp_mode not in ("auto", "bf16", "fp16", "fp32"):
        raise ValueError(f"Unsupported amp_mode={amp_mode!r}; expected auto|bf16|fp16|fp32")

    if device.type == "cuda":
        major, _ = torch.cuda.get_device_capability(device)
        try:
            native_bf16 = bool(torch.cuda.is_bf16_supported(including_emulation=False))
        except TypeError:
            native_bf16 = major >= 8

        if amp_mode == "fp32":
            return None, f"{device} (fp32)"
        if amp_mode == "bf16":
            if major < 8 or not native_bf16:
                raise RuntimeError(
                    f"Requested amp_mode='bf16' on {device} (sm_{major}x) without native BF16"
                )
            return torch.bfloat16, f"{device} (bf16)"
        if amp_mode == "fp16":
            return torch.float16, f"{device} (fp16)"
        # auto
        if major >= 8 and native_bf16:
            return torch.bfloat16, f"{device} (bf16)"
        if major >= 7:
            return torch.float16, f"{device} (fp16)"
        return None, f"{device} (fp32)"

    if amp_mode == "bf16":
        return torch.bfloat16, "cpu (bf16)"
    if amp_mode == "fp16":
        raise RuntimeError("amp_mode='fp16' is not supported on CPU; use fp32 or bf16")
    return None, "cpu (fp32)"


def gate_class7_hallucinations(
    prob: np.ndarray,
    below_floor: np.ndarray,
    deep_below_mask: np.ndarray,
    sloped_stair_mask: np.ndarray,
    *,
    n_levels: int,
    overlap_other_level_mask: np.ndarray | None = None,
    min_blob_px: int = 25,
    context_dilate_px: int = 5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    """Suppress physically unsupported class-7 (stair_slab_opening) blobs and renormalize prob."""
    out_prob = prob.astype(np.float32, copy=True)
    sem = np.argmax(out_prob, axis=0).astype(np.uint8)
    height, width = sem.shape
    gated_mask = np.zeros((height, width), dtype=bool)

    if out_prob.shape[0] <= 7 or not np.any(sem == 7):
        return out_prob, sem, gated_mask, 0, 0

    struct_8 = np.ones((3, 3), dtype=int)
    labeled, n_comp = ndimage.label(sem == 7, structure=struct_8)
    kept = 0
    suppressed = 0

    for comp_id in range(1, n_comp + 1):
        blob = labeled == comp_id
        if int(blob.sum()) < min_blob_px:
            gated_mask |= blob
            suppressed += 1
            continue

        # Local bounding box slice avoids dilating over the entire full-floor raster.
        ys, xs = np.nonzero(blob)
        y0 = max(0, int(ys.min()) - context_dilate_px)
        y1 = min(height, int(ys.max()) + context_dilate_px + 1)
        x0 = max(0, int(xs.min()) - context_dilate_px)
        x1 = min(width, int(xs.max()) + context_dilate_px + 1)
        sub_blob = blob[y0:y1, x0:x1]
        sub_ctx = ndimage.binary_dilation(sub_blob, iterations=context_dilate_px)

        below_frac = float(np.mean(below_floor[y0:y1, x0:x1][sub_blob] > 0.05))
        deep_frac = float(np.mean(deep_below_mask[y0:y1, x0:x1][sub_ctx]))
        sloped_frac = float(np.mean(sloped_stair_mask[y0:y1, x0:x1][sub_ctx]))

        multi_story_ok = False
        if n_levels >= 2 and overlap_other_level_mask is not None:
            overlap_frac = float(np.mean(overlap_other_level_mask[y0:y1, x0:x1][sub_blob]))
            if overlap_frac >= 0.30 and (below_frac >= 0.05 or sloped_frac >= 0.05):
                multi_story_ok = True

        sunken_stair_ok = deep_frac >= 0.08 and sloped_frac >= 0.05

        if multi_story_ok or sunken_stair_ok:
            kept += 1
        else:
            gated_mask |= blob
            suppressed += 1

    if np.any(gated_mask):
        out_prob[7, gated_mask] = 0.0
        rem_sum = out_prob[:7, gated_mask].sum(axis=0)
        low_mass = rem_sum <= 1e-8
        if np.any(low_mass):
            g_rows, g_cols = np.nonzero(gated_mask)
            out_prob[:7, g_rows[low_mass], g_cols[low_mass]] = 0.0
            out_prob[1, g_rows[low_mass], g_cols[low_mass]] = 1.0
            rem_sum = np.where(low_mass, 1.0, rem_sum)
        out_prob[:7, gated_mask] /= rem_sum[None, :]
        sem = np.argmax(out_prob, axis=0).astype(np.uint8)

    return out_prob, sem, gated_mask, kept, suppressed


def _softmax_fp32(logits: np.ndarray, temperature: float) -> np.ndarray:
    scaled = logits / float(temperature)
    shifted = scaled - np.max(scaled, axis=0, keepdims=True)
    exps = np.exp(shifted)
    return (exps / np.maximum(np.sum(exps, axis=0, keepdims=True), 1e-12)).astype(np.float32)


def _run_tiled_single_view(
    model: Any,
    view_tensor: np.ndarray,
    *,
    tile_px: int,
    overlap_px: int,
    batch_size: int,
    device: Any,
    amp_dtype: Any | None,
    n_classes: int,
    has_aux: bool,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    import torch

    _, height, width = view_tensor.shape

    # Reflect-pad axes smaller than tile_px (single-tile uses next multiple of 32).
    if height <= tile_px and width <= tile_px:
        pad_h = (-height) % 32
        pad_w = (-width) % 32
        padded = (
            np.pad(view_tensor, ((0, 0), (0, pad_h), (0, pad_w)), mode="reflect")
            if (pad_h or pad_w)
            else view_tensor
        )
        batch_t = torch.from_numpy(np.ascontiguousarray(padded[None])).to(
            device=device, dtype=torch.float32
        )
        with torch.inference_mode():
            if amp_dtype is not None:
                with torch.amp.autocast(device.type, dtype=amp_dtype):
                    preds = model(batch_t)
            else:
                preds = model(batch_t)
        sem = preds["sem"][0, :, :height, :width].float().cpu().numpy()
        dist = (
            preds["dist"][0, 0, :height, :width].float().cpu().numpy()
            if (has_aux and "dist" in preds)
            else None
        )
        orient = (
            preds["orient"][0, :, :height, :width].float().cpu().numpy()
            if (has_aux and "orient" in preds)
            else None
        )
        heights = (
            preds["heights"][0, :, :height, :width].float().cpu().numpy()
            if (has_aux and "heights" in preds)
            else None
        )
        return sem, dist, orient, heights

    pad_h = max(0, tile_px - height)
    pad_w = max(0, tile_px - width)
    padded = (
        np.pad(view_tensor, ((0, 0), (0, pad_h), (0, pad_w)), mode="reflect")
        if (pad_h or pad_w)
        else view_tensor
    )
    _, pad_H, pad_W = padded.shape

    y_starts = compute_tile_origins(pad_H, tile_px, overlap_px)
    x_starts = compute_tile_origins(pad_W, tile_px, overlap_px)
    coords = [(y0, x0) for y0 in y_starts for x0 in x_starts]
    win = make_hann_cola_window(tile_px)

    sem_acc = np.zeros((n_classes, pad_H, pad_W), dtype=np.float32)
    dist_acc = np.zeros((pad_H, pad_W), dtype=np.float32) if has_aux else None
    orient_acc = np.zeros((2, pad_H, pad_W), dtype=np.float32) if has_aux else None
    heights_acc: np.ndarray | None = None
    weight_acc = np.zeros((pad_H, pad_W), dtype=np.float32)

    with torch.inference_mode():
        for b_start in range(0, len(coords), batch_size):
            batch_coords = coords[b_start : b_start + batch_size]
            tiles = np.stack(
                [padded[:, y0 : y0 + tile_px, x0 : x0 + tile_px] for y0, x0 in batch_coords],
                axis=0,
            )
            batch_t = torch.from_numpy(np.ascontiguousarray(tiles)).to(
                device=device, dtype=torch.float32
            )
            if amp_dtype is not None:
                with torch.amp.autocast(device.type, dtype=amp_dtype):
                    preds = model(batch_t)
            else:
                preds = model(batch_t)

            sem_np = preds["sem"].float().cpu().numpy()
            dist_np = preds["dist"].float().cpu().numpy() if (has_aux and "dist" in preds) else None
            orient_np = (
                preds["orient"].float().cpu().numpy() if (has_aux and "orient" in preds) else None
            )
            heights_np = (
                preds["heights"].float().cpu().numpy() if (has_aux and "heights" in preds) else None
            )
            if heights_np is not None and heights_acc is None:
                heights_acc = np.zeros((heights_np.shape[1], pad_H, pad_W), dtype=np.float32)

            for idx_b, (y0, x0) in enumerate(batch_coords):
                y1, x1 = y0 + tile_px, x0 + tile_px
                sem_acc[:, y0:y1, x0:x1] += sem_np[idx_b] * win[None, :, :]
                weight_acc[y0:y1, x0:x1] += win
                if dist_acc is not None and dist_np is not None:
                    dist_acc[y0:y1, x0:x1] += dist_np[idx_b, 0] * win
                if orient_acc is not None and orient_np is not None:
                    orient_acc[:, y0:y1, x0:x1] += orient_np[idx_b] * win[None, :, :]
                if heights_acc is not None and heights_np is not None:
                    heights_acc[:, y0:y1, x0:x1] += heights_np[idx_b] * win[None, :, :]

    inv_w = 1.0 / np.maximum(weight_acc, 1e-8)
    sem_out = (sem_acc * inv_w[None, :, :])[:, :height, :width]
    dist_out = (dist_acc * inv_w)[:height, :width] if dist_acc is not None else None
    orient_out = (
        (orient_acc * inv_w[None, :, :])[:, :height, :width] if orient_acc is not None else None
    )
    heights_out = (
        (heights_acc * inv_w[None, :, :])[:, :height, :width] if heights_acc is not None else None
    )
    return sem_out, dist_out, orient_out, heights_out


def infer_bev(
    raster: BEVRasterBundle,
    model: Any,
    meta: ModelMetadata,
    *,
    n_levels: int,
    overlap_other_level_mask: np.ndarray | None = None,
    tile_px: int = 512,
    overlap_px: int = 256,
    batch_size: int = 2,
    tta_d4: bool = True,
    device: str = "auto",
    amp_mode: str = "auto",
) -> SemanticBEVBundle:
    """Run bounded-VRAM Hann-blended tiled D4 TTA inference with uncertainty and Class-7 gating."""
    import torch

    if raster.channel_names != meta.channel_names:
        raise ValueError(
            f"Channel mismatch: raster has {raster.channel_names!r}, "
            f"model expects {meta.channel_names!r}"
        )
    if tile_px <= 0 or (tile_px % 32) != 0:
        raise ValueError(f"tile_px must be a positive multiple of 32, got {tile_px}")
    if overlap_px < 0 or overlap_px >= tile_px:
        raise ValueError(f"overlap_px must satisfy 0 <= overlap_px < tile_px, got {overlap_px}")
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")

    if device == "auto":
        first_param = next(model.parameters(), None)
        resolved_dev = first_param.device if first_param is not None else torch.device("cpu")
    else:
        resolved_dev = torch.device(device)
        if resolved_dev.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(f"Requested CUDA device {device!r} but CUDA is unavailable")

    amp_dtype, device_label = resolve_amp_policy(resolved_dev, amp_mode)
    model = model.to(resolved_dev)
    model.eval()

    height, width = raster.shape_hw
    n_classes = len(meta.class_names)
    has_aux = len(meta.aux_heads) > 0
    views = D4_VIEWS if tta_d4 else ((0, False),)

    cos2_sin2_indices: tuple[int, int] | None = None
    if "cos2_normal" in raster.channel_names and "sin2_normal" in raster.channel_names:
        cos2_sin2_indices = (
            raster.channel_names.index("cos2_normal"),
            raster.channel_names.index("sin2_normal"),
        )

    prob_sum = np.zeros((n_classes, height, width), dtype=np.float32)
    prob_sq_sum = np.zeros((n_classes, height, width), dtype=np.float32)
    dist_sum = np.zeros((height, width), dtype=np.float32) if has_aux else None
    orient_sum = np.zeros((2, height, width), dtype=np.float32) if has_aux else None
    heights_sum: np.ndarray | None = None

    if resolved_dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(resolved_dev)

    t0 = time.perf_counter()
    for k, hflip in views:
        view_in = apply_d4_forward(raster.tensor, k, hflip, cos2_sin2_indices=cos2_sin2_indices)
        sem_v, dist_v, orient_v, heights_v = _run_tiled_single_view(
            model,
            view_in,
            tile_px=tile_px,
            overlap_px=overlap_px,
            batch_size=batch_size,
            device=resolved_dev,
            amp_dtype=amp_dtype,
            n_classes=n_classes,
            has_aux=has_aux,
        )
        sem_inv = apply_d4_inverse_scalar(sem_v, k, hflip)
        prob_v = _softmax_fp32(sem_inv, meta.temperature)
        prob_sum += prob_v
        prob_sq_sum += prob_v * prob_v

        if dist_sum is not None and dist_v is not None:
            dist_sum += apply_d4_inverse_scalar(dist_v, k, hflip)
        if orient_sum is not None and orient_v is not None:
            orient_sum += apply_d4_inverse_orient(orient_v, k, hflip)
        if heights_v is not None:
            h_inv = apply_d4_inverse_scalar(heights_v, k, hflip)
            if heights_sum is None:
                heights_sum = np.zeros_like(h_inv, dtype=np.float32)
            heights_sum += h_inv

    elapsed_s = time.perf_counter() - t0
    peak_vram_mb: float | None = None
    if resolved_dev.type == "cuda":
        peak_vram_mb = float(torch.cuda.max_memory_allocated(resolved_dev) / 1e6)

    n_views = float(len(views))
    prob_mean = prob_sum / n_views
    tta_var = np.maximum((prob_sq_sum / n_views) - (prob_mean * prob_mean), 0.0).mean(axis=0)
    tta_var = tta_var.astype(np.float32)

    below_idx = raster.channel_names.index("below_floor")
    prob_gated, sem, gated_mask, kept_c7, supp_c7 = gate_class7_hallucinations(
        prob_mean,
        raster.tensor[below_idx],
        raster.deep_below_mask,
        raster.sloped_stair_mask,
        n_levels=n_levels,
        overlap_other_level_mask=overlap_other_level_mask,
    )

    p_clipped = np.clip(prob_gated, 1e-12, 1.0)
    entropy = (-np.sum(prob_gated * np.log(p_clipped), axis=0) / math.log(n_classes)).astype(
        np.float32
    )
    entropy = np.clip(entropy, 0.0, 1.0)

    top2 = np.partition(prob_gated, n_classes - 2, axis=0)[n_classes - 2 :]
    margin = np.clip(top2[1] - top2[0], 0.0, 1.0).astype(np.float32)

    dist_m = (
        ((dist_sum / n_views) * DIST_MAX_M).astype(np.float32) if dist_sum is not None else None
    )
    orient_out: np.ndarray | None = None
    if orient_sum is not None:
        orient_avg = orient_sum / n_views
        mag = np.hypot(orient_avg[0], orient_avg[1])
        strong = mag > 1e-4
        orient_out = np.zeros_like(orient_avg, dtype=np.float32)
        orient_out[0, strong] = (orient_avg[0, strong] / mag[strong]).astype(np.float32)
        orient_out[1, strong] = (orient_avg[1, strong] / mag[strong]).astype(np.float32)

    heights_out = (heights_sum / n_views).astype(np.float32) if heights_sum is not None else None

    return SemanticBEVBundle(
        schema_version="1.0",
        level_id=raster.level_id,
        label=raster.label,
        origin_xy=raster.origin_xy,
        local_origin_shift=raster.local_origin_shift,
        pixel_m=raster.pixel_m,
        shape_hw=raster.shape_hw,
        class_names=meta.class_names,
        model_meta=meta,
        sem=sem,
        prob=prob_gated,
        entropy=entropy,
        margin=margin,
        tta_var=tta_var,
        seen_mask=raster.seen_mask.copy(),
        dist_m=dist_m,
        orient_cos2_sin2=orient_out,
        heights_m=heights_out,
        class7_gated_mask=gated_mask,
        class7_blobs_kept=kept_c7,
        class7_blobs_suppressed=supp_c7,
        inference_device=device_label,
        inference_elapsed_s=elapsed_s,
        peak_vram_mb=peak_vram_mb,
    )
