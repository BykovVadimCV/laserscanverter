from __future__ import annotations

import hashlib
import pickle
import warnings
from pathlib import Path
from typing import Any

from laserscanverter.contracts import (
    BEV_CHANNELS_8,
    BEV_CHANNELS_14,
    SEM_CLASSES_8,
    ModelMetadata,
)

BLOCKED_LICENSES: frozenset[str] = frozenset(
    {
        "cc-by-nc",
        "cc-by-nc-4.0",
        "cc-by-nc-sa",
        "cc-by-nc-sa-4.0",
        "nvidia-nc",
        "non-commercial",
        "research-only",
        "ade20k-nc",
    }
)


def _import_torch() -> Any:
    try:
        import torch
    except ImportError as exc:
        raise ImportError(
            "PyTorch is required for Tier 3 model loading/inference; "
            "install with: pip install laserscanverter[perception]"
        ) from exc
    return torch


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(1 << 20)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _load_checkpoint_raw(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    torch = _import_torch()
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {path}")
    try:
        loaded = torch.load(path, map_location="cpu", weights_only=True)
    except (pickle.UnpicklingError, RuntimeError):
        warnings.warn(
            f"Checkpoint {path.name} requires weights_only=False due to legacy pickled metadata",
            RuntimeWarning,
            stacklevel=2,
        )
        loaded = torch.load(path, map_location="cpu", weights_only=False)

    if not isinstance(loaded, dict):
        raise ValueError(f"Expected checkpoint dict in {path}, got {type(loaded).__name__}")

    if "state_dict" in loaded and isinstance(loaded["state_dict"], dict):
        state_dict = loaded["state_dict"]
    elif "model" in loaded and isinstance(loaded["model"], dict):
        state_dict = loaded["model"]
    else:
        state_dict = loaded

    if not state_dict:
        raise ValueError(f"Checkpoint {path} contains an empty state_dict")
    return loaded, state_dict


def _validate_license(license_id: str) -> None:
    norm = license_id.strip().lower()
    if (
        norm in BLOCKED_LICENSES
        or "nc-" in norm
        or norm.endswith("-nc")
        or "non-commercial" in norm
    ):
        raise ValueError(
            f"Blocked non-commercial model license_id={license_id!r}; "
            "only commercial-safe Apache-2.0, MIT, BSD-3-Clause, or first-party weights are allowed"
        )


def _channel_names_for_count(in_channels: int) -> tuple[str, ...]:
    if in_channels == 8:
        return BEV_CHANNELS_8
    if in_channels == 14:
        return BEV_CHANNELS_14
    raise ValueError(
        f"Unsupported in_channels={in_channels} without explicit channel_names metadata; "
        "expected 8 or 14"
    )


def _infer_arch_and_shapes(
    state_dict: dict[str, Any],
) -> tuple[str, int, int, tuple[str, ...]]:
    keys = set(state_dict.keys())
    if "stem.0.weight" in keys and "u0.conv.0.weight" in keys and "sem.weight" in keys:
        stem_w = state_dict["stem.0.weight"]
        u0_w = state_dict["u0.conv.0.weight"]
        sem_w = state_dict["sem.weight"]
        width = int(stem_w.shape[0])
        in_channels = int(stem_w.shape[1])
        expected_u0_in = (width // 2) + in_channels
        if int(u0_w.shape[1]) != expected_u0_in:
            raise ValueError(
                f"PlanNet u0.conv.0.weight has {int(u0_w.shape[1])} input channels, "
                f"expected {expected_u0_in} (dec_ch={width // 2} + in_channels={in_channels})"
            )
        n_classes = int(sem_w.shape[0])
        aux_heads: tuple[str, ...] = ("dist", "orient", "heights") if "reg.weight" in keys else ()
        return "plannet_resnet34", in_channels, n_classes, aux_heads

    if (
        "encoder.conv1.weight" in keys
        and "decoder.blocks.0.conv1.0.weight" in keys
        and "segmentation_head.0.weight" in keys
    ):
        in_channels = int(state_dict["encoder.conv1.weight"].shape[1])
        out_channels = int(state_dict["segmentation_head.0.weight"].shape[0])
        if "encoder.layer4.0.conv3.weight" in keys:
            arch = "smp_unet_resnet50"
        elif "encoder.layer2.3.conv1.weight" in keys:
            arch = "smp_unet_resnet34"
        else:
            arch = "smp_unet_resnet18"
        if out_channels == 13:
            return arch, in_channels, 8, ("dist", "orient", "heights")
        return arch, in_channels, out_channels, ()

    sample = sorted(keys)[:8]
    raise ValueError(f"Unrecognized BEV checkpoint state_dict keys (sample: {sample})")


def describe_checkpoint(path: str | Path) -> ModelMetadata:
    """Inspect a BEV checkpoint on CPU and return an audited ModelMetadata descriptor."""
    ckpt_path = Path(path)
    loaded, state_dict = _load_checkpoint_raw(ckpt_path)
    sha256 = _sha256_file(ckpt_path)

    meta_header = loaded.get("laserscanverter_meta")
    if isinstance(meta_header, dict):
        license_id = str(meta_header.get("license_id", "proprietary-clean"))
        _validate_license(license_id)
        arch = str(meta_header["arch"])
        in_channels = int(meta_header["in_channels"])
        channel_names = tuple(str(c) for c in meta_header["channel_names"])
        class_names = tuple(str(c) for c in meta_header.get("class_names", SEM_CLASSES_8))
        aux_heads = tuple(str(h) for h in meta_header.get("aux_heads", ()))
        pixel_m = float(meta_header.get("pixel_m", 0.02))
        temperature = float(meta_header.get("temperature", 1.0))
        model_role = str(meta_header.get("model_role", "bev_seg"))
        expanded_raw = meta_header.get("expanded_from_channels")
        expanded_from = None if expanded_raw is None else int(expanded_raw)
    else:
        arch, in_channels, n_classes, aux_heads = _infer_arch_and_shapes(state_dict)
        channel_names = _channel_names_for_count(in_channels)
        class_names = (
            SEM_CLASSES_8
            if n_classes == len(SEM_CLASSES_8)
            else tuple(f"class_{idx}" for idx in range(n_classes))
        )
        pixel_m = 0.02
        temperature = 1.0
        model_role = "bev_seg"
        license_id = "proprietary-clean"
        expanded_from = None

    param_count = sum(
        int(tensor.numel())
        for name, tensor in state_dict.items()
        if not name.endswith("num_batches_tracked") and hasattr(tensor, "numel")
    )

    return ModelMetadata(
        schema_version="1.0",
        checkpoint_path=str(ckpt_path),
        sha256=sha256,
        model_role=model_role,
        arch=arch,
        in_channels=in_channels,
        channel_names=channel_names,
        class_names=class_names,
        aux_heads=aux_heads,
        param_count=param_count,
        pixel_m=pixel_m,
        temperature=temperature,
        license_id=license_id,
        expanded_from_channels=expanded_from,
    )


def build_plannet_resnet34(
    in_channels: int = 8,
    n_classes: int = 8,
    width: int = 64,
    aux_channels: int = 0,
    has_reg: bool = True,
) -> Any:
    """Construct pure-PyTorch native PlanNet matching simscan/net.py and best_wall.pt."""
    torch = _import_torch()
    import torch.nn.functional as F
    from torch import nn

    class _BasicBlock(nn.Module):
        def __init__(self, cin: int, cout: int, stride: int = 1) -> None:
            super().__init__()
            self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
            self.b1 = nn.BatchNorm2d(cout)
            self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
            self.b2 = nn.BatchNorm2d(cout)
            self.down: nn.Module | None = None
            if stride != 1 or cin != cout:
                self.down = nn.Sequential(
                    nn.Conv2d(cin, cout, 1, stride, bias=False),
                    nn.BatchNorm2d(cout),
                )

        def forward(self, x: Any) -> Any:
            y = F.relu(self.b1(self.c1(x)), inplace=True)
            y = self.b2(self.c2(y))
            skip = x if self.down is None else self.down(x)
            return F.relu(y + skip, inplace=True)

    def _make_layer(cin: int, cout: int, blocks: int, stride: int) -> Any:
        return nn.Sequential(
            _BasicBlock(cin, cout, stride),
            *[_BasicBlock(cout, cout) for _ in range(blocks - 1)],
        )

    class _UpBlock(nn.Module):
        def __init__(self, cin: int, cskip: int, cout: int) -> None:
            super().__init__()
            self.conv = nn.Sequential(
                nn.Conv2d(cin + cskip, cout, 3, padding=1, bias=False),
                nn.BatchNorm2d(cout),
                nn.ReLU(inplace=True),
                nn.Conv2d(cout, cout, 3, padding=1, bias=False),
                nn.BatchNorm2d(cout),
                nn.ReLU(inplace=True),
            )

        def forward(self, x: Any, skip: Any = None) -> Any:
            x = F.interpolate(x, scale_factor=2, mode="nearest")
            if skip is not None:
                x = torch.cat([x, skip], dim=1)
            return self.conv(x)

    class PlanNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            w = width
            self.stem = nn.Sequential(
                nn.Conv2d(in_channels, w, 7, 2, 3, bias=False),
                nn.BatchNorm2d(w),
                nn.ReLU(inplace=True),
            )
            self.pool = nn.MaxPool2d(3, 2, 1)
            self.l1 = _make_layer(w, w, 3, 1)
            self.l2 = _make_layer(w, 2 * w, 4, 2)
            self.l3 = _make_layer(2 * w, 4 * w, 6, 2)
            self.l4 = _make_layer(4 * w, 8 * w, 3, 2)
            self.u4 = _UpBlock(8 * w, 4 * w, 4 * w)
            self.u3 = _UpBlock(4 * w, 2 * w, 2 * w)
            self.u2 = _UpBlock(2 * w, w, w)
            self.u1 = _UpBlock(w, w, w // 2)
            self.u0 = _UpBlock(w // 2, in_channels, w // 2)
            self.sem = nn.Conv2d(w // 2, n_classes, 1)
            self.aux = nn.Conv2d(w // 2, aux_channels, 1) if aux_channels else None
            self.reg = nn.Conv2d(w // 2, 5, 1) if has_reg else None

        def forward(self, x: Any) -> dict[str, Any]:
            height, width_px = x.shape[-2:]
            pad_h, pad_w = (-height) % 32, (-width_px) % 32
            if pad_h or pad_w:
                x = F.pad(x, (0, pad_w, 0, pad_h))
            s0 = x
            s1 = self.stem(x)
            s2 = self.l1(self.pool(s1))
            s3 = self.l2(s2)
            s4 = self.l3(s3)
            y = self.l4(s4)
            y = self.u4(y, s4)
            y = self.u3(y, s3)
            y = self.u2(y, s2)
            y = self.u1(y, s1)
            y = self.u0(y, s0)
            y = y[..., :height, :width_px]
            preds: dict[str, Any] = {"sem": self.sem(y)}
            if self.reg is not None:
                reg = self.reg(y)
                preds["dist"] = torch.sigmoid(reg[:, :1])
                preds["orient"] = F.normalize(reg[:, 1:3], dim=1, eps=1e-6)
                preds["heights"] = torch.sigmoid(reg[:, 3:5])
            if self.aux is not None:
                preds["aux"] = self.aux(y)
            return preds

    return PlanNet()


def build_smp_unet_resnet(
    arch: str,
    in_channels: int = 8,
    out_channels: int = 8,
) -> Any:
    """Construct pure-PyTorch smp.Unet ResNet-18/34/50 mirror without smp dependency."""
    torch = _import_torch()
    import torch.nn.functional as F
    from torch import nn

    if arch == "smp_unet_resnet18":
        layers = (2, 2, 2, 2)
        bottleneck = False
        enc_chs = (in_channels, 64, 64, 128, 256, 512)
    elif arch == "smp_unet_resnet34":
        layers = (3, 4, 6, 3)
        bottleneck = False
        enc_chs = (in_channels, 64, 64, 128, 256, 512)
    elif arch == "smp_unet_resnet50":
        layers = (3, 4, 6, 3)
        bottleneck = True
        enc_chs = (in_channels, 64, 256, 512, 1024, 2048)
    else:
        raise ValueError(f"Unsupported smp_unet arch={arch!r}")

    class _ResBasic(nn.Module):
        expansion = 1

        def __init__(self, cin: int, planes: int, stride: int = 1, downsample: Any = None) -> None:
            super().__init__()
            self.conv1 = nn.Conv2d(cin, planes, 3, stride=stride, padding=1, bias=False)
            self.bn1 = nn.BatchNorm2d(planes)
            self.relu = nn.ReLU(inplace=True)
            self.conv2 = nn.Conv2d(planes, planes, 3, stride=1, padding=1, bias=False)
            self.bn2 = nn.BatchNorm2d(planes)
            self.downsample = downsample

        def forward(self, x: Any) -> Any:
            identity = x if self.downsample is None else self.downsample(x)
            y = self.relu(self.bn1(self.conv1(x)))
            y = self.bn2(self.conv2(y))
            return self.relu(y + identity)

    class _ResBottleneck(nn.Module):
        expansion = 4

        def __init__(self, cin: int, planes: int, stride: int = 1, downsample: Any = None) -> None:
            super().__init__()
            self.conv1 = nn.Conv2d(cin, planes, 1, bias=False)
            self.bn1 = nn.BatchNorm2d(planes)
            self.conv2 = nn.Conv2d(planes, planes, 3, stride=stride, padding=1, bias=False)
            self.bn2 = nn.BatchNorm2d(planes)
            self.conv3 = nn.Conv2d(planes, planes * 4, 1, bias=False)
            self.bn3 = nn.BatchNorm2d(planes * 4)
            self.relu = nn.ReLU(inplace=True)
            self.downsample = downsample

        def forward(self, x: Any) -> Any:
            identity = x if self.downsample is None else self.downsample(x)
            y = self.relu(self.bn1(self.conv1(x)))
            y = self.relu(self.bn2(self.conv2(y)))
            y = self.bn3(self.conv3(y))
            return self.relu(y + identity)

    class _ResNetEncoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.inplanes = 64
            self.conv1 = nn.Conv2d(in_channels, 64, 7, stride=2, padding=3, bias=False)
            self.bn1 = nn.BatchNorm2d(64)
            self.relu = nn.ReLU(inplace=True)
            self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)
            block_cls = _ResBottleneck if bottleneck else _ResBasic
            self.layer1 = self._make_stage(block_cls, 64, layers[0], stride=1)
            self.layer2 = self._make_stage(block_cls, 128, layers[1], stride=2)
            self.layer3 = self._make_stage(block_cls, 256, layers[2], stride=2)
            self.layer4 = self._make_stage(block_cls, 512, layers[3], stride=2)

        def _make_stage(self, block_cls: Any, planes: int, count: int, stride: int) -> Any:
            downsample = None
            out_ch = planes * block_cls.expansion
            if stride != 1 or self.inplanes != out_ch:
                downsample = nn.Sequential(
                    nn.Conv2d(self.inplanes, out_ch, 1, stride=stride, bias=False),
                    nn.BatchNorm2d(out_ch),
                )
            blocks = [block_cls(self.inplanes, planes, stride, downsample)]
            self.inplanes = out_ch
            for _ in range(1, count):
                blocks.append(block_cls(self.inplanes, planes))
            return nn.Sequential(*blocks)

        def forward(self, x: Any) -> list[Any]:
            s0 = self.relu(self.bn1(self.conv1(x)))
            s1 = self.layer1(self.maxpool(s0))
            s2 = self.layer2(s1)
            s3 = self.layer3(s2)
            s4 = self.layer4(s3)
            return [x, s0, s1, s2, s3, s4]

    def _conv2d_relu(cin: int, cout: int) -> Any:
        return nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
        )

    class _DecoderBlock(nn.Module):
        def __init__(self, cin: int, cskip: int, cout: int) -> None:
            super().__init__()
            self.conv1 = _conv2d_relu(cin + cskip, cout)
            self.attention1 = nn.Identity()
            self.conv2 = _conv2d_relu(cout, cout)
            self.attention2 = nn.Identity()

        def forward(self, x: Any, skip: Any = None) -> Any:
            x = F.interpolate(x, scale_factor=2, mode="nearest")
            if skip is not None:
                x = torch.cat([x, skip], dim=1)
                x = self.attention1(x)
            x = self.conv1(x)
            x = self.conv2(x)
            return self.attention2(x)

    class _UnetDecoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            dec_chs = (256, 128, 64, 32, 16)
            in_chs = (enc_chs[5], dec_chs[0], dec_chs[1], dec_chs[2], dec_chs[3])
            skip_chs = (enc_chs[4], enc_chs[3], enc_chs[2], enc_chs[1], 0)
            self.center = nn.Identity()
            self.blocks = nn.ModuleList(
                [
                    _DecoderBlock(ic, sc, oc)
                    for ic, sc, oc in zip(in_chs, skip_chs, dec_chs, strict=True)
                ]
            )

        def forward(self, features: list[Any]) -> Any:
            skips = features[1:-1][::-1]
            x = self.center(features[-1])
            for idx, block in enumerate(self.blocks):
                skip = skips[idx] if idx < len(skips) else None
                x = block(x, skip)
            return x

    class SmpUnetResNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = _ResNetEncoder()
            self.decoder = _UnetDecoder()
            self.segmentation_head = nn.Sequential(
                nn.Conv2d(16, out_channels, kernel_size=3, padding=1)
            )

        def forward(self, x: Any) -> dict[str, Any]:
            height, width_px = x.shape[-2:]
            pad_h, pad_w = (-height) % 32, (-width_px) % 32
            if pad_h or pad_w:
                x = F.pad(x, (0, pad_w, 0, pad_h))
            feats = self.encoder(x)
            dec = self.decoder(feats)
            logits = self.segmentation_head(dec)[..., :height, :width_px]
            if out_channels == 13:
                return {
                    "sem": logits[:, :8],
                    "dist": torch.sigmoid(logits[:, 8:9]),
                    "orient": F.normalize(logits[:, 9:11], dim=1, eps=1e-6),
                    "heights": torch.sigmoid(logits[:, 11:13]),
                }
            return {"sem": logits}

    return SmpUnetResNet()


def expand_plannet_channels(model: Any, target_channels: int = 14) -> Any:
    """Dual zero-initialize PlanNet stem.0 and full-res skip u0.conv.0 for exact epoch-0 parity."""
    torch = _import_torch()
    from torch import nn

    if not hasattr(model, "stem") or not hasattr(model, "u0"):
        raise ValueError("expand_plannet_channels requires a native PlanNet model with stem and u0")

    old_stem = model.stem[0]
    old_u0 = model.u0.conv[0]
    old_in = int(old_stem.in_channels)
    if target_channels <= old_in:
        raise ValueError(
            f"target_channels={target_channels} must exceed current in_channels={old_in}"
        )

    new_stem = nn.Conv2d(
        target_channels,
        old_stem.out_channels,
        kernel_size=old_stem.kernel_size,
        stride=old_stem.stride,
        padding=old_stem.padding,
        bias=old_stem.bias is not None,
    ).to(device=old_stem.weight.device, dtype=old_stem.weight.dtype)
    with torch.no_grad():
        new_stem.weight.zero_()
        new_stem.weight[:, :old_in].copy_(old_stem.weight)
        if old_stem.bias is not None and new_stem.bias is not None:
            new_stem.bias.copy_(old_stem.bias)
    model.stem[0] = new_stem

    dec_ch = int(old_u0.in_channels) - old_in
    if dec_ch <= 0:
        raise ValueError(
            f"Unexpected u0.conv.0 in_channels={int(old_u0.in_channels)} for old_in={old_in}"
        )
    new_u0 = nn.Conv2d(
        dec_ch + target_channels,
        old_u0.out_channels,
        kernel_size=old_u0.kernel_size,
        stride=old_u0.stride,
        padding=old_u0.padding,
        bias=old_u0.bias is not None,
    ).to(device=old_u0.weight.device, dtype=old_u0.weight.dtype)
    with torch.no_grad():
        new_u0.weight.zero_()
        # u0 concatenates [upsampled_decoder, raw_input_skip], so new channels sit at the tail.
        new_u0.weight[:, : dec_ch + old_in].copy_(old_u0.weight)
        if old_u0.bias is not None and new_u0.bias is not None:
            new_u0.bias.copy_(old_u0.bias)
    model.u0.conv[0] = new_u0
    return model


def load_bev_model(
    path: str | Path,
    *,
    device: str = "auto",
    expand_to_14ch: bool = False,
) -> tuple[Any, ModelMetadata]:
    """Load an audited BEV model on the requested device with strict=True weight verification."""
    torch = _import_torch()
    ckpt_path = Path(path)
    meta = describe_checkpoint(ckpt_path)
    _, state_dict = _load_checkpoint_raw(ckpt_path)

    if meta.arch == "plannet_resnet34":
        width = int(state_dict["stem.0.weight"].shape[0])
        aux_ch = int(state_dict["aux.weight"].shape[0]) if "aux.weight" in state_dict else 0
        model = build_plannet_resnet34(
            in_channels=meta.in_channels,
            n_classes=len(meta.class_names),
            width=width,
            aux_channels=aux_ch,
            has_reg="reg.weight" in state_dict,
        )
        load_sd = state_dict
    elif meta.arch in ("smp_unet_resnet18", "smp_unet_resnet34", "smp_unet_resnet50"):
        out_ch = int(state_dict["segmentation_head.0.weight"].shape[0])
        model = build_smp_unet_resnet(meta.arch, in_channels=meta.in_channels, out_channels=out_ch)
        load_sd = {k: v for k, v in state_dict.items() if not k.startswith("encoder.fc.")}
    else:
        raise ValueError(f"Unsupported architecture {meta.arch!r} in {ckpt_path}")

    model.load_state_dict(load_sd, strict=True)

    for pname, param in model.named_parameters():
        if not bool(torch.isfinite(param).all()):
            raise RuntimeError(f"Non-finite weights detected in parameter {pname!r} of {ckpt_path}")

    if expand_to_14ch:
        if meta.arch != "plannet_resnet34":
            raise ValueError(
                f"expand_to_14ch is only supported for plannet_resnet34, got {meta.arch!r}"
            )
        if meta.in_channels != 8:
            raise ValueError(
                f"expand_to_14ch requires an 8-channel checkpoint, got {meta.in_channels}"
            )
        expand_plannet_channels(model, target_channels=14)
        new_params = sum(int(p.numel()) for p in model.parameters())
        meta = ModelMetadata(
            schema_version=meta.schema_version,
            checkpoint_path=meta.checkpoint_path,
            sha256=meta.sha256,
            model_role=meta.model_role,
            arch=meta.arch,
            in_channels=14,
            channel_names=BEV_CHANNELS_14,
            class_names=meta.class_names,
            aux_heads=meta.aux_heads,
            param_count=new_params,
            pixel_m=meta.pixel_m,
            temperature=meta.temperature,
            license_id=meta.license_id,
            expanded_from_channels=8,
        )

    if device == "auto":
        resolved = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        resolved = torch.device(device)
        if resolved.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(f"Requested CUDA device {device!r} but CUDA is unavailable")

    model = model.to(resolved)
    model.eval()
    return model, meta
