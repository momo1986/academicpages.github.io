from __future__ import annotations

import torch

from .mamba_clip_backbone import load_mamba_clip_backbone
from .openclip_backbone import load_openclip_backbone
from .types import Backbone


def load_backbone(
    *,
    name: str,
    device: torch.device,
    openclip_model: str | None = None,
    openclip_pretrained: str | None = None,
    mamba_ckpt: str | None = None,
) -> Backbone:
    name = name.lower().strip()
    if name == "openclip":
        if not openclip_model or not openclip_pretrained:
            raise ValueError("--openclip-model and --openclip-pretrained are required for backbone=openclip")
        return load_openclip_backbone(model_name=openclip_model, pretrained=openclip_pretrained, device=device)

    if name in {"mamba", "mamba-clip", "mambaclip", "clip-mamba"}:
        return load_mamba_clip_backbone(device=device, ckpt=mamba_ckpt)

    raise ValueError(f"Unknown backbone '{name}'. Supported: openclip, mamba-clip")

