from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
from PIL import Image

from .types import Backbone


@dataclass
class _OpenCLIPWrapper:
    model: torch.nn.Module

    @torch.no_grad()
    def encode_image(self, pixel_values: torch.Tensor) -> torch.Tensor:
        feats = self.model.encode_image(pixel_values)
        # Many CLIP implementations output normalized features; keep as-is.
        return feats


def load_openclip_backbone(
    *,
    model_name: str,
    pretrained: str,
    device: torch.device,
) -> Backbone:
    """
    Baseline backbone using open_clip_torch.
    """
    try:
        import open_clip
    except Exception as e:  # pragma: no cover
        raise RuntimeError("open_clip_torch is required for the 'openclip' backbone.") from e

    model, _, preprocess = open_clip.create_model_and_transforms(
        model_name=model_name,
        pretrained=pretrained,
    )
    model = model.to(device)
    model.eval()

    def preprocess_pil(img: Image.Image) -> torch.Tensor:
        return preprocess(img)

    # Infer embedding dim using a dummy forward.
    with torch.no_grad():
        dummy = torch.zeros(1, 3, 224, 224, device=device)
        d = int(model.encode_image(dummy).shape[-1])

    return Backbone(model=_OpenCLIPWrapper(model), preprocess_pil=preprocess_pil, embed_dim=d)

