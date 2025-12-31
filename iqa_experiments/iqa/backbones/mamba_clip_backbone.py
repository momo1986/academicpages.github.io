from __future__ import annotations

import torch
from PIL import Image

from .types import Backbone


def load_mamba_clip_backbone(*, device: torch.device, ckpt: str | None = None) -> Backbone:
    """
    Implement this function to use your Mamba-CLIP / CLIP-Mamba backbone.

    Requirements for the returned Backbone:
    - backbone.model.encode_image(pixel_values: Tensor[B,C,H,W]) -> Tensor[B,D]
    - backbone.preprocess_pil(PIL.Image) -> Tensor[C,H,W]
    - backbone.embed_dim: int

    Notes:
    - The arXiv paper (2404.19394) links to a reference repo, but its API may differ
      from your local setup. We intentionally keep this adapter small and explicit.
    """
    raise NotImplementedError(
        "Please adapt your Mamba-CLIP implementation here. "
        "If you use a different repo / checkpoint format, expose an encode_image() "
        "and a PIL preprocess consistent with the other backbones."
    )

