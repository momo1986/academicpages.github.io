from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol

import torch
from PIL import Image


class ImageEncoder(Protocol):
    def encode_image(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """pixel_values: (B,C,H,W) -> (B,D)"""


PreprocessPIL = Callable[[Image.Image], torch.Tensor]


@dataclass(frozen=True)
class Backbone:
    model: ImageEncoder
    preprocess_pil: PreprocessPIL
    embed_dim: int

