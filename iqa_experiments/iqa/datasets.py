from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

from .utils import resolve_path


Split = str  # "train" | "val" | "test"


def read_split_csv(csv_path: str, split: Split) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    if "split" not in df.columns:
        raise ValueError("CSV must include a 'split' column with train/val/test.")
    if "path" not in df.columns:
        raise ValueError("CSV must include a 'path' column.")
    if "mos" not in df.columns:
        raise ValueError("CSV must include a 'mos' column.")
    df = df[df["split"] == split].reset_index(drop=True)
    if len(df) == 0:
        raise ValueError(f"No rows found for split='{split}' in {csv_path}")
    return df


class ImageMOSDataset(Dataset):
    def __init__(self, csv_path: str, split: Split, preprocess_pil: Callable[[Image.Image], torch.Tensor]) -> None:
        self.csv_path = csv_path
        self.csv_dir = os.path.dirname(os.path.abspath(csv_path))
        df = read_split_csv(csv_path, split=split)
        self.paths: List[str] = [resolve_path(self.csv_dir, p) for p in df["path"].tolist()]
        self.mos: List[float] = df["mos"].astype(float).tolist()
        self.preprocess_pil = preprocess_pil

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img = Image.open(self.paths[i]).convert("RGB")
        x = self.preprocess_pil(img)  # (C,H,W)
        y = torch.tensor(self.mos[i], dtype=torch.float32)
        return x, y


def uniform_sample_indices(num_frames: int, k: int) -> np.ndarray:
    if num_frames <= 0:
        return np.zeros((0,), dtype=np.int64)
    if k <= 0:
        raise ValueError("k must be positive.")
    if num_frames <= k:
        return np.arange(num_frames, dtype=np.int64)
    return np.linspace(0, num_frames - 1, k).round().astype(np.int64)


@dataclass(frozen=True)
class VideoDecodeConfig:
    num_frames: int = 8


def _read_video_torchvision(path: str) -> torch.Tensor:
    # Returns uint8 tensor (T,H,W,C)
    try:
        import torchvision
    except Exception as e:  # pragma: no cover
        raise RuntimeError("torchvision is required to read videos in the default loader.") from e

    if not hasattr(torchvision, "io") or not hasattr(torchvision.io, "read_video"):
        raise RuntimeError("torchvision.io.read_video is not available in this environment.")

    v, _, _ = torchvision.io.read_video(path, pts_unit="sec")
    return v


class VideoMOSDataset(Dataset):
    """
    Minimal T2VQA-style dataset:
    - load video
    - uniformly sample K frames
    - apply image preprocess per-frame
    - return (K,C,H,W), mos

    Notes:
    - Reading videos requires an ffmpeg-enabled torchvision build. If your environment
      lacks it, consider using `decord` and adapt `_read_video_*`.
    """

    def __init__(
        self,
        csv_path: str,
        split: Split,
        preprocess_pil: Callable[[Image.Image], torch.Tensor],
        decode_cfg: VideoDecodeConfig = VideoDecodeConfig(),
    ) -> None:
        self.csv_path = csv_path
        self.csv_dir = os.path.dirname(os.path.abspath(csv_path))
        df = read_split_csv(csv_path, split=split)

        self.paths: List[str] = [resolve_path(self.csv_dir, p) for p in df["path"].tolist()]
        self.mos: List[float] = df["mos"].astype(float).tolist()
        self.prompts: Optional[List[str]] = df["prompt"].astype(str).tolist() if "prompt" in df.columns else None

        self.preprocess_pil = preprocess_pil
        self.decode_cfg = decode_cfg

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> Tuple[torch.Tensor, torch.Tensor]:
        v = _read_video_torchvision(self.paths[i])  # (T,H,W,C) uint8
        if v.numel() == 0:
            raise RuntimeError(f"Empty video tensor decoded from: {self.paths[i]}")

        T = int(v.shape[0])
        idx = uniform_sample_indices(T, self.decode_cfg.num_frames)
        frames: List[torch.Tensor] = []
        for j in idx.tolist():
            arr = v[j].numpy()  # (H,W,C)
            img = Image.fromarray(arr).convert("RGB")
            frames.append(self.preprocess_pil(img))

        x = torch.stack(frames, dim=0)  # (K,C,H,W)
        y = torch.tensor(self.mos[i], dtype=torch.float32)
        return x, y

