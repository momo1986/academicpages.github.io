from __future__ import annotations

import json
import os
import random
from dataclasses import asdict, is_dataclass
from typing import Any, Dict, Optional

import numpy as np
import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def to_jsonable(obj: Any) -> Any:
    if is_dataclass(obj):
        return asdict(obj)
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def write_json(path: str, payload: Dict[str, Any]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump({k: to_jsonable(v) for k, v in payload.items()}, f, ensure_ascii=False, indent=2)


def resolve_path(csv_dir: str, p: str) -> str:
    # If 'p' is relative, resolve relative to CSV directory.
    if os.path.isabs(p):
        return p
    return os.path.normpath(os.path.join(csv_dir, p))


def get_device(device: str) -> torch.device:
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False.")
    return torch.device(device)


def save_checkpoint(path: str, *, state_dict: Dict[str, Any], meta: Optional[Dict[str, Any]] = None) -> None:
    payload: Dict[str, Any] = {"state_dict": state_dict}
    if meta is not None:
        payload["meta"] = meta
    torch.save(payload, path)


def load_checkpoint(path: str, map_location: str | torch.device = "cpu") -> Dict[str, Any]:
    return torch.load(path, map_location=map_location)

