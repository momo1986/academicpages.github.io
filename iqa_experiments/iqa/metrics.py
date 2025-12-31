from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Tuple

import numpy as np
from scipy.stats import pearsonr, spearmanr


def srcc_plcc(y_true: Iterable[float], y_pred: Iterable[float]) -> Tuple[float, float]:
    yt = np.asarray(list(y_true), dtype=np.float64).reshape(-1)
    yp = np.asarray(list(y_pred), dtype=np.float64).reshape(-1)
    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch: y_true={yt.shape}, y_pred={yp.shape}")
    if yt.size == 0:
        raise ValueError("Empty inputs for srcc/plcc.")

    srcc = float(spearmanr(yt, yp).correlation)
    plcc = float(pearsonr(yt, yp)[0])
    return srcc, plcc


def default_score(srcc: float, plcc: float) -> float:
    # Common simple aggregator; override if your paper defines a different score.
    return float((srcc + plcc) / 2.0)


@dataclass(frozen=True)
class MetricPack:
    srcc: float
    plcc: float
    score: float

    @classmethod
    def from_arrays(cls, y_true: Iterable[float], y_pred: Iterable[float]) -> "MetricPack":
        s, p = srcc_plcc(y_true=y_true, y_pred=y_pred)
        return cls(srcc=s, plcc=p, score=default_score(s, p))

