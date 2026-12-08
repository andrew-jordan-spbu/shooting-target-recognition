"""Hole detectors the user can choose: YOLOv8m, RT-DETR-L and their fusion.

MODELS maps a key to either a weights file or the keys of the two models to fuse,
plus the default confidence threshold. create() returns an object with the
TargetModel interface (detect(frame, conf=None), .mock, .conf).
"""
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from config.settings import (
    DEFAULT_MODEL, FUSION_CONFIDENCE, MODEL_CONFIDENCE, MODEL_PATH,
    RTDETR_CONFIDENCE, RTDETR_PATH,
)
from recognition.fusion import fuse_detections
from recognition.model import TargetModel, model_label

# Threshold of each part of a fusion: weak detections still count when the
# other model confirms them; the fused list is filtered by the fusion threshold.
FUSION_PART_CONF = 0.05

MODELS: Dict[str, Dict[str, Any]] = {
    "yolov8m": {"weights": Path(MODEL_PATH), "conf": MODEL_CONFIDENCE},
    "rtdetr-l": {"weights": Path(RTDETR_PATH), "conf": RTDETR_CONFIDENCE},
    "fusion": {"parts": ("yolov8m", "rtdetr-l"), "conf": FUSION_CONFIDENCE},
}


def is_available(key: str) -> bool:
    spec = MODELS.get(key)
    if spec is None:
        return False
    if "parts" in spec:
        return all(is_available(p) for p in spec["parts"])
    return spec["weights"].exists()


def label(key: str) -> str:
    """Human-readable name, e.g. 'YOLOv8m' or 'YOLOv8m + RT-DETR-L'."""
    spec = MODELS[key]
    if "parts" in spec:
        return " + ".join(label(p) for p in spec["parts"])
    return model_label(spec["weights"])


def default_conf(key: str) -> float:
    return round(float(MODELS[key]["conf"]), 2)


def resolve_key(key: Optional[str]) -> str:
    """key if it names an available model, else the default (or first available) one."""
    for k in (key, DEFAULT_MODEL, *MODELS):
        if k in MODELS and is_available(k):
            return k
    return next(iter(MODELS))   # no weights at all → mock mode of the first model


def available_models() -> List[Dict[str, Any]]:
    return [{"key": k, "label": label(k), "conf": default_conf(k)} for k in MODELS if is_available(k)]


class FusionModel:
    """Runs two detectors at FUSION_PART_CONF and fuses their holes (recognition/fusion.py)."""

    def __init__(self, parts, conf: Optional[float] = None) -> None:
        self.parts = [TargetModel(MODELS[p]["weights"], conf=FUSION_PART_CONF) for p in parts]
        self.conf = FUSION_CONFIDENCE if conf is None else float(conf)

    @property
    def mock(self) -> bool:
        return any(p.mock for p in self.parts)

    def detect(self, frame: np.ndarray, conf: Optional[float] = None) -> List[Dict[str, Any]]:
        if self.mock:
            return self.parts[0].detect(frame)
        a, b = (p.detect(frame) for p in self.parts)
        return fuse_detections(a, b, self.conf if conf is None else conf)


def create(key: Optional[str] = None, conf: Optional[float] = None):
    """Detector for key (resolved with resolve_key) at conf (default: the model's own)."""
    key = resolve_key(key)
    spec = MODELS[key]
    conf = spec["conf"] if conf is None else conf
    if "parts" in spec:
        return FusionModel(spec["parts"], conf=conf)
    return TargetModel(spec["weights"], conf=conf)
