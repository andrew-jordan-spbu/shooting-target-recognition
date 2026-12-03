import random
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from config.settings import DEVICE, HOLE_CLASSES, MODEL_CONFIDENCE, MODEL_PATH, SCORE_CLASSES

# Loaded detectors, keyed by resolved weights path; each file is loaded once
# per process. None marks a path that failed to load (→ mock mode).
_models: Dict[str, Any] = {}
_models_lock = threading.Lock()


def _get_detector(path: Path):
    key = str(Path(path).resolve())
    with _models_lock:
        if key in _models:
            return _models[key]
        detector = None
        if not Path(path).exists():
            print(f"[WARNING] Model not found at {path}. Running in mock mode.")
        else:
            try:
                from ultralytics import YOLO   # dispatches to RTDETR for RT-DETR checkpoints
                detector = YOLO(str(path))
                detector.to(DEVICE)
                print(f"[INFO] Model {Path(path).name} loaded on device={DEVICE}")
            except Exception as exc:
                print(f"[WARNING] Model load failed ({exc}). Running in mock mode.")
        _models[key] = detector
        return detector


class TargetModel:
    """YOLOv8 / RT-DETR inference wrapper with MPS/CUDA/CPU device selection.

    model_path and conf default to MODEL_PATH and MODEL_CONFIDENCE from the
    config, so existing callers keep their behaviour.
    """

    def __init__(self, model_path: Optional[Path] = None,
                 conf: Optional[float] = None) -> None:
        self.model_path = Path(model_path or MODEL_PATH)
        self.conf = MODEL_CONFIDENCE if conf is None else float(conf)
        self._detector = _get_detector(self.model_path)

    @property
    def mock(self) -> bool:
        return self._detector is None

    def detect(self, frame: np.ndarray, conf: Optional[float] = None) -> List[Dict[str, Any]]:
        """Return list of detected bullet holes with score, box, confidence."""
        if self.mock:
            return self._mock_detect(frame)
        return self._real_detect(frame, self.conf if conf is None else conf)

    def _real_detect(self, frame: np.ndarray, conf: float) -> List[Dict[str, Any]]:
        results = self._detector(frame, conf=conf, device=DEVICE, verbose=False)
        holes: List[Dict[str, Any]] = []
        for result in results:
            for box in result.boxes:
                cls_id   = int(box.cls[0])
                cls_name = result.names[cls_id]

                # Model with 10 zone classes → score comes from the model directly.
                # Model with 1 generic class (e.g. "bulletholes") → score=0 here;
                # scorer.py will resolve it via calibration zones.
                score = SCORE_CLASSES.get(cls_name, 0)
                is_hole = score > 0 or cls_name in HOLE_CLASSES

                if not is_hole:
                    continue  # skip non-hole classes (e.g. "target", "black_contour")

                x1, y1, x2, y2 = (int(v) for v in box.xyxy[0].tolist())
                holes.append({
                    "score": score,          # 0 means "let scorer decide via zones"
                    "class": cls_name,
                    "confidence": round(float(box.conf[0]), 3),
                    "box": [x1, y1, x2, y2],
                    "center": [(x1 + x2) / 2, (y1 + y2) / 2],
                })
        return holes

    def _mock_detect(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        """Return a single random hole for UI testing (no real model needed)."""
        h, w = frame.shape[:2]
        score = random.randint(1, 10)
        cx = random.randint(w // 4, 3 * w // 4)
        cy = random.randint(h // 4, 3 * h // 4)
        r = 14
        return [{
            "score": score,
            "class": str(score),
            "confidence": round(random.uniform(0.70, 0.99), 3),
            "box": [cx - r, cy - r, cx + r, cy + r],
            "center": [float(cx), float(cy)],
        }]


def arch_name(train_model: str, fallback: str = "") -> str:
    """'yolov8m.pt' → 'YOLOv8m', 'rtdetr-l.pt' → 'RT-DETR-L' (base weights from train_args)."""
    stem = Path(str(train_model or "")).stem.lower()
    if stem.startswith("rtdetr"):
        return "RT-DETR-" + stem.split("-", 1)[1].upper() if "-" in stem else "RT-DETR"
    if stem.startswith("yolo"):
        return "YOLO" + stem[4:]
    return fallback


def model_label(model_path: Optional[Path] = None) -> str:
    """Human-readable architecture of the weights file, e.g. 'YOLOv8m'."""
    path = Path(model_path or MODEL_PATH)
    detector = _get_detector(path)
    if detector is None:
        return path.name
    ckpt = getattr(detector, "ckpt", None) or {}
    return arch_name((ckpt.get("train_args") or {}).get("model"),
                     fallback=type(detector.model).__name__)
