"""
"Проверка фото" (/lab): test and compare detection models on still photos.

No session and no database: each uploaded photo is calibrated, run through
the selected model(s) at a low confidence (LAB_MIN_CONF) and returned as JSON.
The fusion of two models reuses their outputs instead of running them again.
The page filters by threshold on the client (one slider per model, starting at
the model's default), so moving a slider does not re-run inference. Optional YOLO label files (same stem, .txt) give ground truth.
"""
import base64
import logging
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from flask import Blueprint, abort, jsonify, render_template, request

from calibration.auto_detect import detect_target, get_score_from_zones, get_score_touch_rule
from config.settings import DEMO_DIR, SCORING_RULE
from recognition import detectors
from recognition.detectors import FUSION_PART_CONF, MODELS, available_models
from recognition.fusion import fuse_detections
from recognition.model import TargetModel
from reporting.labels import calibration_label

log = logging.getLogger(__name__)

lab_bp = Blueprint("lab", __name__)

LAB_MIN_CONF = FUSION_PART_CONF   # same level, so the lab fusion matches the session one
MAX_PHOTOS = 20
PREVIEW_MAX_SIDE = 1280
IMAGE_EXT = {".jpg", ".jpeg", ".png"}
# Ground-truth boxes larger than this share of the image side are targets or
# bulls (classes "Target", "black_contour" in KNSA/BAT), not holes.
GT_MAX_HOLE_SIDE = 0.08

def _parse_labels(text: str, w: int, h: int) -> List[List[float]]:
    """YOLO label lines → hole boxes [x1, y1, x2, y2] in pixels."""
    boxes = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        try:
            xc, yc, bw, bh = map(float, parts[1:5])
        except ValueError:
            continue
        if max(bw, bh) > GT_MAX_HOLE_SIDE:
            continue
        boxes.append([(xc - bw / 2) * w, (yc - bh / 2) * h, (xc + bw / 2) * w, (yc + bh / 2) * h])
    return boxes


def _preview(frame: np.ndarray) -> Dict[str, Any]:
    h, w = frame.shape[:2]
    scale = min(1.0, PREVIEW_MAX_SIDE / max(h, w))
    img = cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA) \
        if scale < 1.0 else frame
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return {"src": "data:image/jpeg;base64," + base64.b64encode(buf).decode(), "scale": scale}


def _score_holes(holes: List[Dict[str, Any]], zones: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = []
    for hole in holes:
        x1, y1, x2, y2 = hole["box"]
        cx, cy = hole["center"]
        r = 0.25 * ((x2 - x1) + (y2 - y1))
        out.append({
            "box": [x1, y1, x2, y2],
            "conf": hole["confidence"],
            "touch": get_score_touch_rule(cx, cy, r, zones) if zones else 0,
            "center": get_score_from_zones(cx, cy, zones) if zones else 0,
        })
    return out


def analyze_photo(frame: np.ndarray, model_keys: List[str],
                  labels_text: Optional[str] = None) -> Dict[str, Any]:
    h, w = frame.shape[:2]
    t0 = time.perf_counter()
    calib = detect_target(frame) or {}
    calib_ms = (time.perf_counter() - t0) * 1000
    zones = calib.get("zones", [])
    method = calib.get("method", "")

    raw: Dict[str, Optional[tuple]] = {}   # key → (holes, ms), None when weights are missing

    def run(key: str) -> Optional[tuple]:
        if key not in raw:
            spec = MODELS[key]
            if "parts" in spec:
                parts = [run(p) for p in spec["parts"]]
                if any(p is None for p in parts):
                    raw[key] = None
                else:
                    t0 = time.perf_counter()
                    holes = fuse_detections(parts[0][0], parts[1][0])
                    ms = sum(p[1] for p in parts) + (time.perf_counter() - t0) * 1000
                    raw[key] = (holes, ms)
            else:
                model = TargetModel(spec["weights"], conf=LAB_MIN_CONF)
                if model.mock:
                    raw[key] = None
                else:
                    t0 = time.perf_counter()
                    holes = model.detect(frame)
                    raw[key] = (holes, (time.perf_counter() - t0) * 1000)
        return raw[key]

    models = {}
    for key in model_keys:
        res = run(key)
        if res is None:
            continue
        models[key] = {"label": detectors.label(key), "conf": detectors.default_conf(key),
                       "ms": round(res[1], 1), "holes": _score_holes(res[0], zones)}

    return {
        "width": w,
        "height": h,
        "preview": _preview(frame),
        "calibration": {
            "method": method,
            "method_label": calibration_label(method, calib.get("template")),
            "ms": round(calib_ms, 1),
            "zones": zones,
        },
        "models": models,
        "gt": _parse_labels(labels_text, w, h) if labels_text is not None else None,
    }


@lab_bp.route("/lab")
def lab_view():
    return render_template(
        "lab.html",
        models=available_models(),
        default_rule=SCORING_RULE,
    )


@lab_bp.route("/lab/analyze", methods=["POST"])
def lab_analyze():
    keys = [k for k in request.form.get("models", detectors.resolve_key(None)).split(",")
            if detectors.is_available(k)]
    if not keys:
        return jsonify({"error": "Не выбрана модель"}), 400

    files = request.files.getlist("files")
    labels = {}
    photos = []
    for f in files:
        name = Path(f.filename or "")
        ext = name.suffix.lower()
        if ext == ".txt":
            labels[name.stem] = f.read().decode("utf-8", errors="replace")
        elif ext in IMAGE_EXT:
            photos.append((name, f.read()))
    if not photos:
        return jsonify({"error": "Нет фото (jpg или png)"}), 400
    if len(photos) > MAX_PHOTOS:
        return jsonify({"error": f"Не больше {MAX_PHOTOS} фото за раз"}), 400

    results = []
    for name, data in photos:
        frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            results.append({"name": name.name, "error": "Не удалось прочитать изображение"})
            continue
        try:
            res = analyze_photo(frame, keys, labels.get(name.stem))
        except Exception:
            log.exception("lab analysis failed for %s", name.name)
            results.append({"name": name.name, "error": "Ошибка обработки, см. журнал приложения"})
            continue
        res["name"] = name.name
        results.append(res)
    # jsonify sorts dict keys, so the model order is sent separately
    return jsonify({"photos": results, "order": keys, "min_conf": LAB_MIN_CONF})


# ── Demo mode (/demo): prepared photos, no camera ────────────────────────

_demo_cache: Dict[tuple, Dict[str, Any]] = {}


def demo_photos() -> List[Path]:
    if not DEMO_DIR.is_dir():
        return []
    return sorted(p for p in DEMO_DIR.iterdir() if p.suffix.lower() in IMAGE_EXT and p.is_file())


@lab_bp.route("/demo")
def demo_view():
    try:
        interval = min(60.0, max(2.0, float(request.args.get("interval", 8))))
    except ValueError:
        interval = 8.0
    model = detectors.resolve_key(request.args.get("model"))
    try:
        conf = min(0.95, max(0.05, float(request.args.get("conf", detectors.default_conf(model)))))
    except ValueError:
        conf = detectors.default_conf(model)
    rule = request.args.get("rule", SCORING_RULE)
    return render_template("demo.html", interval=interval, conf=conf, model=model,
                           rule=rule if rule in ("touch", "center") else "touch",
                           demo_dir=str(DEMO_DIR))


@lab_bp.route("/demo/list")
def demo_list():
    return jsonify({"photos": [p.name for p in demo_photos()], "dir": str(DEMO_DIR)})


@lab_bp.route("/demo/photo/<path:name>")
def demo_photo(name: str):
    path = next((p for p in demo_photos() if p.name == name), None)
    if path is None:
        abort(404)
    model = detectors.resolve_key(request.args.get("model"))
    key = (path.name, path.stat().st_mtime, model)
    if key not in _demo_cache:
        frame = cv2.imread(str(path))
        if frame is None:
            return jsonify({"name": name, "error": "Не удалось прочитать изображение"}), 422
        res = analyze_photo(frame, [model])
        res["name"] = path.name
        _demo_cache[key] = res
    return jsonify(_demo_cache[key])


def match_holes(a: List[Dict[str, Any]], b: List[List[float]]) -> List[Optional[int]]:
    """Greedy one-to-one match of detections a (sorted by conf) to boxes b by centre distance.

    Mirrors the matching in web/static/js/lab.js; kept here for tests.
    """
    used, res = set(), []
    for det in a:
        x1, y1, x2, y2 = det["box"]
        cx, cy, ra = (x1 + x2) / 2, (y1 + y2) / 2, max(x2 - x1, y2 - y1) / 2
        best, bd = None, math.inf
        for j, (u1, v1, u2, v2) in enumerate(b):
            if j in used:
                continue
            d = math.hypot(cx - (u1 + u2) / 2, cy - (v1 + v2) / 2)
            if d <= max(ra, max(u2 - u1, v2 - v1) / 2, 3.0) and d < bd:
                best, bd = j, d
        if best is not None:
            used.add(best)
        res.append(best)
    return res
