"""
benchmark.py — performance measurement for the recognition pipeline.
─────────────────────────────────────────────────────────────────────
Reports:
  • model load time (one-shot)
  • detector latency on a real photo (native size) and resized to
    640×640, 1280×720, 1920×1080, with the network input shape actually used
    and the Ultralytics pre/infer/post split
  • calibration latency (black-bull ellipse, fallback to rings)
  • motion-detector latency
  • full cycle "motion → inference → zone scoring" on the photo
  • throughput (FPS) under continuous load

The device and the model are taken from the real environment (torch device
name, checkpoint metadata), never hard-coded, so the generated report text
is correct on the Mac (MPS), in the container (CUDA) and on CPU.

Usage:
    python benchmark.py --image photo.jpg                     # default model
    python benchmark.py --image photo.jpg --model rtdetr_best.pt
    python benchmark.py --image photo.jpg --device cpu --iterations 50
    python benchmark.py --image photo.jpg --json bench.json  # machine-readable
    python benchmark.py                                       # synthetic frame (smoke test only)
"""
import argparse
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable

sys.path.insert(0, str(Path(__file__).parent))

from dotenv import load_dotenv
load_dotenv()

import cv2
import numpy as np


# ── Environment description ─────────────────────────────────────────────────

def _cpu_name() -> str:
    """Human-readable CPU name (Apple M4 Pro, AMD Ryzen …), best effort."""
    try:
        if sys.platform == "darwin":
            return subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or platform.machine()


def describe_device(device: str) -> dict:
    import torch
    info = {
        "device": device,
        "cpu": _cpu_name(),
        "os": (f"macOS {platform.mac_ver()[0]}" if sys.platform == "darwin"
               else f"{platform.system()} {platform.release()}"),
        "in_container": Path("/.dockerenv").exists(),
        "torch": torch.__version__,
    }
    if device.startswith("cuda"):
        idx = torch.device(device).index or 0
        props = torch.cuda.get_device_properties(idx)
        info["accelerator"] = torch.cuda.get_device_name(idx)
        info["accelerator_mem_gb"] = round(props.total_memory / 1024**3, 1)
        info["cuda"] = torch.version.cuda
        info["label_ru"] = (f"GPU {info['accelerator']} "
                            f"({info['accelerator_mem_gb']:.0f} ГБ, CUDA {info['cuda']})")
    elif device == "mps":
        info["accelerator"] = f"{info['cpu']} GPU (MPS)"
        info["label_ru"] = f"встроенном GPU {info['cpu']} через Metal (MPS)"
    else:
        info["accelerator"] = None
        info["label_ru"] = f"CPU {info['cpu']}"
    return info


def describe_model(yolo, path: Path) -> dict:
    """Architecture, size and identity of the loaded checkpoint."""
    ckpt = getattr(yolo, "ckpt", None) or {}
    train_args = ckpt.get("train_args") or {}
    stem = Path(str(train_args.get("model") or "")).stem.lower()
    if stem.startswith("rtdetr"):
        arch = "RT-DETR-" + stem.split("-", 1)[1].upper() if "-" in stem else "RT-DETR"
    elif stem.startswith("yolo"):
        arch = "YOLO" + stem[4:]          # yolov8m → YOLOv8m
    else:
        arch = type(yolo.model).__name__
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return {
        "arch": arch,
        "params_m": round(sum(p.numel() for p in yolo.model.parameters()) / 1e6, 1),
        "classes": list(yolo.names.values()),
        "file": path.name,
        "sha256": h.hexdigest()[:12],
        "train_imgsz": train_args.get("imgsz"),
    }


# ── Timing helper ────────────────────────────────────────────────────────────

def _measure(fn: Callable[[], None], iterations: int, warmup: int = 10) -> dict:
    """Run `fn` `iterations` times, return median / p95 / p99 / mean (ms)."""
    for _ in range(warmup):
        fn()
    samples_ms: list[float] = []
    for _ in range(iterations):
        t0 = time.perf_counter()
        fn()
        samples_ms.append((time.perf_counter() - t0) * 1000.0)
    samples_ms.sort()

    def pct(p: float) -> float:
        idx = min(len(samples_ms) - 1, int(p / 100.0 * len(samples_ms)))
        return samples_ms[idx]

    return {
        "median": statistics.median(samples_ms),
        "p95":    pct(95),
        "p99":    pct(99),
        "mean":   statistics.mean(samples_ms),
        "n":      iterations,
    }


# ── Frames ───────────────────────────────────────────────────────────────────

def _synthetic(w: int, h: int) -> np.ndarray:
    rng = np.random.default_rng(42)
    img = rng.integers(60, 200, size=(h, w, 3), dtype=np.uint8)
    cv2.circle(img, (w // 2, h // 2), min(w, h) // 4, (255, 255, 255), -1)
    return img


def _load_base(image_path: str | None) -> np.ndarray:
    if image_path is None:
        return _synthetic(1280, 720)
    img = cv2.imread(image_path)
    if img is None:
        print(f"[ERROR] Could not read --image {image_path}")
        sys.exit(1)
    return img


# ── Main ─────────────────────────────────────────────────────────────────────

def run(args: argparse.Namespace) -> dict:
    from config.settings import MODEL_PATH, DEVICE, MODEL_CONFIDENCE
    from motion.detector import MotionDetector

    model_path = Path(args.model or MODEL_PATH)
    device = args.device or DEVICE
    conf = MODEL_CONFIDENCE if args.conf is None else args.conf
    if not model_path.exists():
        print(f"[ERROR] Model not found: {model_path}")
        sys.exit(1)
    if args.image is None:
        print("[WARNING] No --image: synthetic frame without holes. "
              "Numbers are a smoke test only, not for the report.")

    # ── Model load (one-shot) ────────────────────────────────────────────────
    print("─ Loading model ─")
    t0 = time.perf_counter()
    from ultralytics import YOLO          # dispatches to RTDETR for RT-DETR checkpoints
    yolo = YOLO(str(model_path))
    yolo.to(device)
    load_ms = (time.perf_counter() - t0) * 1000.0
    env = describe_device(device)
    model = describe_model(yolo, model_path)
    import ultralytics
    env["ultralytics"] = ultralytics.__version__
    print(f"  {model['arch']} ({model['params_m']} M params, {model['file']}) "
          f"on {env['accelerator'] or env['cpu']} in {load_ms:.0f} ms")

    def infer(frame):
        res = yolo(frame, conf=conf, device=device, verbose=False)
        res[0].boxes.data.cpu()           # forces the device queue to finish
        return res

    base = _load_base(args.image)
    bh, bw = base.shape[:2]

    # Record the tensor shape actually fed to the network (letterbox result).
    infer(base)
    shapes: list[tuple] = []
    _orig_pre = yolo.predictor.preprocess

    def _pre(im):
        t = _orig_pre(im)
        shapes.append(tuple(t.shape[2:]))
        return t
    yolo.predictor.preprocess = _pre

    # ── Detector latency ─────────────────────────────────────────────────────
    frames = {"native": base} if args.image else {}
    for (w, h) in [(640, 640), (1280, 720), (1920, 1080)]:
        if args.image and (w, h) == (bw, bh):
            continue                      # already measured as "native"
        frames[f"{w}x{h}"] = cv2.resize(base, (w, h))

    infer_results: dict[str, dict] = {}
    for key, frame in frames.items():
        fh, fw = frame.shape[:2]
        for _ in range(3):                # per-shape warm-up (MPS/cuDNN kernels)
            infer(frame)
        shapes.clear()
        speeds: list[dict] = []

        def _infer():
            speeds.append(infer(frame)[0].speed)

        print(f"─ Inference {fw}×{fh}  (n={args.iterations}) ─")
        r = _measure(_infer, args.iterations)
        sp = speeds[-args.iterations:]
        r.update(
            frame=f"{fw}×{fh}",
            net_input=f"{shapes[-1][1]}×{shapes[-1][0]}",   # W×H
            pre=statistics.median(s["preprocess"] for s in sp),
            net=statistics.median(s["inference"] for s in sp),
            post=statistics.median(s["postprocess"] for s in sp),
            holes=len(infer(frame)[0].boxes),
        )
        infer_results[key] = r
    yolo.predictor.preprocess = _orig_pre

    main_key = "native" if args.image else "1280x720"
    main = frames[main_key]
    main_frame = infer_results[main_key]["frame"]

    # ── Calibration ──────────────────────────────────────────────────────────
    from calibration.auto_detect import detect_target
    calib = detect_target(main)
    calib_method = (calib or {}).get("method", "none")
    n_cal = max(10, args.iterations // 5)
    print(f"─ Calibration {main_frame}  (method={calib_method}, n={n_cal}) ─")
    calib_results = _measure(lambda: detect_target(main), n_cal, warmup=2)

    # ── Motion detector ──────────────────────────────────────────────────────
    print(f"─ Motion detection {main_frame}  (n={args.iterations * 2}) ─")
    md = MotionDetector()
    fr_a = main
    fr_b = main.copy()
    cv2.circle(fr_b, (fr_b.shape[1] // 2, fr_b.shape[0] // 2), 8, (0, 0, 0), -1)
    flip = [False]

    def _motion():
        flip[0] = not flip[0]
        md.has_changed(fr_a if flip[0] else fr_b)

    motion_results = _measure(_motion, args.iterations * 2)

    # ── Full cycle: motion → inference → zone scoring ────────────────────────
    from recognition.scorer import ShotScorer
    scorer = ShotScorer()
    scorer._zone_store.set(calib or {"zones": []})   # in-memory only, zones.json untouched
    names = yolo.names

    def _full():
        md.has_changed(fr_a)
        md.has_changed(fr_b)
        res = infer(fr_a)[0]
        holes = []
        for b in res.boxes:
            x1, y1, x2, y2 = (float(v) for v in b.xyxy[0].tolist())
            holes.append({"class": names[int(b.cls[0])], "score": 0,
                          "box": [x1, y1, x2, y2],
                          "center": [(x1 + x2) / 2, (y1 + y2) / 2]})
        scorer.reset()
        scorer.find_new_holes(holes)

    print(f"─ Full cycle {main_frame}  (n={args.iterations}) ─")
    full_results = _measure(_full, args.iterations)

    # ── Throughput loop ──────────────────────────────────────────────────────
    print(f"─ Throughput {main_frame}  ({args.duration}s) ─")
    end_t = time.monotonic() + args.duration
    n_frames = 0
    while time.monotonic() < end_t:
        infer(main)
        n_frames += 1
    throughput_fps = n_frames / args.duration

    report = {
        "env": env, "model": model, "conf": conf,
        "image": str(args.image) if args.image else None,
        "image_size": f"{bw}×{bh}" if args.image else None,
        "load_ms": load_ms, "main": main_key,
        "inference": infer_results,
        "calibration": dict(calib_results, method=calib_method),
        "motion": motion_results, "full": full_results,
        "throughput_fps": throughput_fps, "iterations": args.iterations,
    }
    _print_table(report)
    _print_nir_paragraph(report)
    if args.json:
        Path(args.json).write_text(json.dumps(report, ensure_ascii=False, indent=2))
        print(f"[INFO] JSON written to {args.json}")
    return report


def _print_table(r: dict) -> None:
    env, model = r["env"], r["model"]
    print()
    print("═══ BENCHMARK RESULTS " + "═" * 70)
    print(f"  Device: {env['device']} — {env['accelerator'] or env['cpu']}   "
          f"OS: {env['os']}{' (container)' if env['in_container'] else ''}")
    print(f"  torch {env['torch']}, ultralytics {env['ultralytics']}"
          + (f", CUDA {env['cuda']}" if env.get("cuda") else ""))
    print(f"  Model: {model['arch']}, {model['params_m']} M params, {model['file']} "
          f"(sha256 {model['sha256']}…), conf={r['conf']}")
    print(f"  Image: {r['image'] or 'SYNTHETIC'}"
          + (f" ({r['image_size']})" if r["image_size"] else "")
          + f"   Iterations: {r['iterations']}")
    print()
    print(f"  {'Operation':<30s}{'Input':>11s}{'Median':>9s}{'p95':>9s}{'Mean':>9s}"
          f"{'pre/net/post':>17s}{'Holes':>7s}")
    print("  " + "─" * 92)
    print(f"  {'Model load (1×)':<30s}{'':>11s}{'':>9s}{'':>9s}{r['load_ms']:>8.1f}m")
    for x in r["inference"].values():
        split = f"{x['pre']:.1f}/{x['net']:.1f}/{x['post']:.1f}"
        print(f"  {'Inference ' + x['frame']:<30s}{x['net_input']:>11s}"
              f"{x['median']:>8.1f}m{x['p95']:>8.1f}m{x['mean']:>8.1f}m{split:>17s}{x['holes']:>7d}")
    main_frame = r["inference"][r["main"]]["frame"]
    for label, x in [(f"Calibration ({r['calibration']['method']})", r["calibration"]),
                     ("Motion detection", r["motion"]),
                     ("Full cycle", r["full"])]:
        print(f"  {label:<30s}{main_frame:>11s}{x['median']:>8.1f}m{x['p95']:>8.1f}m{x['mean']:>8.1f}m")
    print("  " + "─" * 92)
    print(f"  Throughput @{main_frame} (continuous): {r['throughput_fps']:.1f} FPS")
    print("═" * 92)


def _print_nir_paragraph(r: dict) -> None:
    env, model = r["env"], r["model"]
    inf = r["inference"]
    m = inf[r["main"]]
    md, full, cal = r["motion"], r["full"], r["calibration"]
    where = ("в Docker-контейнере, " if env["in_container"] else "") + env["os"]
    warn = ("\n!!! СИНТЕТИЧЕСКИЙ КАДР БЕЗ ПРОБОИН — ЦИФРЫ НЕ ДЛЯ ОТЧЁТА !!!\n"
            if r["image"] is None else "")
    resized = "\n".join(
        f"  • кадр {x['frame']} (вход сети {x['net_input']}): "
        f"{x['median']:.1f} мс (95-й перцентиль {x['p95']:.1f} мс);"
        for k, x in inf.items() if k != r["main"])
    photo = (f"реального фото мишени {r['image_size']} ({Path(r['image']).name})"
             if r["image"] else "синтетического кадра 1280×720")
    cal_name = {"black_ellipse": "по эллипсу чёрного яблока",
                "rings": "по кольцам (запасной метод)"}.get(cal["method"], cal["method"])

    paragraph = f"""
─── ТЕКСТ ДЛЯ ВСТАВКИ В НИР (замер производительности) ─────────────{warn}
Замеры выполнены на {env['label_ru']}, {where}; PyTorch {env['torch']},
Ultralytics {env['ultralytics']}. Модель — {model['arch']}
({model['params_m']} млн параметров), порог уверенности {r['conf']}.
Каждое значение — медиана по {r['iterations']} запускам после разогрева.

Обработка {photo}: {m['median']:.1f} мс
(95-й перцентиль {m['p95']:.1f} мс; предобработка {m['pre']:.1f} мс, сеть {m['net']:.1f} мс,
постобработка {m['post']:.1f} мс; вход сети {m['net_input']}, найдено пробоин: {m['holes']}).
Тот же снимок, приведённый к другим размерам:
{resized}
Ultralytics приводит кадр к стороне 640 пикселей, поэтому время сети почти не зависит
от размера исходного кадра; различия дают предобработка и форма входа.

Автоматическая калибровка {cal_name} занимает {cal['median']:.1f} мс,
детекция движения — {md['median']:.1f} мс на кадр. Полный цикл «детекция движения →
инференс → подсчёт очков по зонам» — {full['median']:.1f} мс (среднее {full['mean']:.1f} мс),
пропускная способность при непрерывной обработке — {r['throughput_fps']:.1f} кадра/с.
Однократная загрузка модели — {r['load_ms']:.0f} мс.

────────────────────────────────────────────────────────────────────
"""
    # Russian typography: decimal comma in numbers like 12.3 (not in versions like 2.12.0)
    import re
    paragraph = re.sub(r"(?<!\d\.)(?<!\d)(\d+)\.(\d+)(?!\d|\.\d)", r"\1,\2", paragraph)
    print(paragraph)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark recognition pipeline.")
    parser.add_argument("--image", default=None,
                        help="Path to a real target photo (recommended; default = synthetic frame).")
    parser.add_argument("--model", default=None,
                        help="Weights file (default: MODEL_PATH from config, YOLOv8m best.pt).")
    parser.add_argument("--device", default=None,
                        help="mps / cuda / cuda:0 / cpu (default: auto, as in the app).")
    parser.add_argument("--conf", type=float, default=None,
                        help="Confidence threshold (default: MODEL_CONFIDENCE).")
    parser.add_argument("--iterations", type=int, default=100,
                        help="Inference samples per resolution (default: 100).")
    parser.add_argument("--duration", type=int, default=10,
                        help="Throughput-loop duration in seconds (default: 10).")
    parser.add_argument("--json", default=None, help="Also write results to this JSON file.")
    args = parser.parse_args()
    run(args)
    sys.stdout.flush()               # os._exit skips buffered output when piped
    os._exit(0)
