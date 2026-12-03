"""Методы автокалибровки для сравнения на стенде eval_calibration.py."""
from calibration.auto_detect import _detect_by_rings, detect_target

from black_ellipse import find_black_ellipse

# Мишень ISSF для пневматического пистолета (10 м): внешний радиус зоны n = 5,75 + 8·(10−n) мм,
# чёрное яблоко — зоны 7–10 (радиус 29,75 мм). Радиусы зон в «радиусах яблока».
ISSF_AIR_PISTOL = {n: (5.75 + 8 * (10 - n)) / 29.75 for n in range(10, 0, -1)}

# Пороги ρ, подобранные по train-выборке KNSA (fit_thresholds.py) — верхняя оценка для этой мишени.
KNSA_FIT = None


def legacy(frame):
    """Старый метод приложения (до 03.12.2026): маска листа, центр, радиальный профиль, круги."""
    return _detect_by_rings(frame)


def app(frame):
    """Метод приложения сейчас: яблоко-эллипс (calibration/black_ellipse.py), запасной — legacy."""
    return detect_target(frame)


def _ellipse_zones(frame, ratios):
    ell = find_black_ellipse(frame)
    if ell is None:
        return None
    (cx, cy), (d1, d2), ang = ell
    zones = [{"score": n, "cx": cx, "cy": cy, "rx": d1 / 2 * k, "ry": d2 / 2 * k, "angle": ang}
             for n, k in sorted(ratios.items(), reverse=True)]
    h, w = frame.shape[:2]
    return {"cx": int(cx), "cy": int(cy), "outer_radius": int(max(d1, d2) / 2 * ratios[1]),
            "zones": zones, "frame_shape": [h, w], "auto_detected": True, "black_ellipse": ell}


def ellipse_issf(frame):
    """Эллипс чёрного яблока + шаблон зон ISSF (без обучения)."""
    return _ellipse_zones(frame, ISSF_AIR_PISTOL)


def ellipse_fit(frame):
    """Эллипс чёрного яблока + пороги, подобранные по train-выборке KNSA."""
    return _ellipse_zones(frame, KNSA_FIT or ISSF_AIR_PISTOL)


METHODS = {
    "legacy": legacy,
    "app": app,
    "ellipse_issf": ellipse_issf,
    "ellipse_fit": ellipse_fit,
}
