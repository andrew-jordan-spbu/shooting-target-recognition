"""Russian labels for session settings, shared by the web pages and the reports."""
from typing import Any, Dict, List, Optional, Tuple

SCORING_RULE_LABELS = {
    "touch": "по касанию (ISSF)",
    "center": "по центру пробоины",
}

CALIBRATION_METHOD_LABELS = {
    "black_ellipse": "эллипс чёрного яблока, шаблон ISSF",
    "rings": "запасной метод: поиск колец",
    "semi_manual": "полуавтоматическая разметка",
}


def settings_summary(settings: Optional[Dict[str, Any]],
                     zones: Optional[Dict[str, Any]] = None) -> List[Tuple[str, str]]:
    """(label, value) pairs describing how a session was scored."""
    settings = settings or {}
    rows: List[Tuple[str, str]] = []
    if settings.get("model"):
        rows.append(("Модель", str(settings["model"])))
    if settings.get("conf") is not None:
        rows.append(("Порог уверенности", f"{float(settings['conf']):.2f}".replace(".", ",")))
    if settings.get("scoring_rule"):
        rows.append(("Подсчёт", SCORING_RULE_LABELS.get(settings["scoring_rule"],
                                                       settings["scoring_rule"])))
    if zones:
        method = zones.get("method")
        if method:
            text = CALIBRATION_METHOD_LABELS.get(method, method)
            if zones.get("edited") and method != "semi_manual":
                text += ", поправлена вручную"
            rows.append(("Калибровка", text))
    return rows
