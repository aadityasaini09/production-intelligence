# config.py — Dynamic Business Rules & Constants
# NO hardcoded models, categories, or vendors

RISK_COLORS = {
    "CRITICAL": "#FF2D2D",
    "HIGH":     "#FF6B00",
    "MEDIUM":   "#FFC300",
    "LOW":      "#00C851",
    "READY":    "#00C851",
}

READINESS_BANDS = [
    (100, 100, "🟢 100% Ready",    "#00C851"),
    (75,   99, "🟡 75–99% Ready",  "#7ED321"),
    (50,   74, "🟠 50–74% Ready",  "#FFC300"),
    (25,   49, "🔴 25–49% Ready",  "#FF6B00"),
    (0,    24, "🔴 0–24% Ready",   "#FF2D2D"),
]

MISSING_BANDS = {
    0: ("✅ Complete",   "#00C851"),
    1: ("⚠️ 1 Missing",  "#FFC300"),
    2: ("🔶 2 Missing",  "#FF6B00"),
    3: ("🚨 3+ Missing", "#FF2D2D"),
}

PRIORITY_COLORS = {
    "CRITICAL": "#FF2D2D",
    "HIGH":     "#FF6B00",
    "MEDIUM":   "#FFC300",
    "LOW":      "#00C851",
}

def get_readiness_band(pct: float) -> tuple:
    for lo, hi, label, color in READINESS_BANDS:
        if lo <= pct <= hi:
            return label, color
    return "🔴 0–24% Ready", "#FF2D2D"

def get_missing_band(n: int) -> tuple:
    if n == 0: return MISSING_BANDS[0]
    if n == 1: return MISSING_BANDS[1]
    if n == 2: return MISSING_BANDS[2]
    return MISSING_BANDS[3]

def classify_risk_from_readiness(pct: float) -> str:
    if pct >= 100: return "LOW"
    if pct >= 75:  return "MEDIUM"
    if pct >= 50:  return "HIGH"
    return "CRITICAL"
