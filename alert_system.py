# alert_system.py
import json
from datetime import datetime
from pathlib import Path

ALERT_LOG_FILE = Path("alerts_log.jsonl")


def compute_alert_level(prediction: int, probability: float, intel: dict):
    """
    Central alert escalation policy.

    Inputs
    - prediction: 0 = Normal, 1 = Attack
    - probability: attack probability (class=1 confidence)
    - intel: threat intel lookup result (e.g., lookup_ip output)

    Returns
    - (alert_level, reason)
      alert_level: HIGH / MEDIUM / LOW
      reason: short explanation for UI/logs
    """
    is_attack = (prediction == 1)
    is_malicious_ip = bool(intel.get("is_malicious", False))
    severity = str(intel.get("severity") or "unknown").lower()

    # Model says "Attack"
    if is_attack:
        if is_malicious_ip and severity == "high":
            return "HIGH", "Model=Attack + TI hit (high severity)"
        if is_malicious_ip:
            return "HIGH", "Model=Attack + TI hit (malicious IP)"
        if probability > 0.8:
            return "HIGH", "High-confidence model attack"
        if probability > 0.5:
            return "MEDIUM", "Medium-confidence model attack"
        return "LOW", "Low-confidence model attack"

    # Model says "Normal"
    if is_malicious_ip:
        return "MEDIUM", "Model=Normal but TI hit (possible false negative)"
    return "LOW", "Model=Normal and no TI hit"


def log_alert(alert: dict):
    """
    Append one alert record to JSONL (NDJSON): one JSON object per line.
    """
    record = dict(alert)
    record.setdefault("timestamp", datetime.utcnow().isoformat())

    with ALERT_LOG_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def read_alerts(limit: int = 2000):
    """
    Read the most recent alert records from the JSONL log.
    """
    if not ALERT_LOG_FILE.exists():
        return []

    items = []
    with ALERT_LOG_FILE.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                items.append(json.loads(line))
            except Exception:
                continue

    return items[-limit:]


def calc_stats(alerts: list):
    """
    Lightweight summary stats for the dashboard.
    """
    total = len(alerts)
    level_counts = {"HIGH": 0, "MEDIUM": 0, "LOW": 0}
    ti_hits = 0

    for a in alerts:
        intel = a.get("threat_intel") or {}
        if bool(intel.get("is_malicious", False)):
            ti_hits += 1

        lvl = str(a.get("alert_level") or "LOW").upper()
        if "HIGH" in lvl:
            level_counts["HIGH"] += 1
        elif "MEDIUM" in lvl:
            level_counts["MEDIUM"] += 1
        else:
            level_counts["LOW"] += 1

    return {
        "total": total,
        "ti_hit_rate": round((ti_hits / total), 4) if total else 0.0,
        "alert_level_counts": level_counts,
    }
