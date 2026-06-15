# threat_intel.py
import json
import random
from functools import lru_cache
from pathlib import Path

TI_SAMPLE_FILE = Path("ti_sample.json")

# Minimal fallback so the app can still run if ti_sample.json is missing/invalid.
DEFAULT_TI_DATA = {
    "192.168.1.10": {"severity": "high", "tags": ["bruteforce", "ssh"], "source": "local_sample"},
    "10.0.0.5": {"severity": "medium", "tags": ["scan"], "source": "local_sample"},
}


def _load_ti_data() -> dict:
    """
    Load local threat intelligence data.

    Priority
    1) Read ti_sample.json from the project root
    2) Fallback to DEFAULT_TI_DATA if the file is missing or invalid
    """
    if TI_SAMPLE_FILE.exists():
        try:
            with TI_SAMPLE_FILE.open("r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return DEFAULT_TI_DATA

    return DEFAULT_TI_DATA


@lru_cache(maxsize=2048)
def lookup_ip(ip: str) -> dict:
    """
    Threat intel lookup by IP.

    Returns a normalized dict so alerting/UI can rely on stable keys.
    """
    ti_data = _load_ti_data()
    record = ti_data.get(ip)

    if record:
        is_malicious = True
        severity = record.get("severity", "medium")
        tags = record.get("tags", [])
        source = record.get("source", "local_sample")
        msg = f"TI hit for {ip}: severity={severity}, tags={tags}"
    else:
        is_malicious = False
        severity = "unknown"
        tags = []
        source = "none"
        msg = f"No TI match for {ip}"

    return {
        "ip": ip,
        "is_malicious": is_malicious,
        "severity": severity,
        "tags": tags,
        "source": source,
        "message": msg,
    }


def get_random_demo_ip(malicious_prob: float = 0.3) -> str:
    """
    Demo helper used by traffic simulation.

    With probability malicious_prob:
      - choose a random IP from the TI dataset (simulates known bad IPs)
    Otherwise:
      - generate a random private IP (simulates normal internal traffic)
    """
    ti_data = _load_ti_data()
    ti_ips = list(ti_data.keys())

    if ti_ips and random.random() < malicious_prob:
        return random.choice(ti_ips)

    return f"192.168.1.{random.randint(1, 255)}"
