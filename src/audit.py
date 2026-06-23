"""
audit.py — Persistent CSV audit trail.

UPGRADE from original: No logging whatsoever. For any security-sensitive
system, a tamper-evident record of every query, which layer triggered,
and what route was taken is essential for compliance and debugging.

Every row written here is a data point you can later analyse:
  - Which queries hit which security layers?
  - Are there low-confidence answers that need review?
  - What is the p95 latency by route?
"""
import csv
import os
from datetime import datetime, timezone
from threading import Lock
import yaml

with open("config.yaml") as f:
    _config = yaml.safe_load(f)

_LOG_PATH = _config["paths"]["audit_log"]
_FIELDS = [
    "timestamp",
    "query",
    "route",
    "layer_triggered",
    "response_time_ms",
    "confidence",
    "cache_hit",
    "source_doc",
    "flagged",          # True if confidence < 0.6
]
_lock = Lock()          # thread-safe writes for concurrent FastAPI requests


def log_query(
    query: str,
    route: str,
    layer_triggered: str,
    response_time_ms: float,
    confidence: float,
    cache_hit: bool,
    source_doc: str = "unknown",
) -> None:
    """Append one row to the audit CSV. Creates the file with headers if needed."""
    file_exists = os.path.exists(_LOG_PATH)
    row = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "query": query,
        "route": route,
        "layer_triggered": layer_triggered,
        "response_time_ms": round(response_time_ms, 2),
        "confidence": confidence,
        "cache_hit": cache_hit,
        "source_doc": source_doc,
        "flagged": confidence < 0.6 and not cache_hit,
    }
    with _lock:
        with open(_LOG_PATH, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=_FIELDS)
            if not file_exists:
                writer.writeheader()
            writer.writerow(row)


def get_stats() -> dict:
    """Quick summary stats — surfaced by the /stats API endpoint."""
    if not os.path.exists(_LOG_PATH):
        return {"total_queries": 0}

    rows = []
    with open(_LOG_PATH, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    if not rows:
        return {"total_queries": 0}

    total = len(rows)
    cache_hits = sum(1 for r in rows if r["cache_hit"] == "True")
    flagged = sum(1 for r in rows if r["flagged"] == "True")
    secure_route = sum(1 for r in rows if r["route"] == "local_secure")
    avg_ms = sum(float(r["response_time_ms"]) for r in rows) / total

    return {
        "total_queries": total,
        "cache_hit_rate": round(cache_hits / total, 3),
        "secure_route_rate": round(secure_route / total, 3),
        "flagged_low_confidence": flagged,
        "avg_response_time_ms": round(avg_ms, 2),
    }
