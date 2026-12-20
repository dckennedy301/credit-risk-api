"""Production monitoring: log every score, measure drift against the training reference.

The population stability index (PSI) is the standard credit-risk measure of how far a
population has moved from the one a scorecard was built on:

    PSI = sum over bins of (actual% - expected%) * ln(actual% / expected%)

Industry convention: below 0.10 stable, 0.10-0.25 worth investigating, above 0.25 a
significant shift (review the model). Bins are fixed from the reference sample, so
every window is compared on the same scale.

Uses only NumPy, pandas and the standard library, so it runs inside the API image.
"""

import json
import os
import sqlite3
import threading
import time
from collections.abc import Iterable
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from credit_risk.config import APPLICANT_COLUMNS
from credit_risk.features import FEATURE_DESCRIPTIONS, FEATURES, build_features

REFERENCE_FILE = "reference.json"
PSI_AMBER = 0.10
PSI_RED = 0.25
N_BINS = 10
WINDOW_DAYS = 7  # PSI is measured on a rolling week of applications
HISTORY_DAYS = 90  # days shown on the dashboard
MIN_WINDOW_SIZE = 200  # below this a PSI is too noisy to report
EPS = 1e-4  # stands in for an empty bin, so the log is defined


# ── PSI ──────────────────────────────────────────────────────────────────────


def bin_edges(values: np.ndarray, n_bins: int = N_BINS) -> list[float]:
    """Inner cut points at reference quantiles. Features with few distinct values
    (e.g. months overdue) get fewer bins, one per value where possible."""
    values = np.asarray(values, dtype=float)
    distinct = np.unique(values)
    if len(distinct) <= n_bins:
        # Cut halfway between neighbouring values: one bin per value.
        return ((distinct[:-1] + distinct[1:]) / 2).round(6).tolist()
    qs = np.quantile(values, np.linspace(0, 1, n_bins + 1)[1:-1])
    return np.unique(qs.round(6)).tolist()


def proportions(values: Iterable[float], edges: list[float]) -> np.ndarray:
    values = np.asarray(list(values) if not isinstance(values, np.ndarray) else values, float)
    counts = np.bincount(np.searchsorted(edges, values, side="right"), minlength=len(edges) + 1)
    return counts / max(counts.sum(), 1)


def psi(expected: np.ndarray, actual: np.ndarray) -> float:
    e = np.clip(np.asarray(expected, float), EPS, None)
    a = np.clip(np.asarray(actual, float), EPS, None)
    return float(np.sum((a - e) * np.log(a / e)))


def status(value: float | None) -> str:
    if value is None:
        return "insufficient"
    if value >= PSI_RED:
        return "red"
    if value >= PSI_AMBER:
        return "amber"
    return "green"


# ── Reference profile (saved next to the model at training time) ─────────────


def build_reference(
    applicants: pd.DataFrame, pd_values: np.ndarray, threshold: float, review_band: float
) -> dict:
    """Distribution of the score and every feature on the reference (validation) sample.
    The approval rate counts automatic approvals only (below the manual-review band),
    the same definition the score log uses."""
    features = build_features(applicants)
    profile = {"score": _profile(pd_values)}
    profile |= {name: _profile(features[name].to_numpy()) for name in FEATURES}
    return {
        "sample": "validation",
        "n": int(len(applicants)),
        "approval_rate": round(float((pd_values < threshold - review_band).mean()), 4),
        "mean_pd": round(float(pd_values.mean()), 4),
        "variables": profile,
    }


def _profile(values: np.ndarray) -> dict:
    edges = bin_edges(values)
    return {
        "edges": edges,
        "labels": bin_labels(values, edges),
        "expected": proportions(values, edges).round(6).tolist(),
    }


def bin_labels(values: np.ndarray, edges: list[float]) -> list[str]:
    """Readable names for the bins: the value itself for count-like features
    ("0", "1", ... "6+"), otherwise a range ("30k–50k" for money, "12%–15%" for ratios)."""
    distinct = np.unique(np.asarray(values, dtype=float))
    if len(distinct) <= N_BINS:
        names = [f"{v:g}" for v in distinct]
        return names[:-1] + [names[-1] + "+"]
    big = max(abs(e) for e in edges) >= 1000  # money amounts; everything else is a ratio

    def fmt(x: float) -> str:
        if big:
            return f"{x / 1000:g}k"
        return f"{100 * x:.0f}%" if abs(x) >= 0.1 else f"{100 * x:.1f}%"

    inner = [f"{fmt(a)}–{fmt(b)}" for a, b in zip(edges[:-1], edges[1:], strict=True)]
    return [f"< {fmt(edges[0])}", *inner, f"≥ {fmt(edges[-1])}"]


def load_reference(model_dir: Path) -> dict | None:
    path = Path(model_dir) / REFERENCE_FILE
    return json.loads(path.read_text()) if path.exists() else None


def psi_table(reference: dict, scores: np.ndarray, features: pd.DataFrame) -> dict[str, float]:
    columns = {"score": scores} | {name: features[name].to_numpy() for name in FEATURES}
    out = {}
    for name, values in columns.items():
        ref = reference["variables"][name]
        out[name] = round(psi(ref["expected"], proportions(values, ref["edges"])), 4)
    return out


# ── Score log (SQLite) ───────────────────────────────────────────────────────

SCHEMA = f"""
CREATE TABLE IF NOT EXISTS scores (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,              -- UTC timestamp, ISO 8601
    day TEXT NOT NULL,             -- UTC date the application belongs to
    source TEXT NOT NULL,          -- 'demo' (a visitor) or 'simulated' (daily job)
    model_version TEXT NOT NULL,
    pd REAL NOT NULL,
    decision TEXT NOT NULL,
    {", ".join(f"{c} REAL NOT NULL" for c in APPLICANT_COLUMNS)}
);
CREATE INDEX IF NOT EXISTS scores_day_source ON scores (day, source);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""


class ScoreLog:
    """Append-only log of scored applications. No IP addresses or personal data:
    only the account figures the model sees, the score and the decision."""

    def __init__(self, path: Path | str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        with self._connect() as con:
            con.executescript(SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(self.path, timeout=10)
        con.execute("PRAGMA journal_mode=WAL")  # the API and the daily job share the file
        return con

    def append(
        self,
        applicants: pd.DataFrame,
        pd_values: np.ndarray,
        decisions: list[str],
        source: str,
        model_version: str,
        timestamps: list[datetime] | None = None,
    ) -> None:
        now = datetime.now(UTC)
        timestamps = timestamps or [now] * len(applicants)
        rows = [
            (
                ts.isoformat(timespec="seconds"),
                ts.date().isoformat(),
                source,
                model_version,
                float(p),
                d,
                *(float(v) for v in row),
            )
            for ts, p, d, row in zip(
                timestamps,
                pd_values,
                decisions,
                applicants[APPLICANT_COLUMNS].itertuples(index=False),
                strict=True,
            )
        ]
        cols = ["ts", "day", "source", "model_version", "pd", "decision", *APPLICANT_COLUMNS]
        sql = f"INSERT INTO scores ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})"
        with self._lock, self._connect() as con:
            con.executemany(sql, rows)

    def days_logged(self, source: str) -> set[str]:
        with self._connect() as con:
            rows = con.execute("SELECT DISTINCT day FROM scores WHERE source = ?", (source,))
            return {r[0] for r in rows}

    def get_meta(self, key: str) -> str | None:
        with self._connect() as con:
            row = con.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return row[0] if row else None

    def set_meta(self, key: str, value: str) -> None:
        with self._lock, self._connect() as con:
            con.execute("INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)", (key, value))

    def read(self, since: date) -> pd.DataFrame:
        with self._connect() as con:
            return pd.read_sql_query(
                "SELECT * FROM scores WHERE day >= ? ORDER BY ts", con, params=(since.isoformat(),)
            )


def score_log_from_env() -> ScoreLog | None:
    """Logging is on when MONITORING_DB is set (Docker sets it); off in tests and dev."""
    path = os.environ.get("MONITORING_DB")
    return ScoreLog(path) if path else None


# ── Dashboard data ───────────────────────────────────────────────────────────


def build_dashboard(
    log: ScoreLog,
    reference: dict,
    model_meta: dict,
    today: date | None = None,
    challenger: dict | None = None,
) -> dict:
    """Everything the Model health page shows, from the score log."""
    today = today or datetime.now(UTC).date()
    start = today - timedelta(days=HISTORY_DAYS - 1)
    df = log.read(start - timedelta(days=WINDOW_DAYS))
    sim = df[df["source"] == "simulated"]
    demo = df[df["source"] == "demo"]
    days = [start + timedelta(days=i) for i in range(HISTORY_DAYS)]

    daily = []
    for d in days:
        key = d.isoformat()
        day_rows = sim[sim["day"] == key]
        window = sim[
            (sim["day"] > (d - timedelta(days=WINDOW_DAYS)).isoformat()) & (sim["day"] <= key)
        ]
        score_psi = None
        if len(window) >= MIN_WINDOW_SIZE:
            ref = reference["variables"]["score"]
            score_psi = round(psi(ref["expected"], proportions(window["pd"], ref["edges"])), 4)
        n = len(day_rows)
        daily.append(
            {
                "day": key,
                "n": n,
                "demo_n": int((demo["day"] == key).sum()),
                "approval_rate": _rate(day_rows, "approve"),
                "review_rate": _rate(day_rows, "review"),
                "decline_rate": _rate(day_rows, "decline"),
                "mean_pd": round(float(day_rows["pd"].mean()), 4) if n else None,
                "score_psi": score_psi,
            }
        )

    # Latest full window: PSI for the score and every feature.
    latest = sim[sim["day"] > (today - timedelta(days=WINDOW_DAYS)).isoformat()]
    variables = []
    if len(latest) >= MIN_WINDOW_SIZE:
        features = build_features(latest[APPLICANT_COLUMNS])
        table = psi_table(reference, latest["pd"].to_numpy(), features)
        for name, value in table.items():
            ref = reference["variables"][name]
            variables.append(
                {
                    "name": name,
                    "label": "Score (probability of default)"
                    if name == "score"
                    else FEATURE_DESCRIPTIONS[name],
                    "psi": value,
                    "status": status(value),
                    "labels": ref.get("labels"),
                    "expected": ref["expected"],
                    "actual": proportions(
                        latest["pd"] if name == "score" else features[name], ref["edges"]
                    )
                    .round(4)
                    .tolist(),
                }
            )
        variables.sort(key=lambda v: (v["name"] != "score", -v["psi"]))

    score_status = status(variables[0]["psi"]) if variables else "insufficient"
    drifting = [v["label"] for v in variables[1:] if v["status"] == "red"]
    return {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "today": today.isoformat(),
        "model": {
            "version": model_meta["version"],
            "threshold": model_meta["threshold"],
            "auc": model_meta["metrics"].get("xgb_auc"),
        },
        "thresholds": {"amber": PSI_AMBER, "red": PSI_RED, "window_days": WINDOW_DAYS},
        "reference": {
            "sample": reference["sample"],
            "n": reference["n"],
            "approval_rate": reference["approval_rate"],
            "mean_pd": reference["mean_pd"],
        },
        "status": score_status,
        "drifting_features": drifting,
        "latest_window": {
            "from": (today - timedelta(days=WINDOW_DAYS - 1)).isoformat(),
            "to": today.isoformat(),
            "n": int(len(latest)),
            "approval_rate": _rate(latest, "approve"),
            "mean_pd": round(float(latest["pd"].mean()), 4) if len(latest) else None,
        },
        "totals": {"simulated": int(len(sim)), "demo": int(len(demo))},
        "daily": daily,
        "variables": variables,
        "challenger": challenger,
    }


def _rate(rows: pd.DataFrame, decision: str) -> float | None:
    if not len(rows):
        return None
    return round(float((rows["decision"] == decision).mean()), 4)


class DashboardCache:
    """The dashboard is computed from up to 100k rows: cache it for a few minutes."""

    def __init__(self, ttl_seconds: int = 300):
        self.ttl = ttl_seconds
        self._value: dict | None = None
        self._at = 0.0
        self._lock = threading.Lock()

    def get(self, compute) -> dict:
        with self._lock:
            if self._value is None or time.monotonic() - self._at > self.ttl:
                self._value = compute()
                self._at = time.monotonic()
            return self._value
