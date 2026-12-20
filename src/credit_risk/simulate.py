"""Daily scoring job: a stream of simulated applicants for the monitoring dashboard.

The demo gets too few real visitors to monitor, so this job plays the part of a
lender's daily application volume. Each day it draws applicants from the held-out
test customers (people the model never saw), scores them with the live model and
writes them to the score log.

To give the monitoring something real to catch, the applicant mix follows a planned
120-day cycle, as a lender's book would through an economic downturn:

    days   0-54   stable: applicants look like the training population
    days  55-74   stress builds: more applicants already in arrears or near their limit
    days  75-89   peak stress
    days  90-104  recovery
    days 105-119  stable again, then the cycle repeats

Only the mix of who applies changes (customers are re-weighted, not edited), so every
simulated applicant is a real customer record.

Usage:
    python -m credit_risk.simulate            # fill in any missing days up to today
    python -m credit_risk.simulate --daemon   # keep running; check every hour (Docker)
"""

import argparse
import logging
import os
import time
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from credit_risk.config import APPLICANT_COLUMNS, MODEL_DIR
from credit_risk.model import CreditRiskModel
from credit_risk.monitoring import HISTORY_DAYS, ScoreLog

log = logging.getLogger(__name__)

HOLDOUT_FILE = "holdout.csv.gz"
CYCLE_DAYS = 120
BACKFILL_DAYS = 89  # on first run, fill the 90-day chart: stable, then stress building
DAILY_VOLUME = 220
STRESS_STRENGTH = 0.6  # how strongly peak stress favours risky applicants (peak score PSI ~0.4)


def stress(day_index: int) -> float:
    """0 = normal conditions, 1 = peak stress."""
    d = day_index % CYCLE_DAYS
    if d < 55 or d >= 105:
        return 0.0
    if d < 75:
        return (d - 55) / 20
    if d < 90:
        return 1.0
    return 1 - (d - 90) / 15


def risk_signal(pool: pd.DataFrame) -> np.ndarray:
    """What shifts in a downturn: arrears and how close accounts are to their limit."""
    arrears = pool["pay_status_1"].clip(lower=0, upper=3).to_numpy()
    utilisation = (pool["bill_amt_1"] / pool["limit_bal"]).clip(0, 1.2).to_numpy()
    return arrears + 2 * utilisation


def daily_batch(pool: pd.DataFrame, day: date, day_index: int) -> pd.DataFrame:
    rng = np.random.default_rng(day.toordinal())  # same day, same applicants
    weekend = day.weekday() >= 5
    n = int(rng.poisson(DAILY_VOLUME * (0.6 if weekend else 1.0)))
    weights = np.exp(STRESS_STRENGTH * stress(day_index) * risk_signal(pool))
    idx = rng.choice(len(pool), size=n, replace=True, p=weights / weights.sum())
    return pool.iloc[idx].reset_index(drop=True)


def timestamps_for(day: date, n: int, now: datetime) -> list[datetime]:
    rng = np.random.default_rng(day.toordinal() + 1)
    start = datetime(day.year, day.month, day.day, tzinfo=UTC)
    span = 86_400 if day < now.date() else max(int((now - start).total_seconds()), 1)
    return [start + timedelta(seconds=int(s)) for s in np.sort(rng.integers(0, span, n))]


def run_once(model_dir: Path, score_log: ScoreLog, now: datetime | None = None) -> int:
    """Score every day that is missing from the log, up to today. Returns rows added."""
    now = now or datetime.now(UTC)
    today = now.date()
    model = CreditRiskModel.load(model_dir)
    pool = pd.read_csv(model_dir / HOLDOUT_FILE)[APPLICANT_COLUMNS]

    start = score_log.get_meta("scenario_start")
    if start is None:
        start = (today - timedelta(days=BACKFILL_DAYS)).isoformat()
        score_log.set_meta("scenario_start", start)
    scenario_start = date.fromisoformat(start)

    done = score_log.days_logged("simulated")
    first = max(scenario_start, today - timedelta(days=HISTORY_DAYS - 1))
    added = 0
    for offset in range((today - first).days + 1):
        day = first + timedelta(days=offset)
        if day.isoformat() in done:
            continue
        batch = daily_batch(pool, day, (day - scenario_start).days)
        pd_values = model.predict_pd(batch)
        score_log.append(
            batch,
            pd_values,
            [model.decision(float(p)) for p in pd_values],
            source="simulated",
            model_version=model.metadata.version,
            timestamps=timestamps_for(day, len(batch), now),
        )
        added += len(batch)
        log.info(
            "%s: scored %d simulated applicants (stress %.2f)",
            day,
            len(batch),
            stress((day - scenario_start).days),
        )
    return added


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--daemon", action="store_true", help="keep running, check hourly")
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--db", type=Path, default=os.environ.get("MONITORING_DB"))
    args = parser.parse_args()
    if not args.db:
        parser.error("set --db or MONITORING_DB")
    score_log = ScoreLog(args.db)
    while True:
        try:
            run_once(args.model_dir, score_log)
        except Exception:
            if not args.daemon:
                raise
            log.exception("Daily scoring run failed; will retry in an hour")
        if not args.daemon:
            break
        time.sleep(3600)


if __name__ == "__main__":
    main()
