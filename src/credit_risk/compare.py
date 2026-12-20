"""Champion vs challenger review: promote a new model only if it holds up.

Compares the live model (models/) with a challenger (models/challenger/) on the same
held-out test customers and writes the review to models/challenger/review.json.
The challenger is promoted only if every check passes:

    - ranking power: test AUC no more than 0.005 below the champion
    - calibration:   Brier score no more than 0.002 worse
    - business:      expected cost per applicant no more than 2% higher
    - fairness:      approval-rate ratios (sex, age) stay at or above 0.8
    - behaviour:     no applicant's risk rises when they pay more (the reason for
                     the challenger)

Usage:
    python -m credit_risk.compare             # write the review, print the verdict
    python -m credit_risk.compare --promote   # also make the challenger live, if it passed
"""

import argparse
import json
import logging
import shutil
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from credit_risk.config import MODEL_DIR
from credit_risk.features import FEATURES, build_features
from credit_risk.model import META_FILE, MODEL_FILE, CreditRiskModel
from credit_risk.monitoring import REFERENCE_FILE
from credit_risk.simulate import HOLDOUT_FILE

log = logging.getLogger(__name__)
REVIEW_FILE = "review.json"
MODEL_FILES = [MODEL_FILE, META_FILE, "report.json", REFERENCE_FILE, HOLDOUT_FILE]

MAX_AUC_DROP = 0.005
MAX_BRIER_RISE = 0.002
MAX_COST_RISE = 0.02  # relative
MIN_FAIRNESS_RATIO = 0.8

# "Paying more should never raise risk": nudge each payment feature in the good
# direction and count applicants whose probability of default goes up.
GOOD_NUDGES = {
    "n_months_paid_full": 1.0,
    "repayment_ratio_recent": 0.1,
    "repayment_ratio_avg": 0.1,
    "payment_to_limit_avg": 0.02,
}


def perverse_share(model: CreditRiskModel, applicants: pd.DataFrame) -> dict[str, float]:
    """Share of applicants whose risk rises after an improvement in payment behaviour."""
    features = build_features(applicants)
    base = model.booster.predict(xgb.DMatrix(features, feature_names=FEATURES))
    out = {}
    for name, step in GOOD_NUDGES.items():
        nudged = features.copy()
        nudged[name] = nudged[name] + step
        after = model.booster.predict(xgb.DMatrix(nudged, feature_names=FEATURES))
        out[name] = round(float(np.mean(after > base + 1e-6)), 4)
    return out


def summarise(model: CreditRiskModel, applicants: pd.DataFrame) -> dict:
    m = model.metadata.metrics
    f = model.metadata.fairness
    return {
        "version": model.metadata.version,
        "trained_on": model.metadata.trained_on,
        "auc": m["xgb_auc"],
        "gini": m["xgb_gini"],
        "ks": m["xgb_ks"],
        "brier": m["xgb_brier"],
        "threshold": m["threshold"],
        "approval_rate": m["test_approval_rate"],
        "default_rate_if_approved": m["test_default_rate_if_approved"],
        "expected_cost": m["expected_cost_model"],
        "fairness_ratio_sex": f["sex_group"]["approval_rate_ratio"],
        "fairness_ratio_age": f["age_group"]["approval_rate_ratio"],
        "risk_rises_when_paying_more": perverse_share(model, applicants),
    }


def review(champion_dir: Path, challenger_dir: Path) -> dict:
    champion = CreditRiskModel.load(champion_dir)
    challenger = CreditRiskModel.load(challenger_dir)
    applicants = pd.read_csv(champion_dir / HOLDOUT_FILE)
    a, b = summarise(champion, applicants), summarise(challenger, applicants)
    worst_perverse = max(b["risk_rises_when_paying_more"].values())
    checks = [
        _check(
            "Ranking power (test AUC)",
            b["auc"] >= a["auc"] - MAX_AUC_DROP,
            f"{b['auc']:.3f} vs {a['auc']:.3f} (allowed drop {MAX_AUC_DROP})",
        ),
        _check(
            "Calibration (Brier score, lower is better)",
            b["brier"] <= a["brier"] + MAX_BRIER_RISE,
            f"{b['brier']:.4f} vs {a['brier']:.4f}",
        ),
        _check(
            "Expected cost per applicant",
            b["expected_cost"] <= a["expected_cost"] * (1 + MAX_COST_RISE),
            f"{b['expected_cost']:.3f} vs {a['expected_cost']:.3f}",
        ),
        _check(
            "Fairness (approval-rate ratios)",
            min(b["fairness_ratio_sex"], b["fairness_ratio_age"]) >= MIN_FAIRNESS_RATIO,
            f"sex {b['fairness_ratio_sex']:.2f}, age {b['fairness_ratio_age']:.2f} "
            f"(minimum {MIN_FAIRNESS_RATIO})",
        ),
        _check(
            "Paying more never raises risk",
            worst_perverse == 0,
            f"{worst_perverse:.1%} of applicants affected "
            f"(champion: {max(a['risk_rises_when_paying_more'].values()):.1%})",
        ),
    ]
    passed = all(c["passed"] for c in checks)
    return {
        "reviewed_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "champion": a,
        "challenger": b,
        "checks": checks,
        "passed": passed,
        "decision": "promote" if passed else "keep champion",
        "promoted": False,
    }


def _check(name: str, passed: bool, detail: str) -> dict:
    return {"name": name, "passed": bool(passed), "detail": detail}


def promote(champion_dir: Path, challenger_dir: Path, result: dict) -> Path:
    """Archive the champion, copy the challenger in, keep the review with the new model."""
    old = json.loads((champion_dir / META_FILE).read_text())["version"]
    archive = champion_dir / "archive" / old
    archive.mkdir(parents=True, exist_ok=True)
    for name in MODEL_FILES:
        if (champion_dir / name).exists():
            shutil.copy2(champion_dir / name, archive / name)
    for name in MODEL_FILES:
        shutil.copy2(challenger_dir / name, champion_dir / name)
    result["promoted"] = True
    (champion_dir / REVIEW_FILE).write_text(json.dumps(result, indent=2))
    return archive


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--promote", action="store_true")
    args = parser.parse_args()
    champion_dir, challenger_dir = args.model_dir, args.model_dir / "challenger"

    result = review(champion_dir, challenger_dir)
    # The latest review is shown on the Model health page, whatever the outcome.
    for directory in (challenger_dir, champion_dir):
        (directory / REVIEW_FILE).write_text(json.dumps(result, indent=2))
    for c in result["checks"]:
        print(f"{'PASS' if c['passed'] else 'FAIL'}  {c['name']}: {c['detail']}")
    print(f"Decision: {result['decision']}")

    if args.promote:
        if not result["passed"]:
            raise SystemExit("Not promoted: the challenger failed at least one check.")
        archive = promote(champion_dir, challenger_dir, result)
        print(f"Promoted {result['challenger']['version']}; old model archived in {archive}")


if __name__ == "__main__":
    main()
