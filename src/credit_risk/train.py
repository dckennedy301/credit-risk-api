"""Train, compare against baselines, pick a cost-based cut-off, audit fairness, save.

Usage:
    python -m credit_risk.train                # real data (run `make data` first)
    python -m credit_risk.train --challenger   # train a challenger into models/challenger
    python -m credit_risk.train --unconstrained  # without the monotonic constraints
    python -m credit_risk.train --synthetic    # fake data, for CI and smoke tests
"""

import argparse
import json
import logging
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from credit_risk.config import (
    APPLICANT_COLUMNS,
    COST_FALSE_APPROVE,
    COST_FALSE_DECLINE,
    MLFLOW_TRACKING_URI,
    MODEL_DIR,
    PROCESSED_DATA,
    RANDOM_SEED,
    REVIEW_BAND,
    TARGET,
)
from credit_risk.data import load, make_synthetic
from credit_risk.features import FEATURES, build_features
from credit_risk.model import CreditRiskModel, ModelMetadata
from credit_risk.monitoring import REFERENCE_FILE, build_reference
from credit_risk.simulate import HOLDOUT_FILE

log = logging.getLogger(__name__)

XGB_PARAMS = {
    "n_estimators": 1000,
    "max_depth": 4,
    "learning_rate": 0.03,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 5,
    # Early stopping watches the last metric (AUC) on the last eval set (validation).
    "eval_metric": ["logloss", "auc"],
    "early_stopping_rounds": 50,
    "random_state": RANDOM_SEED,
}

# Business rules the model must respect. +1 means "can only raise risk", -1 "can only
# lower it". Without them the model learns from the data that customers recorded as
# "paid in full" default more often, which a lender could not defend. Added in the
# 2026-12-19 champion/challenger review (see compare.py); the live model uses them.
MONOTONE_CONSTRAINTS = {
    "months_overdue_recent": 1,
    "max_months_overdue": 1,
    "n_months_late": 1,
    "n_months_paid_full": -1,
    "repayment_ratio_recent": -1,
    "repayment_ratio_avg": -1,
    "payment_to_limit_avg": -1,
}


def split(df: pd.DataFrame):
    """60% train / 20% validation (early stopping, cut-off choice) / 20% test (reporting)."""
    train, rest = train_test_split(df, test_size=0.4, stratify=df[TARGET], random_state=RANDOM_SEED)
    valid, test = train_test_split(
        rest, test_size=0.5, stratify=rest[TARGET], random_state=RANDOM_SEED
    )
    return train, valid, test


def ks_statistic(y, score) -> float:
    """Kolmogorov–Smirnov: max gap between defaulter and non-defaulter score distributions,
    a standard credit-scoring measure of separation."""
    fpr, tpr, _ = roc_curve(y, score)
    return float(np.max(tpr - fpr))


def ranking_metrics(y, score) -> dict:
    auc = roc_auc_score(y, score)
    return {"auc": auc, "gini": 2 * auc - 1, "ks": ks_statistic(y, score)}


def expected_cost(y, pd_values, threshold) -> float:
    declined = pd_values >= threshold
    false_approve = (~declined & (y == 1)).sum()
    false_decline = (declined & (y == 0)).sum()
    return float(COST_FALSE_APPROVE * false_approve + COST_FALSE_DECLINE * false_decline) / len(y)


def choose_threshold(y, pd_values) -> float:
    grid = np.arange(0.05, 0.95, 0.01)
    costs = [expected_cost(y, pd_values, t) for t in grid]
    return float(round(grid[int(np.argmin(costs))], 2))


def calibration_table(y, pd_values, bins: int = 10) -> list[dict]:
    frame = pd.DataFrame({"y": y, "pd": pd_values})
    frame["bin"] = pd.qcut(frame["pd"], bins, labels=False, duplicates="drop")
    grouped = frame.groupby("bin").agg(predicted=("pd", "mean"), observed=("y", "mean"))
    return grouped.round(4).to_dict(orient="records")


def fairness_report(test: pd.DataFrame, pd_values: np.ndarray, threshold: float) -> dict:
    """Protected attributes are excluded from the model; this checks outcomes by group."""
    frame = test.assign(
        pd=pd_values,
        approved=pd_values < threshold,
        sex_group=test["sex"].map({1: "male", 2: "female"}),
        age_group=pd.cut(test["age"], [0, 29, 44, 200], labels=["<30", "30-44", "45+"]),
    )
    report = {}
    for attr in ["sex_group", "age_group"]:
        rows = {}
        for group, g in frame.groupby(attr, observed=True):
            rows[str(group)] = {
                "n": int(len(g)),
                "approval_rate": round(float(g["approved"].mean()), 4),
                "default_rate_if_approved": round(float(g.loc[g["approved"], TARGET].mean()), 4),
                "auc": round(float(roc_auc_score(g[TARGET], g["pd"])), 4),
            }
        rates = [r["approval_rate"] for r in rows.values()]
        report[attr] = {
            "groups": rows,
            # Below 0.8 is the common "four-fifths" warning sign for disparate impact.
            "approval_rate_ratio": round(min(rates) / max(rates), 4),
        }
    return report


def train(df: pd.DataFrame, source: str, monotone: bool = True):
    """Returns (model, chart report, monitoring artefacts)."""
    tr, va, te = split(df)
    x_tr, x_va, x_te = (build_features(d) for d in (tr, va, te))
    y_tr, y_va, y_te = (d[TARGET].to_numpy() for d in (tr, va, te))

    # Baseline 1: a single rule a credit analyst might use ("worst arrears").
    rule_score = x_te["max_months_overdue"].to_numpy()
    # Baseline 2: logistic regression, the traditional scorecard model.
    logreg = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(x_tr, y_tr)
    logreg_pd = logreg.predict_proba(x_te)[:, 1]

    params = XGB_PARAMS | ({"monotone_constraints": MONOTONE_CONSTRAINTS} if monotone else {})
    clf = xgb.XGBClassifier(**params).fit(
        x_tr, y_tr, eval_set=[(x_tr, y_tr), (x_va, y_va)], verbose=False
    )
    pd_valid = clf.predict_proba(x_va)[:, 1]
    pd_test = clf.predict_proba(x_te)[:, 1]
    threshold = choose_threshold(y_va, pd_valid)

    metrics = {
        **{f"xgb_{k}": v for k, v in ranking_metrics(y_te, pd_test).items()},
        **{f"logreg_{k}": v for k, v in ranking_metrics(y_te, logreg_pd).items()},
        **{f"rule_{k}": v for k, v in ranking_metrics(y_te, rule_score).items()},
        "xgb_pr_auc": average_precision_score(y_te, pd_test),
        "xgb_brier": brier_score_loss(y_te, pd_test),
        "threshold": threshold,
        "test_approval_rate": float((pd_test < threshold).mean()),
        "test_default_rate_if_approved": float(y_te[pd_test < threshold].mean()),
        "test_default_rate_overall": float(y_te.mean()),
        "expected_cost_model": expected_cost(y_te, pd_test, threshold),
        "expected_cost_approve_all": expected_cost(y_te, pd_test, 1.01),
        "best_iteration": int(clf.best_iteration),
        "n_train": len(tr),
        "n_test": len(te),
    }
    metrics = {k: round(float(v), 4) for k, v in metrics.items()}
    fairness = fairness_report(te, pd_test, threshold)
    calibration = calibration_table(y_te, pd_test)

    meta = ModelMetadata(
        version=datetime.now(UTC).strftime("%Y%m%d-%H%M%S"),
        feature_names=FEATURES,
        threshold=threshold,
        review_band=REVIEW_BAND,
        trained_on=source + (" (monotonic constraints)" if monotone else ""),
        metrics=metrics,
        fairness=fairness,
    )
    report = build_report(
        clf.evals_result(),
        int(clf.best_iteration),
        y_te,
        {"xgboost": pd_test, "logistic_regression": logreg_pd, "rule": rule_score},
        metrics,
        y_va,
        pd_valid,
        len(va),
    )
    _log_to_mlflow(metrics, fairness, calibration, source, report, monotone)
    artefacts = {
        # Drift is measured against the validation sample: out-of-sample scores.
        "reference": build_reference(va, pd_valid, threshold, REVIEW_BAND),
        # Unseen customers for the simulated daily applications (see simulate.py).
        "holdout": te[APPLICANT_COLUMNS + [TARGET]],
    }
    # Keep only the trees up to the best round: the booster otherwise also holds the
    # rounds trained after it (before early stopping kicked in), and would serve
    # slightly different scores from the ones every metric above was measured on.
    booster = clf.get_booster()[: clf.best_iteration + 1]
    return CreditRiskModel(booster, meta), report, artefacts


def _roc_points(y, score, max_points: int = 120) -> list[list[float]]:
    fpr, tpr, _ = roc_curve(y, score)
    idx = np.unique(np.linspace(0, len(fpr) - 1, min(max_points, len(fpr))).astype(int))
    return [[round(float(fpr[i]), 4), round(float(tpr[i]), 4)] for i in idx]


def build_report(
    evals: dict,
    best_iteration: int,
    y_te,
    test_scores: dict,
    metrics: dict,
    y_va,
    pd_valid,
    n_valid: int,
) -> dict:
    """Data behind the charts on the demo page and in the README, all from this run.

    - training: AUC and log-loss per boosting round on train and validation data
    - roc: ROC curves on the untouched test set, for the model and both baselines
    - calibration: predicted vs observed default rate, by tenth of predicted risk (test)
    - cutoff: cost and approval rate for each possible cut-off. The cut-off is
      chosen on validation data, then reported on test data.
    """
    train_curve, valid_curve = evals["validation_0"], evals["validation_1"]
    pd_test = test_scores["xgboost"]
    grid = np.round(np.arange(0.02, 0.61, 0.01), 2)
    base_rate = float(np.mean(y_te))
    frame = pd.DataFrame({"y": y_te, "pd": pd_test})
    frame["bin"] = pd.qcut(frame["pd"], 10, labels=False, duplicates="drop")
    calib = frame.groupby("bin").agg(
        predicted=("pd", "mean"), observed=("y", "mean"), n=("y", "size")
    )
    return {
        "summary": {
            "n_train": int(metrics["n_train"]),
            "n_valid": int(n_valid),
            "n_test": int(metrics["n_test"]),
            "default_rate": round(base_rate, 4),
            "accuracy_if_approve_all": round(1 - base_rate, 4),
            "best_iteration": best_iteration,
            "threshold": metrics["threshold"],
        },
        "training": {
            "rounds": list(range(1, len(train_curve["auc"]) + 1)),
            "train_auc": [round(v, 4) for v in train_curve["auc"]],
            "valid_auc": [round(v, 4) for v in valid_curve["auc"]],
            "train_logloss": [round(v, 4) for v in train_curve["logloss"]],
            "valid_logloss": [round(v, 4) for v in valid_curve["logloss"]],
            "best_round": best_iteration + 1,
        },
        "roc": {
            name: {
                "auc": round(float(roc_auc_score(y_te, score)), 4),
                "points": _roc_points(y_te, score),
            }
            for name, score in test_scores.items()
        },
        "calibration": [
            {
                "predicted": round(float(r.predicted), 4),
                "observed": round(float(r.observed), 4),
                "n": int(r.n),
            }
            for r in calib.itertuples()
        ],
        "cutoff": {
            "thresholds": grid.tolist(),
            "cost_valid": [round(expected_cost(y_va, pd_valid, t), 4) for t in grid],
            "cost_test": [round(expected_cost(y_te, pd_test, t), 4) for t in grid],
            "approval_rate_test": [round(float((pd_test < t).mean()), 4) for t in grid],
            "default_rate_if_approved_test": [
                round(float(y_te[pd_test < t].mean()), 4) if (pd_test < t).any() else 0.0
                for t in grid
            ],
            "cost_approve_all": metrics["expected_cost_approve_all"],
            "chosen": metrics["threshold"],
        },
    }


def _log_to_mlflow(
    metrics: dict, fairness: dict, calibration: list, source: str, report: dict, monotone: bool
) -> None:
    try:
        import mlflow
    except ImportError:
        log.warning("mlflow not installed; skipping experiment tracking")
        return
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment("credit-risk")
    with mlflow.start_run():
        params = {k: v for k, v in XGB_PARAMS.items()}
        mlflow.log_params(
            {
                **params,
                "data_source": source,
                "cost_ratio": COST_FALSE_APPROVE,
                "monotone_constraints": monotone,
            }
        )
        mlflow.log_metrics(metrics)
        mlflow.log_dict(fairness, "fairness.json")
        mlflow.log_dict({"bins": calibration}, "calibration.json")
        mlflow.log_dict(report, "report.json")


def save_all(model: CreditRiskModel, report: dict, artefacts: dict, output: Path) -> None:
    model.save(output)
    (output / "report.json").write_text(json.dumps(report, separators=(",", ":")))
    (output / REFERENCE_FILE).write_text(json.dumps(artefacts["reference"]))
    artefacts["holdout"].to_csv(output / HOLDOUT_FILE, index=False)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic", action="store_true", help="train on generated data")
    parser.add_argument("--data", type=Path, default=PROCESSED_DATA)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--challenger", action="store_true", help="save to models/challenger for review"
    )
    parser.add_argument(
        "--unconstrained", action="store_true", help="train without monotonic constraints"
    )
    args = parser.parse_args()
    output = args.output or (MODEL_DIR / "challenger" if args.challenger else MODEL_DIR)

    df, source = (make_synthetic(), "synthetic") if args.synthetic else (load(args.data), "uci")
    log.info("Training on %s: %d applicants", source, len(df))
    model, report, artefacts = train(df, source, monotone=not args.unconstrained)
    save_all(model, report, artefacts, output)
    log.info("Saved model %s to %s", model.metadata.version, output)
    print(
        json.dumps(
            {"metrics": model.metadata.metrics, "fairness": model.metadata.fairness}, indent=2
        )
    )


if __name__ == "__main__":
    main()
