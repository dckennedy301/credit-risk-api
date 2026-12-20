from credit_risk.model import CreditRiskModel, grade
from credit_risk.train import choose_threshold, ks_statistic


def test_model_beats_rule_baseline(model):
    m = model.metadata.metrics
    assert m["xgb_auc"] > 0.6
    assert m["xgb_auc"] >= m["rule_auc"]


def test_model_saves_money_vs_approving_everyone(model):
    m = model.metadata.metrics
    assert m["expected_cost_model"] < m["expected_cost_approve_all"]


def test_fairness_report_has_groups(model):
    f = model.metadata.fairness
    assert set(f["sex_group"]["groups"]) == {"male", "female"}
    assert 0 < f["age_group"]["approval_rate_ratio"] <= 1


def test_round_trip(model, model_dir, applicants):
    loaded = CreditRiskModel.load(model_dir)
    sample = applicants.head(20)
    assert (abs(loaded.predict_pd(sample) - model.predict_pd(sample)) < 1e-6).all()


def test_reason_codes_only_risk_increasing(model, applicants):
    for reasons in model.reason_codes(applicants.head(50)):
        assert len(reasons) <= 3
        assert all(r["impact"] > 0 for r in reasons)


def test_grades_cover_range():
    assert grade(0.01) == "A"
    assert grade(0.25) == "D"
    assert grade(0.99) == "E"


def test_ks_perfect_and_threshold_choice():
    assert ks_statistic([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert 0.05 <= choose_threshold([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) <= 0.8


def test_report_has_chart_data(report, model):
    training = report["training"]
    assert len(training["valid_auc"]) == len(training["rounds"]) >= training["best_round"]
    assert set(report["roc"]) == {"xgboost", "logistic_regression", "rule"}
    assert report["roc"]["xgboost"]["auc"] == model.metadata.metrics["xgb_auc"]
    assert report["roc"]["xgboost"]["points"][0] == [0.0, 0.0]
    assert report["roc"]["xgboost"]["points"][-1] == [1.0, 1.0]
    assert len(report["calibration"]) == 10
    cutoff = report["cutoff"]
    assert cutoff["chosen"] in cutoff["thresholds"]
    assert len(cutoff["cost_test"]) == len(cutoff["thresholds"])


def test_served_model_matches_reported_metrics(model, trained, applicants):
    """The saved booster must hold exactly the early-stopped trees."""
    best_round = trained[1]["training"]["best_round"]
    assert model.booster.num_boosted_rounds() == best_round
