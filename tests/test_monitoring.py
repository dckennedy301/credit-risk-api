import json
import shutil
from datetime import UTC, datetime

import numpy as np
import pytest
from fastapi.testclient import TestClient

from credit_risk import api, compare, simulate
from credit_risk.monitoring import (
    HISTORY_DAYS,
    ScoreLog,
    bin_edges,
    build_dashboard,
    load_reference,
    proportions,
    psi,
    status,
)

NOW = datetime(2026, 12, 19, 12, 0, tzinfo=UTC)


def test_psi_is_zero_for_same_distribution_and_grows_with_shift():
    rng = np.random.default_rng(0)
    ref = rng.normal(size=20_000)
    edges = bin_edges(ref)
    expected = proportions(ref, edges)
    same = psi(expected, proportions(rng.normal(size=20_000), edges))
    shifted = psi(expected, proportions(rng.normal(0.5, 1, size=20_000), edges))
    assert same < 0.01
    assert shifted > 0.2


def test_discrete_features_get_one_bin_per_value():
    edges = bin_edges(np.array([0, 0, 1, 1, 2, 3, 3]))
    assert edges == [0.5, 1.5, 2.5]


def test_status_thresholds():
    assert status(0.05) == "green"
    assert status(0.1) == "amber"
    assert status(0.3) == "red"
    assert status(None) == "insufficient"


def test_stress_cycle():
    assert simulate.stress(0) == 0
    assert simulate.stress(80) == 1
    assert 0 < simulate.stress(65) < 1
    assert simulate.stress(simulate.CYCLE_DAYS) == 0


@pytest.fixture
def filled_log(model_dir, tmp_path):
    log = ScoreLog(tmp_path / "monitoring.db")
    simulate.run_once(model_dir, log, now=NOW)
    return log


def test_simulation_fills_history_once(filled_log, model_dir):
    days = filled_log.days_logged("simulated")
    assert len(days) == HISTORY_DAYS
    assert simulate.run_once(model_dir, filled_log, now=NOW) == 0  # nothing missing


def test_dashboard_catches_the_stress_period(filled_log, model_dir):
    meta = json.loads((model_dir / "metadata.json").read_text())
    board = build_dashboard(filled_log, load_reference(model_dir), meta, today=NOW.date())
    assert len(board["daily"]) == HISTORY_DAYS
    stable = [d["score_psi"] for d in board["daily"][10:40] if d["score_psi"] is not None]
    assert max(stable) < 0.1
    # On the last day the simulated book is at peak stress (day 89 of the cycle).
    assert board["daily"][-1]["score_psi"] > max(stable)
    assert board["variables"][0]["name"] == "score"
    assert {v["status"] for v in board["variables"]} <= {"green", "amber", "red"}


def test_demo_scores_are_logged_and_dashboard_served(model_dir, tmp_path, monkeypatch):
    log = ScoreLog(tmp_path / "monitoring.db")
    simulate.run_once(model_dir, log, now=datetime.now(UTC))
    monkeypatch.setattr(api, "MODEL_DIR", model_dir)
    monkeypatch.setattr(api, "score_log", log)
    monkeypatch.setattr(api, "dashboard_cache", api.DashboardCache(ttl_seconds=0))
    applicant = {
        "limit_bal": 50000,
        "education": 2,
        "pay_status": [0] * 6,
        "bill_amounts": [1000] * 6,
        "payments": [1000] * 6,
    }
    with TestClient(api.app) as client:
        assert client.post("/score", json=applicant).status_code == 200
        board = client.get("/monitoring.json").json()
    assert board["totals"]["demo"] == 1
    assert board["daily"][-1]["demo_n"] == 1
    assert board["variables"], "a week of simulated data gives a PSI for every variable"


def test_monitoring_endpoint_off_without_score_log(model_dir, monkeypatch):
    monkeypatch.setattr(api, "MODEL_DIR", model_dir)
    monkeypatch.setattr(api, "score_log", None)
    with TestClient(api.app) as client:
        assert client.get("/monitoring.json").status_code == 404


def test_live_model_never_raises_risk_for_paying_more(challenger_dir, model_dir):
    result = compare.review(model_dir, challenger_dir)
    assert max(result["champion"]["risk_rises_when_paying_more"].values()) == 0
    assert len(result["checks"]) == 5
    # An unconstrained challenger cannot pass the behaviour check unless it happens
    # to have learned no perverse effects at all.
    behaviour = result["checks"][-1]["passed"]
    assert behaviour == (max(result["challenger"]["risk_rises_when_paying_more"].values()) == 0)


def test_promote_archives_the_champion(challenger_dir, model_dir, tmp_path):
    champ = tmp_path / "models"
    shutil.copytree(model_dir, champ, ignore=shutil.ignore_patterns("challenger"))
    old = json.loads((champ / "metadata.json").read_text())["version"]
    result = compare.review(champ, challenger_dir)
    archive = compare.promote(champ, challenger_dir, result)
    new = json.loads((champ / "metadata.json").read_text())["version"]
    assert archive.name == old and (archive / "model.json").exists()
    assert new == json.loads((challenger_dir / "metadata.json").read_text())["version"]
    assert json.loads((champ / "review.json").read_text())["promoted"] is True


def test_reference_approval_rate_matches_log_definition(model_dir):
    ref = load_reference(model_dir)
    assert 0 < ref["approval_rate"] < 1


def test_bin_labels_are_readable():
    from credit_risk.monitoring import bin_labels

    counts = np.array([0, 0, 1, 2, 2, 5])
    assert bin_labels(counts, bin_edges(counts)) == ["0", "1", "2", "5+"]
    money = np.linspace(10_000, 500_000, 1000)
    labels = bin_labels(money, bin_edges(money))
    assert labels[0].startswith("< ") and labels[0].endswith("k")


def test_model_health_page_is_served(model_dir, monkeypatch):
    monkeypatch.setattr(api, "MODEL_DIR", model_dir)
    with TestClient(api.app) as client:
        page = client.get("/monitoring.html")
        assert page.status_code == 200
        assert "Is the model still fit for purpose?" in page.text
        assert client.get("/charts.js").status_code == 200
        assert client.get("/base.css").status_code == 200
