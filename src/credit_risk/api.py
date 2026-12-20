"""FastAPI service that scores credit applicants.

Run locally:  uvicorn credit_risk.api:app --reload
Docs:         http://localhost:8000/docs

The demo page can also be hosted elsewhere (credit.dckennedy.co.za) and call this API
across origins: ALLOWED_ORIGINS lists the sites that may do that.
"""

import json
import logging
import os
import threading
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from credit_risk import __version__
from credit_risk.config import BILL_AMT, MODEL_DIR, MONTHS, PAY_AMT, PAY_STATUS
from credit_risk.model import CreditRiskModel, grade
from credit_risk.monitoring import (
    DashboardCache,
    ScoreLog,
    build_dashboard,
    load_reference,
    score_log_from_env,
)

log = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).parent / "static"
state: dict[str, CreditRiskModel] = {}
# Score log for monitoring: on when MONITORING_DB is set (Docker), off otherwise.
score_log: ScoreLog | None = score_log_from_env()
dashboard_cache = DashboardCache(ttl_seconds=300)
_load_lock = threading.Lock()


def load_model() -> CreditRiskModel:
    """Load once, on startup or on first request. WSGI hosts such as cPanel/Passenger
    have no startup event, so the model must also be loadable lazily."""
    with _load_lock:
        if "model" not in state:
            state["model"] = CreditRiskModel.load(MODEL_DIR)
    return state["model"]


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_model()
    yield
    state.clear()


app = FastAPI(
    title="Credit Risk Scoring API",
    description="Probability of default, risk grade, decision and reason codes for a "
    "credit applicant, from 6 months of account history.",
    version=__version__,
    lifespan=lifespan,
)

ALLOWED_ORIGINS = [
    o.strip()
    for o in os.environ.get("ALLOWED_ORIGINS", "https://credit.dckennedy.co.za").split(",")
    if o.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

# Simple per-client limit on /score: the API is public and runs on a home PC.
SCORE_LIMIT_PER_MINUTE = int(os.environ.get("SCORE_LIMIT_PER_MINUTE", "60"))
_recent_requests: dict[str, deque] = defaultdict(deque)
_rate_lock = threading.Lock()


def client_ip(request: Request) -> str:
    # Behind a proxy (Tailscale Funnel), the caller's address is in X-Forwarded-For.
    forwarded = request.headers.get("x-forwarded-for", "")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def check_rate_limit(request: Request) -> None:
    now = time.monotonic()
    with _rate_lock:
        times = _recent_requests[client_ip(request)]
        while times and now - times[0] > 60:
            times.popleft()
        if len(times) >= SCORE_LIMIT_PER_MINUTE:
            raise HTTPException(429, "Too many requests, please wait a minute")
        times.append(now)


SixMonths = Annotated[list[float], Field(min_length=MONTHS, max_length=MONTHS)]


class Applicant(BaseModel):
    limit_bal: float = Field(..., gt=0, description="Credit limit")
    education: int = Field(
        ..., ge=1, le=4, description="1 graduate, 2 university, 3 school, 4 other"
    )
    pay_status: SixMonths = Field(
        ...,
        description="Repayment status per month, most recent first: -2 no spending, "
        "-1 paid in full, 0 minimum paid, 1-9 months overdue",
    )
    bill_amounts: SixMonths = Field(..., description="Statement balance, most recent first")
    payments: SixMonths = Field(..., description="Amount paid, most recent first")

    model_config = {
        "json_schema_extra": {
            "example": {
                "limit_bal": 50000,
                "education": 2,
                "pay_status": [2, 2, 0, 0, 0, 0],
                "bill_amounts": [48000, 47000, 45000, 30000, 28000, 26000],
                "payments": [0, 1000, 1500, 1200, 1000, 1000],
            }
        }
    }


class Reason(BaseModel):
    feature: str
    description: str
    value: float
    impact: float = Field(..., description="Contribution to risk (log-odds, SHAP)")


class ScoreResponse(BaseModel):
    probability_of_default: float
    grade: str = Field(..., description="A (lowest risk) to E (highest)")
    decision: str = Field(..., description="approve, review or decline")
    reasons: list[Reason] = Field(..., description="Top factors that increased the risk")
    model_version: str


def get_model() -> CreditRiskModel:
    try:
        return load_model()
    except FileNotFoundError as exc:
        raise HTTPException(503, "Model not available") from exc


def to_frame(applicant: Applicant) -> pd.DataFrame:
    row = {"limit_bal": applicant.limit_bal, "education": applicant.education}
    row |= dict(zip(PAY_STATUS, applicant.pay_status, strict=True))
    row |= dict(zip(BILL_AMT, applicant.bill_amounts, strict=True))
    row |= dict(zip(PAY_AMT, applicant.payments, strict=True))
    return pd.DataFrame([row])


@app.get("/health")
def health() -> dict:
    try:
        load_model()
    except FileNotFoundError:
        return {"status": "degraded", "model_loaded": False}
    return {"status": "ok", "model_loaded": True}


@app.get("/model-info")
def model_info() -> dict:
    meta = get_model().metadata
    return {
        "version": meta.version,
        "trained_on": meta.trained_on,
        "threshold": meta.threshold,
        "review_band": meta.review_band,
        "metrics": meta.metrics,
        "fairness": meta.fairness,
    }


@app.post("/score", response_model=ScoreResponse)
def score(applicant: Applicant, request: Request) -> ScoreResponse:
    check_rate_limit(request)
    model = get_model()
    frame = to_frame(applicant)
    pd_value = float(model.predict_pd(frame)[0])
    decision = model.decision(pd_value)
    if score_log is not None:
        try:
            score_log.append(frame, [pd_value], [decision], "demo", model.metadata.version)
        except Exception:  # monitoring must never break scoring
            log.exception("Could not log score")
    return ScoreResponse(
        probability_of_default=round(pd_value, 4),
        grade=grade(pd_value),
        decision=decision,
        reasons=model.reason_codes(frame)[0],
        model_version=model.metadata.version,
    )


@app.get("/report.json", include_in_schema=False)
def report() -> FileResponse:
    """Chart data from the training run (training curve, ROC, calibration, cut-off)."""
    path = Path(MODEL_DIR) / "report.json"
    if not path.exists():
        raise HTTPException(404, "No training report")
    return FileResponse(path, media_type="application/json")


@app.get("/monitoring.json", include_in_schema=False)
def monitoring() -> dict:
    """Data for the Model health page: drift (PSI), approval rate, latest model review."""
    model = get_model()
    reference = load_reference(MODEL_DIR)
    if score_log is None or reference is None:
        raise HTTPException(404, "Monitoring is not enabled on this server")

    def compute() -> dict:
        review_path = Path(MODEL_DIR) / "review.json"
        review = json.loads(review_path.read_text()) if review_path.exists() else None
        meta = {
            "version": model.metadata.version,
            "threshold": model.metadata.threshold,
            "metrics": model.metadata.metrics,
        }
        return build_dashboard(score_log, reference, meta, challenger=review)

    return dashboard_cache.get(compute)


# The demo UI, served from "/". Mounted last so API routes take precedence.
app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="ui")
