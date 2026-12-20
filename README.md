# Credit Risk Scoring API

![CI](https://github.com/dckennedy301/credit-risk-api/actions/workflows/ci.yml/badge.svg)

**Live demo:** [credit.dckennedy.co.za](https://credit.dckennedy.co.za) · **Model health (monitoring):** [credit.dckennedy.co.za/monitoring.html](https://credit.dckennedy.co.za/monitoring.html) · **Interactive API docs:** `/docs`

Scores a credit applicant from 6 months of account history and returns a **probability of default (PD)**, a **risk grade (A–E)**, an **approve / review / decline decision**, and the **reason codes** behind it. Lenders need all of these: the PD for pricing and provisioning, the decision for automation, and the reasons because a declined customer must be told why.

## Results (held-out test set, 6,000 customers)

| Model | AUC | Gini | KS |
|---|---|---|---|
| Rule: "worst arrears in 6 months" | 0.716 | 0.43 | 0.40 |
| Logistic regression (traditional scorecard) | 0.758 | 0.52 | 0.42 |
| **XGBoost with monotonic constraints (this API)** | **0.788** | **0.58** | **0.44** |

Gini and KS are the standard measures of how well a credit score separates defaulters from good payers. Probabilities are well calibrated (Brier score 0.132; see the calibration chart below).

**Business impact.** The approve/decline cut-off is chosen on a separate validation set to minimise expected cost, assuming approving a customer who defaults costs **5×** as much as declining a good customer (an assumption, set in `config.py`). At the chosen cut-off (PD 0.16):

| | Approve everyone | This model |
|---|---|---|
| Approval rate | 100% | 54% |
| Default rate among approved | 22.1% | **9.3%** |
| Expected cost per applicant | 1.11 | **0.54** (−51%) |

The cost ratio drives the approval rate: a lender with higher margins would use a lower ratio, approve more customers and accept more defaults.

### Charts

All four come from the training run behind the live model (`models/report.json`, regenerated with `make charts`). The demo page draws the same charts interactively.

| | |
|---|---|
| ![Training curve: validation AUC levels off and training keeps the best 145 trees](docs/img/training-curve.png) | ![ROC curves: XGBoost 0.79, logistic regression 0.76, rule 0.72](docs/img/roc.png) |
| ![Calibration: predicted and actual default rates line up across risk tenths](docs/img/calibration.png) | ![Expected cost by cut-off: lowest near 16%, half the cost of approving everyone](docs/img/cutoff.png) |

**Why AUC, not accuracy:** only 22% of customers default, so approving everyone is already 78% "accurate" while catching no defaulters. AUC measures how well the model ranks risky customers above safe ones, which is how credit scorecards are judged.

## Fairness

Sex, marital status and age are **excluded from the model** (South Africa's National Credit Act and Constitution prohibit unfair discrimination on these grounds). They are used only to audit outcomes on the test set:

| Group | Approval rate | Default rate if approved | AUC |
|---|---|---|---|
| Female | 55.3% | 8.5% | 0.79 |
| Male | 52.9% | 10.5% | 0.78 |
| Age < 30 | 50.8% | 8.9% | 0.79 |
| Age 30–44 | 58.5% | 8.9% | 0.79 |
| Age 45+ | 49.6% | 11.0% | 0.78 |

Approval-rate ratios are 0.96 (sex) and 0.85 (age), both above the common 0.8 "four-fifths" warning level. The model ranks risk equally well in every group (AUC 0.78–0.79). The 45+ group has the highest default rate among approved customers, which means it is not being treated more harshly; this is worth monitoring.

## Findings from the data

- **"Paid in full" customers default more than "minimum payment" customers** (16.8% vs 12.8% by latest status). This is counter-intuitive and likely a quirk of how repayment status was recorded in the source data. The first model learned it: for 79% of test applicants, one more month paid in full *raised* their score. The live model is trained with monotonic constraints so that arrears can only raise risk and payments can only lower it (see [Model review](#model-review-champion-vs-challenger)).
- **The base default rate is 22%**, far above typical card portfolios. The data comes from Taiwan in 2005, during a credit-card debt crisis, so absolute PDs will not transfer to another market without recalibration.
- **Recent arrears dominate**: months overdue on the latest statement is by far the strongest reason code.

## Monitoring

A model is built on one population and used on the next, so the API logs every score and a daily job measures drift. The [Model health page](https://credit.dckennedy.co.za/monitoring.html) shows it.

- **Score log:** every `/score` call is written to SQLite (on a Docker volume): the account figures the model sees, the score, the decision and the model version. No IP addresses or personal data.
- **Daily applications:** a demo gets too few visitors to monitor, so a scheduled job (`simulate.py`, its own container) scores about 200 applicants a day, drawn from the 6,000 held-out test customers. Their mix follows a planned 120-day economic cycle (stable, then rising arrears and credit use, then recovery). Customers are re-weighted, never edited, so every simulated applicant is a real record. Visitor scores are logged too but kept out of the drift numbers.
- **Population stability index (PSI):** for the score and all 13 features, on a rolling 7-day window against the validation sample the model was signed off on. Bins are fixed from the reference sample. Thresholds follow industry convention: below 0.10 stable, 0.10–0.25 investigate, above 0.25 significant shift.
- **Dashboard:** status with a plain-language suggested action, PSI over 90 days, approval rate and average risk against the reference, a drift table by feature with reference-vs-this-week distributions, and the latest model review. `GET /monitoring.json` serves the data; the static site falls back to a saved snapshot when the server is offline.

At peak stress the simulation pushes score PSI to about 0.4, driven by arrears and credit-utilisation features, while unrelated inputs (education) stay stable: the pattern a real downturn would produce.

## Model review: champion vs challenger

A new model goes live only if it beats or matches the current one on the same unseen customers. `make challenger` trains one, `make review` compares, `make promote` makes it live (the old model is archived with everything needed to roll back).

The first review (2026-12-19) tested monotonic constraints against the original model:

| | Original model | Constrained model (promoted) |
|---|---|---|
| Test AUC | 0.790 | 0.788 |
| Brier score | 0.1313 | 0.1316 |
| Expected cost per applicant | 0.546 | **0.537** |
| Approval rate / default rate if approved | 47.3% / 8.5% | 54.4% / 9.3% |
| Fairness ratio, sex / age | 0.92 / 0.82 | **0.96 / 0.85** |
| Applicants whose risk rises if they pay more | 79.0% | **0.0%** |

Checks: AUC drop ≤ 0.005, Brier rise ≤ 0.002, cost rise ≤ 2%, fairness ratios ≥ 0.8, and no applicant's risk may rise when they pay more. All passed, so the constrained model was promoted: it gives up 0.002 AUC to remove a behaviour no lender could defend, and lowers expected cost.

While building this I also found that the saved model kept the 50 trees trained after early stopping's best round, so the API served slightly different scores (AUC 0.791) from the ones reported. The saved model now holds exactly the early-stopped trees, and a test checks it.

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/` | Demo UI |
| GET | `/health` | Liveness and model-loaded check |
| GET | `/model-info` | Model version, cut-off, metrics, fairness audit |
| POST | `/score` | Score one applicant |
| GET | `/monitoring.json` | Drift (PSI), approval rate, latest model review |

```bash
curl -X POST "$URL/score" -H 'Content-Type: application/json' -d '{
  "limit_bal": 50000, "education": 2,
  "pay_status":   [2, 2, 0, 0, 0, 0],
  "bill_amounts": [48000, 47000, 45000, 30000, 28000, 26000],
  "payments":     [0, 1000, 1500, 1200, 1000, 1000]
}'
```

```json
{
  "probability_of_default": 0.6428,
  "grade": "E",
  "decision": "decline",
  "reasons": [
    {"feature": "months_overdue_recent", "description": "Months overdue on the latest statement", "value": 2.0, "impact": 1.22},
    {"feature": "max_months_overdue", "description": "Worst arrears in the last 6 months", "value": 2.0, "impact": 0.404},
    {"feature": "repayment_ratio_avg", "description": "Total payments as a share of total bills", "value": 0.025, "impact": 0.122}
  ],
  "model_version": "20261219-073319"
}
```

Reason codes are SHAP values from XGBoost's built-in TreeSHAP: the factors that pushed this applicant's risk up the most.

## Architecture

```mermaid
flowchart LR
    A[UCI dataset<br/>make data] --> B[Clean + validate]
    B --> C[13 engineered features<br/>arrears, utilisation, repayment ratios]
    C --> D[Train/valid/test split<br/>baselines vs XGBoost]
    D --> E[Cost-based cut-off<br/>fairness audit · calibration]
    E --> F[MLflow tracking]
    E --> G[models/model.json + metadata.json]
    G --> H[FastAPI /score<br/>PD · grade · decision · reasons]
    H --> I[Docker image]
    I --> J[CI: lint → test → train on real data → build → smoke test]
    H --> K[(Score log)]
    L[Daily scoring job] --> K
    K --> M[PSI drift monitoring<br/>Model health page]
    N[Challenger] --> O[Champion vs challenger review]
    O -->|passes every check| G
```

Training and the API share one feature function, so features are computed identically in both. The API image contains no training libraries (no scikit-learn or MLflow).

## Run it

```bash
make install          # uv sync + pre-commit hooks
make data             # download the UCI dataset
make train            # train, evaluate, save model, log to MLflow
make serve            # http://localhost:8000/docs
make test             # 37 tests with coverage
make mlflow           # experiment tracking UI on :5000
make docker-build docker-run
make up               # run the API in Docker on this machine, see DEPLOY.md
make site             # static demo + Model health pages for credit.dckennedy.co.za
make challenger review promote   # champion/challenger cycle
make simulate         # fill a local monitoring database
```

## Production-readiness checklist

| Area | Status |
|---|---|
| Baselines, held-out test set, calibration | ✅ |
| Explainability (reason codes) | ✅ |
| Fairness audit on protected attributes | ✅ |
| Experiment tracking | MLflow ✅ |
| Tests, lint, pre-commit, CI | ✅ |
| Containerised API | ✅ |
| Monitoring (population stability index, drift) | ✅ |
| Monotonic constraints on payment features | ✅ |
| Champion/challenger review with rollback | ✅ |
| Back-testing on matured outcomes | ⬜ next |

## Data & licence

Yeh, I-C. (2009). *Default of Credit Card Clients* [Dataset]. UCI Machine Learning Repository. [doi:10.24432/C55S3H](https://doi.org/10.24432/C55S3H). CC BY 4.0. Column names converted to snake_case and undocumented category codes grouped as "other".
