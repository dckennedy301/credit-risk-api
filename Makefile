.PHONY: site up down logs charts challenger review promote simulate install lint format test data train train-synthetic serve mlflow docker-build docker-run check

install:            ## Install all dependencies (runtime + training + dev) and git hooks
	uv sync --extra train --extra server
	uv run pre-commit install

lint:               ## Check code style
	uv run ruff check .
	uv run ruff format --check .

format:             ## Auto-fix code style
	uv run ruff check --fix .
	uv run ruff format .

test:               ## Run tests with coverage
	uv run pytest --cov=credit_risk --cov-report=term-missing

data:               ## Download the UCI dataset and write data/processed/credit.csv
	uv run python -m credit_risk.data

train:              ## Train on the real dataset
	uv run python -m credit_risk.train

charts:             ## Redraw the README chart images from models/report.json
	uv run python -m credit_risk.charts

challenger:         ## Train a challenger into models/challenger (add ARGS=--unconstrained to compare)
	uv run python -m credit_risk.train --challenger $(ARGS)

review:             ## Compare the challenger with the live model (writes models/review.json)
	uv run python -m credit_risk.compare

promote:            ## Make the challenger live if it passed every check (old model archived)
	uv run python -m credit_risk.compare --promote

simulate:           ## Fill a local monitoring database with simulated applications
	MONITORING_DB=monitoring.db uv run python -m credit_risk.simulate

train-synthetic:    ## Train on generated data (smoke tests)
	uv run python -m credit_risk.train --synthetic

serve:              ## Run the API locally with auto-reload
	uv run uvicorn credit_risk.api:app --reload

mlflow:             ## Open the MLflow experiment tracking UI on :5000
	uv run mlflow ui --backend-store-uri sqlite:///mlflow.db

docker-build:       ## Build the API image (needs a trained model in models/)
	docker build -t credit-risk-api .

docker-run:         ## Run the API image on :8000
	docker run --rm -p 8000:8000 credit-risk-api

check: lint test    ## Everything CI runs before building

up:                 ## Run the API on this PC in Docker (restarts on reboot), on 127.0.0.1:8000
	docker compose up -d --build

down:               ## Stop the API container
	docker compose down

logs:               ## Follow the API container's logs
	docker compose logs -f

# Public URL of the API (Tailscale Funnel on this PC). Override: make site API_URL=https://...
API_URL ?= https://srv-diag.tailfab441.ts.net/
SITE_TAR = credit-risk-site-$(shell date +%F).tar.gz

# The Model health page's offline fallback: a snapshot of the running API's monitoring data.
LOCAL_API ?= http://127.0.0.1:8000

site:               ## Build the static demo + Model health pages for credit.dckennedy.co.za (Elitehost) as a .tar.gz
	rm -rf dist/site && mkdir -p dist/site
	for page in index.html monitoring.html; do \
		sed 's#<meta name="api-base" content="" />#<meta name="api-base" content="$(API_URL)" />#' \
			src/credit_risk/static/$$page > dist/site/$$page && \
		grep -q 'content="$(API_URL)"' dist/site/$$page || exit 1; \
	done
	cp src/credit_risk/static/favicon.ico src/credit_risk/static/logo.png \
		src/credit_risk/static/base.css src/credit_risk/static/charts.js models/report.json dist/site/
	curl -sf $(LOCAL_API)/monitoring.json -o dist/site/monitoring-snapshot.json \
		|| echo "warning: API not reachable at $(LOCAL_API); no monitoring snapshot included"
	cp deploy/htaccess dist/site/.htaccess
	tar -czf dist/$(SITE_TAR) -C dist/site .
	@echo "Built dist/$(SITE_TAR) (API: $(API_URL))"
