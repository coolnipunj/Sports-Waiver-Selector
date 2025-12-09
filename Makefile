.PHONY: help setup install clean test lint format run-api run-mlflow run-frontend docker-up docker-down ingest train

help: ## Show this help message
	@echo 'Usage: make [target]'
	@echo ''
	@echo 'Available targets:'
	@awk 'BEGIN {FS = ":.*?## "} /^[a-zA-Z_-]+:.*?## / {printf "  %-20s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

setup: ## Run initial setup
	./setup.sh

install: ## Install Python dependencies
	uv pip install -e ".[dev]"

clean: ## Clean up generated files
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	find . -type f -name "*.pyo" -delete
	find . -type d -name "*.egg-info" -exec rm -rf {} +
	rm -rf .pytest_cache
	rm -rf htmlcov
	rm -rf .coverage

test: ## Run tests
	pytest tests/ -v

test-cov: ## Run tests with coverage
	pytest tests/ --cov=. --cov-report=html --cov-report=term

lint: ## Lint code
	ruff check .
	mypy services/ pipelines/ --ignore-missing-imports

format: ## Format code
	ruff check --fix .
	black .

# Development servers
run-api: ## Start API server
	uvicorn services.api.main:app --reload --port 8000

run-mlflow: ## Start MLflow tracking server
	mlflow server --host 0.0.0.0 --port 5000

run-frontend: ## Start frontend dev server
	cd web && npm run dev

# Docker
docker-up: ## Start all services with Docker Compose
	docker-compose up -d

docker-down: ## Stop all services
	docker-compose down

docker-logs: ## View docker logs
	docker-compose logs -f

docker-rebuild: ## Rebuild and restart containers
	docker-compose down
	docker-compose build --no-cache
	docker-compose up -d

# Data & Training
ingest: ## Ingest NFL data
	python -m pipelines.etl.ingest --seasons 2024

validate: ## Validate data quality
	python -m pipelines.etl.validate

features: ## Build features
	python -m pipelines.etl.feature_engineering

train-lightgbm: ## Train LightGBM model
	python -m pipelines.train.train --model lightgbm

train-xgboost: ## Train XGBoost model
	python -m pipelines.train.train --model xgboost

train-optimize: ## Train with hyperparameter optimization
	python -m pipelines.train.train --model lightgbm --optimize --n-trials 50

# Full pipeline
pipeline: ingest validate features train-lightgbm ## Run full ETL + training pipeline

# Database
db-init: ## Initialize database
	python -c "from services.api.database import init_db; init_db()"

db-migrate: ## Run database migrations
	alembic upgrade head

# Monitoring
drift-check: ## Run drift detection
	python -m monitoring.drift_detection

# Deployment
deploy-cloudrun: ## Deploy to Cloud Run (requires gcloud setup)
	gcloud builds submit --tag gcr.io/$(GCP_PROJECT)/waiver-api:latest
	gcloud run deploy waiver-api --image gcr.io/$(GCP_PROJECT)/waiver-api:latest --region us-central1

deploy-frontend: ## Deploy frontend to Vercel
	cd web && vercel deploy --prod
