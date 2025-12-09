# 🏈 Sports Waiver-Wire ML Recommender

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-green.svg)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/React-18.0+-blue.svg)](https://reactjs.org/)
[![MLflow](https://img.shields.io/badge/MLflow-2.0+-orange.svg)](https://mlflow.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

> **Production-grade fantasy football waiver-wire recommender** with gradient-boosted ranking, explainability, and drift monitoring.

🚀 **Live Demo:** [API Docs](http://localhost:8000/docs) | [Frontend](http://localhost:5173) | [MLflow](http://localhost:5000)

## 🎯 Problem & Impact

**Problem:** Weekly waiver wire decisions waste hours and often miss optimal pickups.

**Solution:** ML-powered ranking system (LightGBM/XGBoost) with time-series features and LLM-powered explanations.

**Impact Goals:**
- **+8-12% hit rate** improvement vs baseline heuristics
- **30 min/week saved** per user on waiver research
- **Measurable win-probability lift** through logged recommendations vs actual performance

## 🏗️ Architecture

```
┌─────────────┐     ┌──────────────┐     ┌─────────────┐
│  NFL Data   │────▶│  ETL + GE    │────▶│   Feast     │
│  nfl_data_py│     │  Validation  │     │Feature Store│
└─────────────┘     └──────────────┘     └──────┬──────┘
                                                  │
                    ┌─────────────────────────────┘
                    ▼
         ┌──────────────────────┐
         │  Train Pipeline      │
         │  • LightGBM/XGBoost  │
         │  • Optuna tuning     │
         │  • SHAP explainer    │
         │  • MLflow tracking   │
         └──────────┬───────────┘
                    │
                    ▼
         ┌──────────────────────┐       ┌─────────────┐
         │   FastAPI Service    │◀─────▶│    Redis    │
         │  /rank  /explain     │       │   Cache     │
         │  /health /metrics    │       └─────────────┘
         └──────────┬───────────┘
                    │
         ┌──────────┴───────────┐
         ▼                      ▼
┌─────────────────┐    ┌─────────────────┐
│  React + Vite   │    │  Monitoring     │
│  Vercel         │    │  Prometheus     │
└─────────────────┘    │  Grafana        │
                       │  Evidently      │
                       └─────────────────┘
```

## 🚀 Quick Start

### Prerequisites
- Python 3.11+
- PostgreSQL (or SQLite for MVP)
- Redis
- Node.js 18+ (for frontend)

### Backend Setup

```bash
# Install uv (fast package manager)
curl -LsSf https://astral.sh/uv/install.sh | sh

# Create virtual environment
uv venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
uv pip install -e ".[dev]"

# Set up pre-commit hooks
pre-commit install

# Copy environment file
cp .env.example .env
# Edit .env with your configuration

# Run database migrations
alembic upgrade head

# Start MLflow tracking server
mlflow server --host 0.0.0.0 --port 5000 &

# Start Redis
redis-server &
```

### Run ETL Pipeline

```bash
# Ingest NFL data
python -m pipelines.etl.ingest --season 2024

# Run data quality checks
python -m pipelines.etl.validate

# Materialize features to Feast
python -m pipelines.features.materialize
```

### Train Model

```bash
# Train with hyperparameter tuning
python -m pipelines.train.train --optimize --n-trials 50

# Run backtest
python -m pipelines.backtest.run --weeks 1-18
```

### Start API Server

```bash
# Development
uvicorn services.api.main:app --reload --port 8000

# Production
gunicorn services.api.main:app -w 4 -k uvicorn.workers.UvicornWorker
```

### Frontend Setup

```bash
cd web
npm install
npm run dev  # Development server on http://localhost:5173
```

## 📊 Monitoring & Observability

### Metrics Dashboard
- **Model performance:** Top-N hit rate, NDCG@K, MAP@K
- **API health:** p95 latency, error rate, QPS
- **Data drift:** PSI per feature, distribution shifts
- **Business KPIs:** User time saved, win-prob lift

### Drift Detection
Weekly automated checks for:
- Feature distribution drift (PSI)
- Target variable drift
- Prediction distribution shift
- Feature importance changes

## 🧪 Testing

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=. --cov-report=html

# Benchmark inference latency
pytest tests/benchmark/ --benchmark-only
```

## 🚢 Deployment

### Docker Build

```bash
# Build API image
docker build -f infra/docker/Dockerfile.api -t waiver-api:latest .

# Build worker image
docker build -f infra/docker/Dockerfile.worker -t waiver-worker:latest .

# Run with docker-compose
docker-compose up -d
```

### Cloud Run (GCP)

```bash
# Deploy API
gcloud run deploy waiver-api \
  --image gcr.io/PROJECT/waiver-api:latest \
  --platform managed \
  --region us-central1 \
  --allow-unauthenticated

# Set up scheduled ETL job
gcloud scheduler jobs create http etl-weekly \
  --schedule="0 2 * * 2" \
  --uri="https://waiver-api-xxx.run.app/trigger-etl" \
  --http-method=POST
```

## 📈 Model Registry & Blue/Green Deployment

Models are versioned and promoted through MLflow:

1. **Train** → Log to MLflow with metrics
2. **Validate** → Backtest on holdout weeks
3. **Stage** → Promote to "Staging" in registry
4. **A/B Test** → Shadow mode comparison
5. **Promote** → Move to "Production" tag
6. **Rollback** → One-click revert if needed

## 🔍 Data Contracts

Great Expectations enforces:
- Schema validation (column types, required fields)
- Range checks (fantasy points, snap counts)
- Null constraints
- Referential integrity
- Statistical properties (mean, std bounds)

## 📝 Project Structure

```
waiver-recommender/
├─ services/
│  ├─ api/               # FastAPI app (rank, explain, health)
│  └─ worker/            # RQ async workers for bulk jobs
├─ pipelines/
│  ├─ etl/               # Ingest, clean, GE validation
│  ├─ features/          # Feast feature definitions
│  ├─ train/             # Training with Optuna + MLflow
│  └─ backtest/          # Weekly backtest & metrics
├─ infra/
│  ├─ docker/            # Dockerfiles
│  └─ github-actions/    # CI/CD workflows
├─ web/                  # React + Vite UI
├─ monitoring/           # Prometheus, Grafana configs
├─ tests/                # Unit, integration, benchmark
└─ README.md
```

## 🎯 Success Metrics

Track weekly via `recommendation_events` table:

```sql
-- Top-N Hit Rate (did recommended player score top-N in actual points?)
SELECT 
  model_version,
  week,
  AVG(CASE WHEN rank <= 10 AND actual_rank <= 10 THEN 1 ELSE 0 END) as hit_rate_top10
FROM recommendation_events
GROUP BY model_version, week;

-- Time saved estimate
SELECT 
  user_id,
  COUNT(*) * 30 as minutes_saved_per_week  -- 30 min baseline research
FROM recommendation_events
WHERE clicked_at IS NOT NULL;
```

## 🤝 Contributing

1. Create feature branch: `git checkout -b feature/amazing-feature`
2. Make changes and test: `pytest`
3. Commit with pre-commit hooks: `git commit -m "Add feature"`
4. Push and open PR: `git push origin feature/amazing-feature`

## 📄 License

MIT

## 🔗 Links

- [MLflow Tracking](http://localhost:5000)
- [Grafana Dashboard](http://localhost:3000)
- [API Docs](http://localhost:8000/docs)
- [Frontend](http://localhost:5173)
