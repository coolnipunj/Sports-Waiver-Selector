# Sports Waiver-Wire Recommender - Implementation Guide

## Quick Start (15 minutes to running system)

### 1. Initial Setup

```bash
# Clone and enter directory
cd "Sports Waiver-Wire"

# Run setup script
chmod +x setup.sh
./setup.sh

# Or manual setup
uv venv && source .venv/bin/activate
uv pip install -e ".[dev]"
```

### 2. Start Services (Docker - Easiest)

```bash
docker-compose up -d
```

This starts:
- PostgreSQL (port 5432)
- Redis (port 6379)
- MLflow (port 5000)
- API (port 8000)
- Worker
- Prometheus (port 9090)
- Grafana (port 3000)

### 3. Start Services (Local Development)

Terminal 1 - Backend:
```bash
source .venv/bin/activate
uvicorn services.api.main:app --reload --port 8000
```

Terminal 2 - MLflow:
```bash
mlflow server --host 0.0.0.0 --port 5000
```

Terminal 3 - Redis:
```bash
redis-server
```

Terminal 4 - Frontend:
```bash
cd web
npm install
npm run dev
```

## Complete Workflow

### Phase 1: Data Ingestion

```bash
# Ingest NFL data for 2024 season
python -m pipelines.etl.ingest --seasons 2024

# Validate data quality
python -m pipelines.etl.validate --data-path ./data/raw/weekly_stats.csv

# Build features
python -m pipelines.etl.feature_engineering
```

### Phase 2: Model Training

```bash
# Train LightGBM with hyperparameter optimization
python -m pipelines.train.train \
    --model lightgbm \
    --optimize \
    --n-trials 50

# Train XGBoost (alternative)
python -m pipelines.train.train \
    --model xgboost \
    --optimize \
    --n-trials 30
```

View results in MLflow: http://localhost:5000

### Phase 3: Model Registry & Promotion

```python
# In Python or Jupyter notebook
import mlflow

mlflow.set_tracking_uri("http://localhost:5000")

# Register model
client = mlflow.tracking.MlflowClient()
run_id = "YOUR_RUN_ID"  # From training output

model_uri = f"runs:/{run_id}/model"
model_details = mlflow.register_model(
    model_uri=model_uri,
    name="waiver-recommender"
)

# Promote to production
client.transition_model_version_stage(
    name="waiver-recommender",
    version=model_details.version,
    stage="Production"
)
```

### Phase 4: API Testing

```bash
# Health check
curl http://localhost:8000/health

# Get rankings
curl -X POST http://localhost:8000/rank \
  -H "Content-Type: application/json" \
  -d '{
    "user_id": "test_user",
    "week": 13,
    "top_n": 20
  }'

# Get explanation
curl -X POST http://localhost:8000/explain \
  -H "Content-Type: application/json" \
  -d '{
    "user_id": "test_user",
    "week": 13,
    "player_id": "player_001",
    "use_llm": false
  }'

# Metrics
curl http://localhost:8000/metrics
```

### Phase 5: Frontend

Open http://localhost:5173

Features:
- Filter by week, position
- Top-N selection
- Real-time rankings with confidence intervals
- Dark mode UI with Tailwind

## Monitoring & Operations

### Drift Detection

```python
from monitoring.drift_detection import DriftDetector
import pandas as pd

# Load reference (weeks 1-8) and current (weeks 9-12) data
reference_df = pd.read_csv("data/features/features_weeks_1_8.csv")
current_df = pd.read_csv("data/features/features_weeks_9_12.csv")

detector = DriftDetector()
drift_results = detector.check_feature_drift(
    reference_df, 
    current_df,
    feature_cols=feature_cols,
    threshold=0.2
)

# Log to database
from services.api.database import SessionLocal
db = SessionLocal()
detector.log_drift_checks(db, week=12, drift_results=drift_results)
db.close()
```

### Prometheus Metrics

Access: http://localhost:9090

Key queries:
```promql
# Request rate
rate(waiver_api_requests_total[5m])

# p95 latency
histogram_quantile(0.95, rate(waiver_api_latency_seconds_bucket[5m]))

# Error rate
rate(waiver_api_requests_total{status="error"}[5m])
```

### Grafana Dashboards

Access: http://localhost:3000 (admin/admin)

Import dashboard for:
- API performance (QPS, latency, errors)
- Model metrics (hit rate, NDCG, MAE)
- Data drift alerts

## Testing

```bash
# Run all tests
pytest

# With coverage
pytest --cov=. --cov-report=html

# Specific test file
pytest tests/test_api.py -v

# Benchmark tests
pytest tests/benchmark/ --benchmark-only
```

## Deployment

### Cloud Run (GCP)

```bash
# Build and push images
gcloud builds submit --tag gcr.io/PROJECT_ID/waiver-api:v1

# Deploy
gcloud run deploy waiver-api \
  --image gcr.io/PROJECT_ID/waiver-api:v1 \
  --platform managed \
  --region us-central1 \
  --set-env-vars DATABASE_URL=$DATABASE_URL \
  --set-env-vars REDIS_URL=$REDIS_URL \
  --set-env-vars MLFLOW_TRACKING_URI=$MLFLOW_URI \
  --allow-unauthenticated
```

### Frontend (Vercel)

```bash
cd web
vercel deploy --prod
```

Set environment variables in Vercel dashboard:
- `VITE_API_URL`: Your Cloud Run URL

## Weekly Operations

### Automated ETL (GitHub Actions)

The `.github/workflows/weekly-etl.yml` runs every Tuesday at 2 AM UTC.

Manual trigger:
```bash
# Via GitHub UI
Actions → Weekly ETL → Run workflow

# Or via API
gh workflow run weekly-etl.yml
```

### Model Retraining

Retrain monthly or when drift detected:

```bash
# Retrain with latest data
python -m pipelines.train.train --model lightgbm --optimize

# Backtest
python -m pipelines.backtest.run --weeks 1-18

# Promote if metrics improve
# (Use MLflow UI or API)
```

## Troubleshooting

### Common Issues

**1. Model not loading**
```bash
# Check MLflow registry
mlflow models list

# Set correct version in .env
MODEL_VERSION=1  # or "latest"
```

**2. Database connection errors**
```bash
# Check PostgreSQL is running
docker ps | grep postgres

# Or use SQLite for MVP
DATABASE_URL=sqlite:///./data/waiver.db
```

**3. Import errors**
```bash
# Reinstall dependencies
uv pip install -e ".[dev]" --force-reinstall
```

**4. Frontend not connecting to API**
```bash
# Check proxy in vite.config.ts
# Ensure API is running on port 8000
curl http://localhost:8000/health
```

## Architecture Decision Records

### Why LightGBM + XGBoost?
- **Ranking task**: GBDT excels at tabular data with complex interactions
- **Explainability**: TreeExplainer for SHAP values (fast)
- **Production**: Fast inference, small model size

### Why Feast?
- **Feature consistency**: Same features in training/serving
- **Time travel**: Point-in-time correct features
- **Low latency**: Online store (Redis/Postgres)

### Why MLflow?
- **Experiment tracking**: Log every run with metrics
- **Model registry**: Version control for models
- **Reproducibility**: Track code, data, hyperparams

### Why FastAPI?
- **Performance**: Async support, fast
- **OpenAPI**: Auto-generated docs
- **Ecosystem**: Prometheus, OpenTelemetry integrations

## Next Steps

1. **Implement Feast feature store** (currently using mock data)
2. **Add more features**: 
   - Vegas odds API integration
   - Injury reports
   - Weather data
   - Team pace metrics
3. **Improve model**:
   - Add ensemble (LightGBM + XGBoost + linear)
   - Quantile regression for confidence intervals
   - Multi-task learning (points + ceiling/floor)
4. **Add features**:
   - User preferences/league settings
   - Historical user picks tracking
   - Email alerts for top adds
5. **Scale**:
   - Batch precomputation (weekly)
   - CDN caching
   - Multi-region deployment

## Resources

- [nfl_data_py docs](https://github.com/nfl-data-py/nfl_data_py)
- [MLflow docs](https://mlflow.org/docs/latest/index.html)
- [Feast docs](https://docs.feast.dev/)
- [Great Expectations](https://docs.greatexpectations.io/)
- [Evidently docs](https://docs.evidentlyai.com/)

## Support

For issues or questions:
1. Check logs: `docker-compose logs -f api`
2. Review tests: `pytest -v`
3. Inspect database: `psql $DATABASE_URL`
4. Check MLflow UI: http://localhost:5000
