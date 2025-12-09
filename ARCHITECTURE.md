# Architecture Overview

## System Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────────────┐
│                          Data Sources                                    │
├─────────────────────────────────────────────────────────────────────────┤
│  nfl_data_py  │  Next Gen Stats  │  Vegas Odds (future)  │  Injuries   │
└────────┬────────────────┬────────────────┬─────────────────┬────────────┘
         │                │                │                 │
         └────────────────┴────────────────┴─────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                     ETL Pipeline (GitHub Actions)                        │
├─────────────────────────────────────────────────────────────────────────┤
│  ┌──────────┐    ┌─────────────┐    ┌──────────────┐                   │
│  │ Ingest   │───▶│  Validate   │───▶│  Feature Eng │                   │
│  │nfl_data_py│   │ Great Expect│    │  Transform   │                   │
│  └──────────┘    └─────────────┘    └──────┬───────┘                   │
└──────────────────────────────────────────────┼──────────────────────────┘
                                               │
                                               ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                        Data Storage Layer                                │
├─────────────────────────────────────────────────────────────────────────┤
│  ┌──────────────┐         ┌─────────────────┐                          │
│  │  PostgreSQL  │◀────────│  Feast Feature  │                          │
│  │  (Raw Data)  │         │     Store       │                          │
│  └──────────────┘         └────────┬────────┘                          │
│                                     │                                    │
│                           ┌─────────▼─────────┐                         │
│                           │   Redis Online    │                         │
│                           │   Feature Cache   │                         │
│                           └───────────────────┘                         │
└─────────────────────────────────────────────────────────────────────────┘
                                     │
                                     ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                       Training Pipeline                                  │
├─────────────────────────────────────────────────────────────────────────┤
│  ┌────────────┐    ┌──────────┐    ┌─────────┐    ┌────────────┐      │
│  │  Feature   │───▶│  Train   │───▶│ Optuna  │───▶│   MLflow   │      │
│  │ Retrieval  │    │ LightGBM │    │  Tuning │    │  Registry  │      │
│  └────────────┘    │ XGBoost  │    └─────────┘    └─────┬──────┘      │
│                    └──────────┘                           │              │
│                         │                                 │              │
│                         ▼                                 │              │
│                    ┌──────────┐                          │              │
│                    │   SHAP   │                          │              │
│                    │Explainer │                          │              │
│                    └──────────┘                          │              │
└─────────────────────────────────────────────────────────┼──────────────┘
                                                           │
                                                           ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                       Serving Layer (FastAPI)                            │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                           │
│  ┌────────────────┐    ┌──────────────┐    ┌──────────────┐            │
│  │   /rank        │    │   /explain   │    │   /metrics   │            │
│  │  Predictions   │    │SHAP + LLM    │    │  Prometheus  │            │
│  └───────┬────────┘    └──────┬───────┘    └──────────────┘            │
│          │                    │                                          │
│          └────────────────────┼──────────────────────────────┐          │
│                               │                               │          │
│                               ▼                               ▼          │
│                    ┌─────────────────┐          ┌────────────────┐     │
│                    │  Model Service  │          │  DB Logger     │     │
│                    │  (Load/Predict) │          │  (Events)      │     │
│                    └────────┬────────┘          └────────────────┘     │
└─────────────────────────────┼──────────────────────────────────────────┘
                              │
                              ▼
                    ┌───────────────────┐
                    │   Redis Cache     │
                    │  (Precomputed)    │
                    └───────────────────┘
                              │
        ┌─────────────────────┼─────────────────────┐
        │                     │                     │
        ▼                     ▼                     ▼
┌──────────────┐    ┌──────────────┐    ┌──────────────┐
│   Frontend   │    │  RQ Workers  │    │  Monitoring  │
│ React + Vite │    │ Async Jobs   │    │ Prometheus + │
│   Vercel     │    │              │    │   Grafana    │
└──────────────┘    └──────────────┘    └──────────────┘
```

## Data Flow

### Training Time
```
Raw NFL Data 
  → ETL (Validate + Transform)
  → Feast (Feature Store)
  → Train (GBDT + Optuna)
  → MLflow (Registry)
  → Model Artifact
```

### Inference Time
```
User Request 
  → FastAPI /rank
  → Fetch Features (Feast + Redis)
  → Load Model (MLflow)
  → Predict + SHAP
  → Log Event (PostgreSQL)
  → Return Rankings
  → Frontend Display
```

### Monitoring Loop
```
Predictions 
  → Log (recommendation_events)
  → Ground Truth (next week's points)
  → Compute Metrics (hit rate, MAE, NDCG)
  → Drift Detection (Evidently)
  → Alert if Drift
  → Trigger Retraining
```

## Technology Stack Summary

| Layer | Technologies |
|-------|-------------|
| **Data Ingestion** | nfl_data_py, Beautiful Soup, Requests |
| **Data Quality** | Great Expectations, pytest |
| **Feature Store** | Feast, Redis, PostgreSQL |
| **ML Training** | LightGBM, XGBoost, Optuna, scikit-learn |
| **ML Ops** | MLflow (tracking, registry, serving) |
| **Explainability** | SHAP, OpenAI (optional) |
| **API** | FastAPI, Pydantic, uvicorn |
| **Async Workers** | RQ, Redis |
| **Database** | PostgreSQL, SQLAlchemy, Alembic |
| **Caching** | Redis |
| **Monitoring** | Prometheus, Grafana, Evidently, Sentry |
| **Tracing** | OpenTelemetry |
| **Frontend** | React, Vite, Tailwind CSS, React Query |
| **Dev Tools** | uv, ruff, black, mypy, pre-commit |
| **CI/CD** | GitHub Actions |
| **Deployment** | Docker, Cloud Run, Vercel |
| **Secrets** | Doppler, GitHub Secrets |

## Deployment Architecture (Production)

```
┌─────────────────────────────────────────────────────────────┐
│                     Cloud Infrastructure                     │
├─────────────────────────────────────────────────────────────┤
│                                                               │
│  ┌──────────────┐         ┌──────────────┐                  │
│  │   Vercel     │         │  Cloud Run   │                  │
│  │   (Frontend) │◀────────│  (API)       │                  │
│  │   CDN        │         │  Auto-scale  │                  │
│  └──────────────┘         └──────┬───────┘                  │
│                                   │                          │
│                          ┌────────┴────────┐                 │
│                          │                 │                 │
│                    ┌─────▼─────┐    ┌─────▼─────┐           │
│                    │ Cloud SQL │    │ Memorystore│          │
│                    │(Postgres) │    │  (Redis)   │          │
│                    └───────────┘    └────────────┘           │
│                                                               │
│  ┌──────────────────────────────────────────────┐           │
│  │        Monitoring & Alerting                 │           │
│  │  ┌──────────┐  ┌──────────┐  ┌──────────┐   │           │
│  │  │  Sentry  │  │Prometheus│  │ Grafana  │   │           │
│  │  └──────────┘  └──────────┘  └──────────┘   │           │
│  └──────────────────────────────────────────────┘           │
│                                                               │
│  ┌──────────────────────────────────────────────┐           │
│  │         Scheduled Jobs (Cloud Scheduler)     │           │
│  │  ┌────────────┐         ┌──────────────┐    │           │
│  │  │ Weekly ETL │         │   Drift      │    │           │
│  │  │ (Tuesdays) │         │   Check      │    │           │
│  │  └────────────┘         └──────────────┘    │           │
│  └──────────────────────────────────────────────┘           │
│                                                               │
└─────────────────────────────────────────────────────────────┘
```

## Request Flow (Detailed)

### 1. User Request: "Show me top 20 waiver adds"
```
User Browser
  → Vercel CDN (static assets)
  → React App loads
  → React Query: POST /rank
  → Cloud Run API
```

### 2. API Processing
```
FastAPI receives request
  → Validate (Pydantic)
  → Check Redis cache (key: week_13_RB_top20)
  → If miss:
      → Fetch features (Feast online store)
      → Load model (MLflow artifact)
      → Batch predict (LightGBM)
      → Compute confidence intervals
      → Cache results (TTL: 1 hour)
  → Log recommendation_event (PostgreSQL)
  → Return JSON response
  → OpenTelemetry trace logged
  → Prometheus metrics incremented
```

### 3. Frontend Rendering
```
React receives rankings
  → Update state (React Query)
  → Re-render table
  → Display with sorting/filtering
  → User clicks "Explain" button
    → POST /explain {player_id}
    → Show SHAP values + LLM summary
```

## Monitoring & Alerting

### Key Metrics
- **API Health**: p95 latency < 500ms, error rate < 0.1%
- **Model Performance**: Hit rate > 50%, MAE < 5 points
- **Data Drift**: PSI < 0.2 per feature
- **Business**: Time saved > 30 min/week per user

### Alert Rules
```yaml
- alert: HighAPILatency
  expr: histogram_quantile(0.95, waiver_api_latency_seconds) > 1.0
  for: 5m
  
- alert: ModelDriftDetected
  expr: drift_psi > 0.25
  for: 1h
  
- alert: DropInHitRate
  expr: hit_rate_top10 < 0.45
  for: 1d
```

## Scaling Strategy

### Phase 1: MVP (< 1000 users)
- Single Cloud Run instance
- Postgres (small instance)
- Redis (Memorystore basic)
- No CDN caching

### Phase 2: Growth (1K - 10K users)
- Auto-scale Cloud Run (2-10 instances)
- Postgres (medium instance + read replicas)
- Redis cluster
- CDN for precomputed rankings
- Async workers for bulk jobs

### Phase 3: Scale (10K+ users)
- Multi-region deployment
- Postgres sharding by league
- Redis cluster with sentinel
- CDN + edge computing
- Batch precomputation (daily)
- Queue-based inference

## Cost Estimates (Monthly)

| Component | MVP | Growth | Scale |
|-----------|-----|--------|-------|
| Cloud Run | $20 | $100 | $500 |
| Cloud SQL | $30 | $150 | $500 |
| Redis | $20 | $100 | $300 |
| Storage | $5 | $20 | $100 |
| Vercel | $0 | $20 | $150 |
| Monitoring | $0 | $50 | $200 |
| **Total** | **$75** | **$440** | **$1,750** |

*Assumes Cloud Run free tier, Vercel hobby, Prometheus self-hosted*
