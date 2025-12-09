"""FastAPI main application with ranking endpoints."""
import logging
from contextlib import asynccontextmanager
from datetime import datetime

import sentry_sdk
from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from opentelemetry import trace
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
from prometheus_client import Counter, Histogram, generate_latest
from sqlalchemy.orm import Session

from services.api.config import get_settings
from services.api.database import get_db, init_db
from services.api.model_service import ModelService
from services.api.schemas import (
    ExplainRequest,
    ExplainResponse,
    HealthResponse,
    MetricsResponse,
    RankRequest,
    RankResponse,
)

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

settings = get_settings()

# Initialize Sentry
if settings.sentry_dsn:
    sentry_sdk.init(dsn=settings.sentry_dsn, traces_sample_rate=0.1)

# Prometheus metrics
REQUESTS = Counter("waiver_api_requests_total", "Total API requests", ["endpoint", "status"])
LATENCY = Histogram("waiver_api_latency_seconds", "Request latency", ["endpoint"])
PREDICTIONS = Counter("waiver_predictions_total", "Total predictions made", ["model_version"])

# Tracer
tracer = trace.get_tracer(__name__)

# Global model service instance
model_service: ModelService | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown logic."""
    # Startup
    logger.info("Initializing database...")
    init_db()

    logger.info(f"Loading model version: {settings.model_version}")
    global model_service
    model_service = ModelService()
    try:
        await model_service.load_model(settings.model_version)
        logger.info("Model loaded successfully")
    except Exception as e:
        logger.warning(f"Could not load model (will use mock data): {e}")
        logger.info("API will run in demo mode with mock predictions")
        # Ensure model_version is set even when model fails to load
        model_service.model_version = "demo-mode"

    logger.info("API ready to serve requests")
    yield

    # Shutdown
    logger.info("Shutting down API")


app = FastAPI(
    title="Waiver-Wire Recommender API",
    description="ML-powered fantasy football waiver wire recommendations",
    version="0.1.0",
    lifespan=lifespan,
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# OpenTelemetry instrumentation
FastAPIInstrumentor.instrument_app(app)


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    with tracer.start_as_current_span("health_check"):
        return HealthResponse(
            status="healthy" if model_service and model_service.is_loaded() else "degraded",
            model_version=settings.model_version,
            model_loaded=model_service.is_loaded() if model_service else False,
            features_available=True,  # Check Feast connectivity
            timestamp=datetime.utcnow(),
        )


@app.get("/metrics")
async def metrics():
    """Prometheus metrics endpoint."""
    return generate_latest()


@app.post("/rank", response_model=RankResponse)
async def rank_players(request: RankRequest, db: Session = Depends(get_db)):
    """
    Rank available waiver wire players for a given week.

    Returns top-N players ranked by predicted fantasy points with confidence intervals.
    """
    with tracer.start_as_current_span("rank_players") as span:
        span.set_attribute("user_id", request.user_id)
        span.set_attribute("week", request.week)
        span.set_attribute("top_n", request.top_n)

        try:
            with LATENCY.labels(endpoint="rank").time():
                if not model_service:
                    raise HTTPException(status_code=503, detail="Model service not initialized")

                # Get rankings from model service (will use mock data if model not loaded)
                rankings = await model_service.rank_players(
                    week=request.week,
                    position=request.position,
                    top_n=request.top_n,
                    league_settings=request.league_settings,
                )

                # Log recommendations to DB for impact tracking
                await model_service.log_recommendations(
                    db=db,
                    user_id=request.user_id,
                    week=request.week,
                    rankings=rankings,
                )

                REQUESTS.labels(endpoint="rank", status="success").inc()
                PREDICTIONS.labels(model_version=settings.model_version).inc(len(rankings))

                return RankResponse(
                    user_id=request.user_id,
                    week=request.week,
                    model_version=settings.model_version,
                    rankings=rankings,
                    generated_at=datetime.utcnow(),
                )

        except Exception as e:
            REQUESTS.labels(endpoint="rank", status="error").inc()
            logger.exception(f"Error ranking players: {e}")
            raise HTTPException(status_code=500, detail=str(e))


@app.post("/explain", response_model=ExplainResponse)
async def explain_prediction(request: ExplainRequest):
    """
    Explain why a specific player was recommended.

    Returns SHAP feature contributions and optionally an LLM-generated summary.
    """
    with tracer.start_as_current_span("explain_prediction") as span:
        span.set_attribute("user_id", request.user_id)
        span.set_attribute("player_id", request.player_id)

        try:
            with LATENCY.labels(endpoint="explain").time():
                if not model_service or not model_service.is_loaded():
                    raise HTTPException(status_code=503, detail="Model not loaded")

                explanation = await model_service.explain_prediction(
                    week=request.week,
                    player_id=request.player_id,
                    use_llm=request.use_llm and settings.enable_llm_explainer,
                )

                REQUESTS.labels(endpoint="explain", status="success").inc()
                return explanation

        except Exception as e:
            REQUESTS.labels(endpoint="explain", status="error").inc()
            logger.exception(f"Error explaining prediction: {e}")
            raise HTTPException(status_code=500, detail=str(e))


@app.get("/model/metrics", response_model=MetricsResponse)
async def get_model_metrics(week: int, db: Session = Depends(get_db)):
    """
    Get model performance metrics for a specific week.

    Returns hit rates, NDCG, MAP, and MAE computed from logged recommendations.
    """
    with tracer.start_as_current_span("get_model_metrics"):
        try:
            metrics = await model_service.compute_metrics(db=db, week=week)
            REQUESTS.labels(endpoint="model_metrics", status="success").inc()
            return metrics

        except Exception as e:
            REQUESTS.labels(endpoint="model_metrics", status="error").inc()
            logger.exception(f"Error computing metrics: {e}")
            raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "services.api.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=True,
        log_level=settings.log_level.lower(),
    )
