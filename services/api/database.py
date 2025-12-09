"""Database models and session management."""
from datetime import datetime
from typing import Any, Dict

from sqlalchemy import JSON, Boolean, Column, DateTime, Float, Integer, String, create_engine
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker

from services.api.config import get_settings

settings = get_settings()

engine = create_engine(
    settings.database_url,
    connect_args={"check_same_thread": False} if "sqlite" in settings.database_url else {},
)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

Base = declarative_base()


class RecommendationEvent(Base):
    """Log every recommendation shown to users for impact measurement."""

    __tablename__ = "recommendation_events"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(String, index=True, nullable=False)
    week = Column(Integer, index=True, nullable=False)
    player_id = Column(String, index=True, nullable=False)
    player_name = Column(String, nullable=False)
    position = Column(String, nullable=False)

    # Model metadata
    features_hash = Column(String, index=True)
    model_version = Column(String, index=True, nullable=False)
    rank = Column(Integer)  # Predicted rank (1-N)
    predicted_points = Column(Float)

    # User interaction
    shown_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    clicked_at = Column(DateTime, nullable=True)
    rostered_next_week = Column(Boolean, nullable=True)

    # Ground truth (populated after week completes)
    fantasy_points_next_week = Column(Float, nullable=True)
    actual_rank = Column(Integer, nullable=True)

    # Explanation (SHAP values or LLM summary)
    explanation_json = Column(JSON, nullable=True)


class ModelMetadata(Base):
    """Track model versions and their performance metrics."""

    __tablename__ = "models"

    id = Column(Integer, primary_key=True, index=True)
    model_version = Column(String, unique=True, index=True, nullable=False)
    train_window_start = Column(Integer)  # Week number
    train_window_end = Column(Integer)
    metrics_json = Column(JSON)  # MAP@K, NDCG@K, MAE, etc.
    hyperparams_json = Column(JSON)
    promoted = Column(Boolean, default=False)
    promoted_at = Column(DateTime, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)


class DriftCheck(Base):
    """Log drift detection results for monitoring."""

    __tablename__ = "drift_checks"

    id = Column(Integer, primary_key=True, index=True)
    week = Column(Integer, index=True, nullable=False)
    feature_name = Column(String, index=True, nullable=False)
    psi = Column(Float)  # Population Stability Index
    js_distance = Column(Float, nullable=True)  # Jensen-Shannon distance
    bucket_stats = Column(JSON)  # Distribution details
    passed = Column(Boolean, nullable=False)
    checked_at = Column(DateTime, default=datetime.utcnow, nullable=False)


def init_db() -> None:
    """Initialize database tables."""
    Base.metadata.create_all(bind=engine)


def get_db():
    """Dependency for FastAPI routes to get DB session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
