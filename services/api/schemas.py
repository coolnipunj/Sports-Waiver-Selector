"""Pydantic schemas for API request/response validation."""
from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class PlayerFeatures(BaseModel):
    """Input features for a single player."""

    player_id: str
    player_name: str
    position: str
    team: str

    # Time-series aggregates (last 4 weeks)
    avg_fantasy_points_l4: float
    std_fantasy_points_l4: float
    trend_fantasy_points: float  # Slope

    # Season stats
    targets_per_game: Optional[float] = None
    snap_share: Optional[float] = None
    red_zone_touches: Optional[float] = None

    # Matchup features
    opponent: str
    opponent_def_rank: int  # Vs position
    vegas_implied_points: Optional[float] = None

    # Availability
    roster_percent: float  # % rostered in leagues
    waiver_wire_eligible: bool = True


class RankRequest(BaseModel):
    """Request to rank available players."""

    user_id: str
    week: int
    position: Optional[str] = None  # Filter by position (RB, WR, TE, etc.)
    top_n: int = Field(default=20, ge=1, le=100)
    league_settings: Optional[Dict[str, Any]] = None  # Scoring format


class PlayerRanking(BaseModel):
    """Single player ranking result."""

    player_id: str
    player_name: str
    position: str
    team: str
    rank: int
    predicted_points: float
    confidence_interval: tuple[float, float]  # 95% CI


class RankResponse(BaseModel):
    """Response with ranked player recommendations."""

    user_id: str
    week: int
    model_version: str
    rankings: List[PlayerRanking]
    generated_at: datetime


class ExplainRequest(BaseModel):
    """Request explanation for a specific player."""

    user_id: str
    week: int
    player_id: str
    use_llm: bool = False  # Whether to use LLM explainer


class FeatureContribution(BaseModel):
    """SHAP value contribution for a single feature."""

    feature_name: str
    value: float  # Feature value
    contribution: float  # SHAP value (impact on prediction)


class ExplainResponse(BaseModel):
    """Explanation for why a player was recommended."""

    player_id: str
    player_name: str
    predicted_points: float
    top_features: List[FeatureContribution]
    llm_summary: Optional[str] = None  # Natural language explanation


class HealthResponse(BaseModel):
    """API health check response."""

    status: str
    model_version: str
    model_loaded: bool
    features_available: bool
    timestamp: datetime


class MetricsResponse(BaseModel):
    """Model performance metrics."""

    model_version: str
    week: int
    hit_rate_top10: float
    hit_rate_top20: float
    ndcg_at_10: float
    map_at_10: float
    mae: float
    samples: int
