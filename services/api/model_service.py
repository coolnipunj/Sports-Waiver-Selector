"""Model service for loading models and making predictions."""
import hashlib
import logging
from datetime import datetime
from typing import Any, Dict, List, Optional

import mlflow
import numpy as np
import pandas as pd
import shap
from openai import AsyncOpenAI
from sqlalchemy.orm import Session

from services.api.config import get_settings
from services.api.database import RecommendationEvent
from services.api.schemas import (
    ExplainResponse,
    FeatureContribution,
    MetricsResponse,
    PlayerRanking,
)

logger = logging.getLogger(__name__)
settings = get_settings()


class ModelService:
    """Service for model loading, predictions, and explanations."""

    def __init__(self):
        """Initialize model service."""
        self.model = None
        self.explainer = None
        self.feature_names = []
        self.model_version = None
        self.openai_client = None

        if settings.openai_api_key:
            self.openai_client = AsyncOpenAI(api_key=settings.openai_api_key)

        mlflow.set_tracking_uri(settings.mlflow_tracking_uri)

    async def load_model(self, version: str = "latest") -> None:
        """Load model from MLflow registry."""
        try:
            logger.info(f"Loading model version: {version}")

            # Load model from MLflow
            model_uri = f"models:/waiver-recommender/{version}"
            self.model = mlflow.pyfunc.load_model(model_uri)
            self.model_version = version

            # Load feature names from model metadata
            model_info = mlflow.models.get_model_info(model_uri)
            self.feature_names = model_info.signature.inputs.input_names()

            # Initialize SHAP explainer
            # Use TreeExplainer for LightGBM/XGBoost
            if hasattr(self.model, "_model_impl") and hasattr(
                self.model._model_impl, "python_model"
            ):
                underlying_model = self.model._model_impl.python_model
                self.explainer = shap.TreeExplainer(underlying_model)

            logger.info(f"Model {version} loaded successfully with {len(self.feature_names)} features")

        except Exception as e:
            logger.exception(f"Failed to load model: {e}")
            # Set demo mode version if model fails to load
            self.model_version = "demo-mode"
            raise

    def is_loaded(self) -> bool:
        """Check if model is loaded."""
        return self.model is not None

    async def rank_players(
        self,
        week: int,
        position: Optional[str] = None,
        top_n: int = 20,
        league_settings: Optional[Dict[str, Any]] = None,
    ) -> List[PlayerRanking]:
        """
        Rank players by predicted fantasy points.

        Args:
            week: NFL week number
            position: Filter by position (optional)
            top_n: Number of top players to return
            league_settings: Scoring format (optional)

        Returns:
            List of PlayerRanking objects
        """
        # TODO: Fetch features from Feast feature store
        # For now, return mock data
        from services.api.feature_service import get_player_features

        features_df = await get_player_features(week=week, position=position)

        # Make predictions (use mock predictions if model not loaded)
        if self.model:
            predictions = self.model.predict(features_df[self.feature_names])
        else:
            # Mock predictions for demo
            logger.warning("Using mock predictions (model not loaded)")
            predictions = features_df["avg_fantasy_points_l4"].values * 1.1  # Simple baseline

        # Compute confidence intervals (bootstrap or quantile regression)
        # For now, use simple ±10% as placeholder
        ci_lower = predictions * 0.9
        ci_upper = predictions * 1.1

        # Create rankings
        rankings = []
        for i, (idx, row) in enumerate(features_df.iterrows()):
            rankings.append(
                PlayerRanking(
                    player_id=row["player_id"],
                    player_name=row["player_name"],
                    position=row["position"],
                    team=row["team"],
                    rank=i + 1,
                    predicted_points=float(predictions[i]),
                    confidence_interval=(float(ci_lower[i]), float(ci_upper[i])),
                )
            )

        # Sort by predicted points descending
        rankings.sort(key=lambda x: x.predicted_points, reverse=True)

        # Re-rank and take top N
        for i, ranking in enumerate(rankings[:top_n], start=1):
            ranking.rank = i

        return rankings[:top_n]

    async def explain_prediction(
        self, week: int, player_id: str, use_llm: bool = False
    ) -> ExplainResponse:
        """
        Explain prediction for a specific player using SHAP values.

        Args:
            week: NFL week number
            player_id: Player identifier
            use_llm: Whether to generate LLM summary

        Returns:
            ExplainResponse with feature contributions
        """
        from services.api.feature_service import get_player_features

        # Get player features
        features_df = await get_player_features(week=week, player_ids=[player_id])

        if features_df.empty:
            raise ValueError(f"Player {player_id} not found for week {week}")

        player_data = features_df.iloc[0]
        features = features_df[self.feature_names].values

        # Compute SHAP values
        shap_values = self.explainer.shap_values(features)

        # Get top contributing features
        contributions = []
        for feature_name, value, shap_val in zip(
            self.feature_names, features[0], shap_values[0]
        ):
            contributions.append(
                FeatureContribution(
                    feature_name=feature_name, value=float(value), contribution=float(shap_val)
                )
            )

        # Sort by absolute contribution
        contributions.sort(key=lambda x: abs(x.contribution), reverse=True)
        top_features = contributions[:5]

        # Make prediction
        prediction = float(self.model.predict(features)[0])

        # Generate LLM summary if requested
        llm_summary = None
        if use_llm and self.openai_client:
            llm_summary = await self._generate_llm_explanation(
                player_data, top_features, prediction
            )

        return ExplainResponse(
            player_id=player_id,
            player_name=player_data["player_name"],
            predicted_points=prediction,
            top_features=top_features,
            llm_summary=llm_summary,
        )

    async def _generate_llm_explanation(
        self, player_data: pd.Series, top_features: List[FeatureContribution], prediction: float
    ) -> str:
        """Generate natural language explanation using LLM."""
        prompt = f"""Explain why {player_data['player_name']} ({player_data['position']}, {player_data['team']}) is predicted to score {prediction:.1f} fantasy points this week.

Top contributing factors:
"""
        for feat in top_features:
            impact = "increases" if feat.contribution > 0 else "decreases"
            prompt += f"- {feat.feature_name} = {feat.value:.2f} ({impact} prediction by {abs(feat.contribution):.1f} points)\n"

        prompt += "\nProvide a 2-3 sentence summary for a fantasy football owner."

        try:
            response = await self.openai_client.chat.completions.create(
                model=settings.openai_model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=150,
                temperature=0.7,
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            logger.exception(f"LLM explanation failed: {e}")
            return None

    async def log_recommendations(
        self, db: Session, user_id: str, week: int, rankings: List[PlayerRanking]
    ) -> None:
        """Log recommendations to database for impact tracking."""
        features_hash = self._compute_features_hash(rankings)

        for ranking in rankings:
            event = RecommendationEvent(
                user_id=user_id,
                week=week,
                player_id=ranking.player_id,
                player_name=ranking.player_name,
                position=ranking.position,
                features_hash=features_hash,
                model_version=self.model_version,
                rank=ranking.rank,
                predicted_points=ranking.predicted_points,
            )
            db.add(event)

        db.commit()
        logger.info(f"Logged {len(rankings)} recommendations for user {user_id}, week {week}")

    def _compute_features_hash(self, rankings: List[PlayerRanking]) -> str:
        """Compute hash of feature set for tracking."""
        feature_str = ",".join(sorted(self.feature_names))
        return hashlib.md5(feature_str.encode()).hexdigest()[:8]

    async def compute_metrics(self, db: Session, week: int) -> MetricsResponse:
        """Compute model performance metrics for a given week."""
        # Query recommendations where we have ground truth
        events = (
            db.query(RecommendationEvent)
            .filter(
                RecommendationEvent.week == week,
                RecommendationEvent.fantasy_points_next_week.isnot(None),
            )
            .all()
        )

        if not events:
            raise ValueError(f"No ground truth data available for week {week}")

        # Compute hit rates
        top10_hits = sum(1 for e in events if e.rank <= 10 and e.actual_rank <= 10)
        top20_hits = sum(1 for e in events if e.rank <= 20 and e.actual_rank <= 20)

        top10_count = sum(1 for e in events if e.rank <= 10)
        top20_count = sum(1 for e in events if e.rank <= 20)

        hit_rate_top10 = top10_hits / top10_count if top10_count > 0 else 0.0
        hit_rate_top20 = top20_hits / top20_count if top20_count > 0 else 0.0

        # Compute MAE
        errors = [
            abs(e.predicted_points - e.fantasy_points_next_week)
            for e in events
            if e.predicted_points and e.fantasy_points_next_week
        ]
        mae = np.mean(errors) if errors else 0.0

        # TODO: Compute NDCG@10 and MAP@10 properly
        # Requires ranking order and relevance scores

        return MetricsResponse(
            model_version=self.model_version,
            week=week,
            hit_rate_top10=hit_rate_top10,
            hit_rate_top20=hit_rate_top20,
            ndcg_at_10=0.0,  # Placeholder
            map_at_10=0.0,  # Placeholder
            mae=mae,
            samples=len(events),
        )
