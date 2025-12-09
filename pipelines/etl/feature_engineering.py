"""Feature engineering pipeline."""
import logging
from pathlib import Path
from typing import Optional

import pandas as pd
from sqlalchemy import create_engine

from services.api.config import get_settings

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

settings = get_settings()


class FeatureEngineer:
    """Engineer features for model training."""

    def __init__(self, data_dir: str = "./data"):
        """Initialize feature engineer."""
        self.data_dir = Path(data_dir)
        self.features_dir = self.data_dir / "features"
        self.features_dir.mkdir(parents=True, exist_ok=True)
        self.engine = create_engine(settings.database_url)

    def load_weekly_stats(self) -> pd.DataFrame:
        """Load weekly stats from database."""
        query = "SELECT * FROM weekly_stats"
        return pd.read_sql(query, self.engine)

    def compute_rolling_features(self, df: pd.DataFrame, windows: list = [4, 8]) -> pd.DataFrame:
        """
        Compute rolling window aggregations.

        Args:
            df: DataFrame with weekly stats
            windows: List of window sizes

        Returns:
            DataFrame with rolling features
        """
        logger.info(f"Computing rolling features with windows: {windows}")

        # Sort by player and week
        df = df.sort_values(["player_id", "season", "week"])

        features = []

        for window in windows:
            # Rolling aggregations
            rolling = (
                df.groupby("player_id")["fantasy_points_ppr"]
                .rolling(window=window, min_periods=1)
                .agg(["mean", "std", "min", "max"])
                .reset_index()
            )

            rolling.columns = [
                "player_id",
                "drop",
                f"avg_fantasy_points_l{window}",
                f"std_fantasy_points_l{window}",
                f"min_fantasy_points_l{window}",
                f"max_fantasy_points_l{window}",
            ]
            rolling = rolling.drop(columns=["drop"])

            features.append(rolling)

        # Combine all rolling features
        result = df.copy()
        for feat_df in features:
            result = result.merge(feat_df, on="player_id", how="left")

        return result

    def compute_trend_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Compute trend/momentum features.

        Args:
            df: DataFrame with weekly stats

        Returns:
            DataFrame with trend features
        """
        logger.info("Computing trend features")

        # Compute week-over-week change
        df = df.sort_values(["player_id", "season", "week"])

        df["fantasy_points_change"] = df.groupby("player_id")["fantasy_points_ppr"].diff()

        # Linear regression slope over last N weeks
        def compute_slope(series):
            if len(series) < 2:
                return 0
            x = list(range(len(series)))
            y = series.values
            slope = pd.Series(y).corr(pd.Series(x))
            return slope if not pd.isna(slope) else 0

        df["trend_fantasy_points"] = (
            df.groupby("player_id")["fantasy_points_ppr"]
            .rolling(window=4, min_periods=2)
            .apply(compute_slope, raw=False)
            .reset_index(level=0, drop=True)
        )

        return df

    def compute_position_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Compute position-specific features.

        Args:
            df: DataFrame with weekly stats

        Returns:
            DataFrame with position features
        """
        logger.info("Computing position-specific features")

        # QB features
        if "passing_yards" in df.columns:
            df["yards_per_attempt"] = df["passing_yards"] / (df["attempts"] + 1)

        # RB/WR/TE features
        if "targets" in df.columns and "receptions" in df.columns:
            df["target_share"] = df["targets"] / (df["team_pass_attempts"] + 1)
            df["catch_rate"] = df["receptions"] / (df["targets"] + 1)

        # RB features
        if "carries" in df.columns and "rushing_yards" in df.columns:
            df["yards_per_carry"] = df["rushing_yards"] / (df["carries"] + 1)

        return df

    def compute_matchup_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Compute opponent/matchup features.

        Args:
            df: DataFrame with weekly stats

        Returns:
            DataFrame with matchup features
        """
        logger.info("Computing matchup features")

        # Defensive ranking vs position
        # (Requires schedule and opponent defense stats)

        # Placeholder: Random opponent rank
        df["opponent_def_rank"] = pd.np.random.randint(1, 33, size=len(df))

        # Vegas lines (would fetch from odds API)
        df["vegas_implied_points"] = pd.np.random.uniform(17.5, 32.5, size=len(df))

        return df

    def compute_availability_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Compute roster/availability features.

        Args:
            df: DataFrame with weekly stats

        Returns:
            DataFrame with availability features
        """
        logger.info("Computing availability features")

        # Mock roster percentage (would fetch from leagues)
        df["roster_percent"] = pd.np.random.uniform(0, 100, size=len(df))

        # Waiver eligible if roster % < 50%
        df["waiver_wire_eligible"] = df["roster_percent"] < 50

        return df

    def create_target_variable(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create target variable (next week's fantasy points).

        Args:
            df: DataFrame with weekly stats

        Returns:
            DataFrame with target variable
        """
        logger.info("Creating target variable")

        df = df.sort_values(["player_id", "season", "week"])

        # Shift fantasy points forward by 1 week
        df["target_fantasy_points"] = df.groupby("player_id")["fantasy_points_ppr"].shift(-1)

        return df

    def build_features(self, output_path: Optional[str] = None) -> pd.DataFrame:
        """
        Run complete feature engineering pipeline.

        Args:
            output_path: Path to save features (optional)

        Returns:
            DataFrame with all features
        """
        logger.info("Building features...")

        # Load raw data
        df = self.load_weekly_stats()
        logger.info(f"Loaded {len(df)} weekly records")

        # Compute features
        df = self.compute_rolling_features(df)
        df = self.compute_trend_features(df)
        df = self.compute_position_features(df)
        df = self.compute_matchup_features(df)
        df = self.compute_availability_features(df)

        # Create target
        df = self.create_target_variable(df)

        # Drop rows without target (last week of season)
        df = df.dropna(subset=["target_fantasy_points"])

        logger.info(f"Built {len(df.columns)} features for {len(df)} samples")

        # Save features
        if output_path:
            df.to_csv(output_path, index=False)
            logger.info(f"Saved features to {output_path}")
        else:
            default_path = self.features_dir / "features.csv"
            df.to_csv(default_path, index=False)
            logger.info(f"Saved features to {default_path}")

        return df


if __name__ == "__main__":
    engineer = FeatureEngineer()
    features = engineer.build_features()
    print(f"\n✅ Feature engineering complete: {len(features)} samples, {len(features.columns)} features")
