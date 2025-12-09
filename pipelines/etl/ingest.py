"""Data ingestion pipeline using nfl_data_py."""
import logging
from pathlib import Path
from typing import List

import nfl_data_py as nfl
import pandas as pd
from sqlalchemy import create_engine

from services.api.config import get_settings

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

settings = get_settings()


class NFLDataIngestion:
    """Ingest NFL data from nfl_data_py."""

    def __init__(self, data_dir: str = "./data/raw"):
        """Initialize data ingestion."""
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.engine = create_engine(settings.database_url)

    def ingest_weekly_data(self, seasons: List[int], weeks: List[int] = None) -> pd.DataFrame:
        """
        Ingest weekly player stats.

        Args:
            seasons: List of seasons (e.g., [2023, 2024])
            weeks: List of weeks to fetch (optional, defaults to all)

        Returns:
            DataFrame with weekly player stats
        """
        logger.info(f"Ingesting weekly data for seasons: {seasons}")

        try:
            # Get weekly player stats
            weekly_stats = nfl.import_weekly_data(years=seasons)

            if weeks:
                weekly_stats = weekly_stats[weekly_stats["week"].isin(weeks)]

            # Save to database
            weekly_stats.to_sql("weekly_stats", self.engine, if_exists="replace", index=False)

            # Save CSV backup
            output_path = self.data_dir / "weekly_stats.csv"
            weekly_stats.to_csv(output_path, index=False)

            logger.info(
                f"Ingested {len(weekly_stats)} weekly records. Saved to {output_path}"
            )
            return weekly_stats

        except Exception as e:
            logger.exception(f"Failed to ingest weekly data: {e}")
            raise

    def ingest_roster_data(self, seasons: List[int]) -> pd.DataFrame:
        """
        Ingest roster/player information.

        Args:
            seasons: List of seasons

        Returns:
            DataFrame with roster data
        """
        logger.info(f"Ingesting roster data for seasons: {seasons}")

        try:
            rosters = nfl.import_rosters(years=seasons)

            rosters.to_sql("rosters", self.engine, if_exists="replace", index=False)

            output_path = self.data_dir / "rosters.csv"
            rosters.to_csv(output_path, index=False)

            logger.info(f"Ingested {len(rosters)} roster records. Saved to {output_path}")
            return rosters

        except Exception as e:
            logger.exception(f"Failed to ingest roster data: {e}")
            raise

    def ingest_schedule(self, seasons: List[int]) -> pd.DataFrame:
        """
        Ingest NFL schedule data.

        Args:
            seasons: List of seasons

        Returns:
            DataFrame with schedule
        """
        logger.info(f"Ingesting schedule for seasons: {seasons}")

        try:
            schedule = nfl.import_schedules(years=seasons)

            schedule.to_sql("schedules", self.engine, if_exists="replace", index=False)

            output_path = self.data_dir / "schedules.csv"
            schedule.to_csv(output_path, index=False)

            logger.info(f"Ingested {len(schedule)} schedule records. Saved to {output_path}")
            return schedule

        except Exception as e:
            logger.exception(f"Failed to ingest schedule: {e}")
            raise

    def ingest_next_gen_stats(self, seasons: List[int], stat_type: str = "passing") -> pd.DataFrame:
        """
        Ingest Next Gen Stats (advanced metrics).

        Args:
            seasons: List of seasons
            stat_type: Type of stats ('passing', 'rushing', 'receiving')

        Returns:
            DataFrame with Next Gen Stats
        """
        logger.info(f"Ingesting Next Gen Stats ({stat_type}) for seasons: {seasons}")

        try:
            ngs = nfl.import_ngs_data(stat_type=stat_type, years=seasons)

            table_name = f"ngs_{stat_type}"
            ngs.to_sql(table_name, self.engine, if_exists="replace", index=False)

            output_path = self.data_dir / f"ngs_{stat_type}.csv"
            ngs.to_csv(output_path, index=False)

            logger.info(
                f"Ingested {len(ngs)} Next Gen Stats ({stat_type}). Saved to {output_path}"
            )
            return ngs

        except Exception as e:
            logger.exception(f"Failed to ingest Next Gen Stats: {e}")
            raise

    def ingest_all(self, seasons: List[int]) -> None:
        """
        Run complete ingestion pipeline.

        Args:
            seasons: List of seasons to ingest
        """
        logger.info(f"Starting full ingestion for seasons: {seasons}")

        # Core data
        self.ingest_weekly_data(seasons)
        self.ingest_roster_data(seasons)
        self.ingest_schedule(seasons)

        # Advanced stats
        for stat_type in ["passing", "rushing", "receiving"]:
            try:
                self.ingest_next_gen_stats(seasons, stat_type)
            except Exception as e:
                logger.warning(f"Could not ingest {stat_type} NGS data: {e}")

        logger.info("✅ Full ingestion complete")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Ingest NFL data")
    parser.add_argument(
        "--seasons",
        type=int,
        nargs="+",
        default=[2023, 2024],
        help="Seasons to ingest (default: 2023 2024)",
    )
    parser.add_argument("--weeks", type=int, nargs="+", help="Specific weeks to ingest (optional)")

    args = parser.parse_args()

    ingestor = NFLDataIngestion()
    ingestor.ingest_all(seasons=args.seasons)
