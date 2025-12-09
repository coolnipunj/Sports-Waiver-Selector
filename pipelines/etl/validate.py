"""Data validation with Great Expectations."""
import logging
from pathlib import Path
from typing import Dict, List

import great_expectations as gx
import pandas as pd
from great_expectations.checkpoint import Checkpoint
from great_expectations.core.batch import RuntimeBatchRequest

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataValidator:
    """Validate data quality using Great Expectations."""

    def __init__(self, ge_root_dir: str = "./data/ge"):
        """Initialize Great Expectations context."""
        self.ge_root_dir = Path(ge_root_dir)
        self.ge_root_dir.mkdir(parents=True, exist_ok=True)

        # Initialize GE context
        self.context = gx.get_context()

    def create_weekly_stats_suite(self) -> None:
        """Create expectation suite for weekly stats data."""
        suite_name = "weekly_stats_suite"

        # Create or get suite
        suite = self.context.add_expectation_suite(
            expectation_suite_name=suite_name, overwrite_existing=True
        )

        # Define expectations (data contracts)
        expectations = [
            # Required columns
            {
                "expectation_type": "expect_table_columns_to_match_set",
                "kwargs": {
                    "column_set": [
                        "player_id",
                        "player_name",
                        "position",
                        "team",
                        "week",
                        "season",
                        "fantasy_points",
                        "fantasy_points_ppr",
                    ]
                },
            },
            # No nulls in critical columns
            {
                "expectation_type": "expect_column_values_to_not_be_null",
                "kwargs": {"column": "player_id"},
            },
            {
                "expectation_type": "expect_column_values_to_not_be_null",
                "kwargs": {"column": "week"},
            },
            {
                "expectation_type": "expect_column_values_to_not_be_null",
                "kwargs": {"column": "season"},
            },
            # Valid ranges
            {
                "expectation_type": "expect_column_values_to_be_between",
                "kwargs": {"column": "week", "min_value": 1, "max_value": 18},
            },
            {
                "expectation_type": "expect_column_values_to_be_between",
                "kwargs": {"column": "fantasy_points", "min_value": 0, "max_value": 100},
            },
            # Valid categorical values
            {
                "expectation_type": "expect_column_values_to_be_in_set",
                "kwargs": {
                    "column": "position",
                    "value_set": ["QB", "RB", "WR", "TE", "K", "DEF"],
                },
            },
            # Statistical properties
            {
                "expectation_type": "expect_column_mean_to_be_between",
                "kwargs": {"column": "fantasy_points", "min_value": 5, "max_value": 20},
            },
        ]

        for exp_config in expectations:
            suite.add_expectation(**exp_config)

        logger.info(f"Created expectation suite: {suite_name}")

    def validate_dataframe(self, df: pd.DataFrame, suite_name: str = "weekly_stats_suite") -> Dict:
        """
        Validate a DataFrame against an expectation suite.

        Args:
            df: DataFrame to validate
            suite_name: Name of expectation suite

        Returns:
            Validation results dictionary
        """
        logger.info(f"Validating dataframe with suite: {suite_name}")

        # Create batch request
        batch_request = RuntimeBatchRequest(
            datasource_name="pandas_datasource",
            data_connector_name="default_runtime_data_connector",
            data_asset_name="validation_data",
            runtime_parameters={"batch_data": df},
            batch_identifiers={"default_identifier_name": "default_identifier"},
        )

        # Run validation
        checkpoint_config = {
            "name": f"{suite_name}_checkpoint",
            "config_version": 1.0,
            "class_name": "SimpleCheckpoint",
            "run_name_template": "%Y%m%d-%H%M%S",
        }

        checkpoint = Checkpoint(**checkpoint_config)
        results = checkpoint.run(
            validations=[
                {
                    "batch_request": batch_request,
                    "expectation_suite_name": suite_name,
                }
            ]
        )

        success = results["success"]
        statistics = results.statistics

        logger.info(
            f"Validation {'PASSED' if success else 'FAILED'}: "
            f"{statistics['successful_expectations']}/{statistics['evaluated_expectations']} expectations met"
        )

        if not success:
            logger.error("Validation failures detected!")
            for result in results.run_results.values():
                for validation_result in result["validation_result"]["results"]:
                    if not validation_result["success"]:
                        logger.error(
                            f"  ❌ {validation_result['expectation_config']['expectation_type']}: "
                            f"{validation_result.get('exception_info', {}).get('exception_message', 'Failed')}"
                        )

        return {
            "success": success,
            "statistics": statistics,
            "results": results,
        }


def validate_weekly_stats(csv_path: str) -> bool:
    """
    Validate weekly stats CSV file.

    Args:
        csv_path: Path to CSV file

    Returns:
        True if validation passed
    """
    logger.info(f"Validating weekly stats from: {csv_path}")

    df = pd.read_csv(csv_path)

    validator = DataValidator()
    validator.create_weekly_stats_suite()

    results = validator.validate_dataframe(df, suite_name="weekly_stats_suite")

    return results["success"]


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Validate NFL data")
    parser.add_argument(
        "--data-path",
        type=str,
        default="./data/raw/weekly_stats.csv",
        help="Path to data file",
    )

    args = parser.parse_args()

    success = validate_weekly_stats(args.data_path)
    exit(0 if success else 1)
