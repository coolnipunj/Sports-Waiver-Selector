"""Drift detection using Evidently."""
import logging
from datetime import datetime
from typing import Dict, List

import pandas as pd
from evidently.metric_preset import DataDriftPreset
from evidently.report import Report
from sqlalchemy.orm import Session

from services.api.database import DriftCheck

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DriftDetector:
    """Detect data and prediction drift."""

    def __init__(self):
        """Initialize drift detector."""
        pass

    def compute_psi(
        self, reference: pd.Series, current: pd.Series, bins: int = 10
    ) -> float:
        """
        Compute Population Stability Index (PSI).

        Args:
            reference: Reference distribution
            current: Current distribution
            bins: Number of bins for discretization

        Returns:
            PSI value
        """
        # Discretize into bins
        breakpoints = pd.qcut(reference, bins, duplicates="drop", retbins=True)[1]

        ref_counts = pd.cut(reference, bins=breakpoints, duplicates="drop").value_counts()
        curr_counts = pd.cut(current, bins=breakpoints, duplicates="drop").value_counts()

        ref_pct = ref_counts / len(reference)
        curr_pct = curr_counts / len(current)

        # PSI calculation
        psi = sum((curr_pct - ref_pct) * (curr_pct / ref_pct).apply(lambda x: 0 if x == 0 else pd.np.log(x)))

        return float(psi)

    def check_feature_drift(
        self,
        reference_df: pd.DataFrame,
        current_df: pd.DataFrame,
        feature_cols: List[str],
        threshold: float = 0.2,
    ) -> Dict[str, Dict]:
        """
        Check drift for each feature.

        Args:
            reference_df: Reference period data
            current_df: Current period data
            feature_cols: List of features to check
            threshold: PSI threshold for drift (0.2 = moderate drift)

        Returns:
            Dictionary of drift results per feature
        """
        logger.info(f"Checking drift for {len(feature_cols)} features...")

        results = {}

        for feature in feature_cols:
            if feature not in reference_df.columns or feature not in current_df.columns:
                continue

            ref_series = reference_df[feature].dropna()
            curr_series = current_df[feature].dropna()

            if len(ref_series) == 0 or len(curr_series) == 0:
                continue

            # Compute PSI
            psi = self.compute_psi(ref_series, curr_series)

            # Check if drift detected
            passed = psi < threshold

            results[feature] = {
                "psi": psi,
                "passed": passed,
                "status": "stable" if passed else "drift_detected",
                "ref_mean": float(ref_series.mean()),
                "curr_mean": float(curr_series.mean()),
                "ref_std": float(ref_series.std()),
                "curr_std": float(curr_series.std()),
            }

            if not passed:
                logger.warning(
                    f"⚠️  Drift detected in '{feature}': PSI={psi:.3f} (threshold={threshold})"
                )

        return results

    def check_drift_with_evidently(
        self, reference_df: pd.DataFrame, current_df: pd.DataFrame
    ) -> Report:
        """
        Run comprehensive drift detection with Evidently.

        Args:
            reference_df: Reference period data
            current_df: Current period data

        Returns:
            Evidently Report
        """
        logger.info("Running Evidently drift detection...")

        report = Report(metrics=[DataDriftPreset()])
        report.run(reference_data=reference_df, current_data=current_df)

        return report

    def log_drift_checks(
        self, db: Session, week: int, drift_results: Dict[str, Dict]
    ) -> None:
        """
        Log drift check results to database.

        Args:
            db: Database session
            week: Week number
            drift_results: Drift results dictionary
        """
        logger.info(f"Logging drift checks for week {week}...")

        for feature, result in drift_results.items():
            check = DriftCheck(
                week=week,
                feature_name=feature,
                psi=result["psi"],
                bucket_stats={
                    "ref_mean": result["ref_mean"],
                    "curr_mean": result["curr_mean"],
                    "ref_std": result["ref_std"],
                    "curr_std": result["curr_std"],
                },
                passed=result["passed"],
            )
            db.add(check)

        db.commit()
        logger.info(f"Logged {len(drift_results)} drift checks")


if __name__ == "__main__":
    # Example usage
    detector = DriftDetector()

    # Mock data
    reference_df = pd.DataFrame(
        {
            "feature1": pd.np.random.normal(10, 2, 1000),
            "feature2": pd.np.random.normal(5, 1, 1000),
        }
    )

    # Current data with drift in feature1
    current_df = pd.DataFrame(
        {
            "feature1": pd.np.random.normal(12, 2, 1000),  # Mean shifted
            "feature2": pd.np.random.normal(5, 1, 1000),  # No drift
        }
    )

    results = detector.check_feature_drift(
        reference_df, current_df, feature_cols=["feature1", "feature2"]
    )

    print("\nDrift Detection Results:")
    for feature, result in results.items():
        print(f"  {feature}: PSI={result['psi']:.3f} - {result['status']}")
