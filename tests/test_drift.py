"""Tests for drift detection."""
import numpy as np
import pandas as pd
import pytest

from monitoring.drift_detection import DriftDetector


def test_psi_no_drift():
    """Test PSI when there's no drift."""
    detector = DriftDetector()
    
    # Same distribution
    reference = pd.Series(np.random.normal(10, 2, 1000))
    current = pd.Series(np.random.normal(10, 2, 1000))
    
    psi = detector.compute_psi(reference, current, bins=10)
    
    # PSI should be low (< 0.1 = no drift)
    assert psi < 0.15


def test_psi_with_drift():
    """Test PSI when there's significant drift."""
    detector = DriftDetector()
    
    # Different distributions
    reference = pd.Series(np.random.normal(10, 2, 1000))
    current = pd.Series(np.random.normal(15, 2, 1000))  # Mean shifted
    
    psi = detector.compute_psi(reference, current, bins=10)
    
    # PSI should be high (> 0.2 = drift detected)
    assert psi > 0.2


def test_feature_drift_detection():
    """Test feature drift detection across multiple features."""
    detector = DriftDetector()
    
    reference_df = pd.DataFrame({
        'feature1': np.random.normal(10, 2, 1000),
        'feature2': np.random.normal(5, 1, 1000),
    })
    
    current_df = pd.DataFrame({
        'feature1': np.random.normal(12, 2, 1000),  # Drift in feature1
        'feature2': np.random.normal(5, 1, 1000),   # No drift in feature2
    })
    
    results = detector.check_feature_drift(
        reference_df, current_df, 
        feature_cols=['feature1', 'feature2'],
        threshold=0.2
    )
    
    assert 'feature1' in results
    assert 'feature2' in results
    
    # Feature1 should show drift
    assert not results['feature1']['passed']
    
    # Feature2 should be stable
    assert results['feature2']['passed']
