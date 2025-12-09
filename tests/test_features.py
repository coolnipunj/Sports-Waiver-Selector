"""Tests for feature engineering."""
import pandas as pd
import pytest

from pipelines.etl.feature_engineering import FeatureEngineer


def test_rolling_features():
    """Test rolling feature computation."""
    # Create mock data
    df = pd.DataFrame({
        'player_id': ['P1'] * 10,
        'season': [2024] * 10,
        'week': list(range(1, 11)),
        'fantasy_points_ppr': [10, 12, 15, 8, 20, 18, 14, 16, 19, 17],
    })

    engineer = FeatureEngineer()
    result = engineer.compute_rolling_features(df, windows=[4])

    assert 'avg_fantasy_points_l4' in result.columns
    assert 'std_fantasy_points_l4' in result.columns
    
    # Check last row has correct 4-week average
    last_avg = result.iloc[-1]['avg_fantasy_points_l4']
    expected_avg = (16 + 19 + 17 + 14) / 4  # Last 4 weeks
    # Allow some tolerance due to rolling window
    assert abs(last_avg - expected_avg) < 2


def test_trend_features():
    """Test trend feature computation."""
    df = pd.DataFrame({
        'player_id': ['P1'] * 5,
        'season': [2024] * 5,
        'week': [1, 2, 3, 4, 5],
        'fantasy_points_ppr': [10, 12, 14, 16, 18],  # Upward trend
    })

    engineer = FeatureEngineer()
    result = engineer.compute_trend_features(df)

    assert 'fantasy_points_change' in result.columns
    assert 'trend_fantasy_points' in result.columns
    
    # Upward trend should be positive
    trend = result.iloc[-1]['trend_fantasy_points']
    assert trend > 0


def test_target_variable_creation():
    """Test target variable creation."""
    df = pd.DataFrame({
        'player_id': ['P1'] * 5,
        'season': [2024] * 5,
        'week': [1, 2, 3, 4, 5],
        'fantasy_points_ppr': [10, 12, 14, 16, 18],
    })

    engineer = FeatureEngineer()
    result = engineer.create_target_variable(df)

    assert 'target_fantasy_points' in result.columns
    
    # First row's target should be second row's fantasy points
    assert result.iloc[0]['target_fantasy_points'] == 12
    
    # Last row should have NaN target (no next week)
    assert pd.isna(result.iloc[-1]['target_fantasy_points'])
