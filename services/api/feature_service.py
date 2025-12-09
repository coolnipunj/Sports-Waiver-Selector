"""Feature service for fetching player features from Feast."""
import logging
from typing import List, Optional
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def _generate_nfl_roster_data() -> pd.DataFrame:
    """Generate comprehensive NFL roster data with realistic features."""
    np.random.seed(42)  # For reproducible results
    
    # NFL teams
    teams = [
        "ARI", "ATL", "BAL", "BUF", "CAR", "CHI", "CIN", "CLE", "DAL", "DEN",
        "DET", "GB", "HOU", "IND", "JAX", "KC", "LV", "LAC", "LAR", "MIA",
        "MIN", "NE", "NO", "NYG", "NYJ", "PHI", "PIT", "SF", "SEA", "TB",
        "TEN", "WAS"
    ]
    
    # Create realistic player data
    players = []
    player_id = 1
    
    for team in teams:
        # QBs (3 per team)
        for i in range(3):
            tier = "starter" if i == 0 else "backup" if i == 1 else "third"
            base_points = 18.5 if tier == "starter" else 8.2 if tier == "backup" else 3.1
            players.append({
                "player_id": f"{team}_QB_{player_id:03d}",
                "player_name": f"{team} QB{i+1}",
                "position": "QB",
                "team": team,
                "tier": tier,
                "base_points": base_points
            })
            player_id += 1
            
        # RBs (6 per team)
        for i in range(6):
            tier = "rb1" if i == 0 else "rb2" if i == 1 else "backup"
            base_points = 14.8 if tier == "rb1" else 9.4 if tier == "rb2" else 4.2
            players.append({
                "player_id": f"{team}_RB_{player_id:03d}",
                "player_name": f"{team} RB{i+1}",
                "position": "RB", 
                "team": team,
                "tier": tier,
                "base_points": base_points
            })
            player_id += 1
            
        # WRs (8 per team)
        for i in range(8):
            tier = "wr1" if i == 0 else "wr2" if i == 1 else "wr3" if i == 2 else "depth"
            base_points = 13.6 if tier == "wr1" else 10.1 if tier == "wr2" else 7.8 if tier == "wr3" else 3.9
            players.append({
                "player_id": f"{team}_WR_{player_id:03d}",
                "player_name": f"{team} WR{i+1}",
                "position": "WR",
                "team": team,
                "tier": tier,
                "base_points": base_points
            })
            player_id += 1
            
        # TEs (4 per team)
        for i in range(4):
            tier = "te1" if i == 0 else "te2" if i == 1 else "depth"
            base_points = 9.7 if tier == "te1" else 5.2 if tier == "te2" else 2.1
            players.append({
                "player_id": f"{team}_TE_{player_id:03d}",
                "player_name": f"{team} TE{i+1}",
                "position": "TE",
                "team": team,
                "tier": tier,
                "base_points": base_points
            })
            player_id += 1
    
    df = pd.DataFrame(players)
    
    # Add realistic features with some variance
    df["avg_fantasy_points_l4"] = df["base_points"] + np.random.normal(0, 2.5, len(df))
    df["avg_fantasy_points_l4"] = np.maximum(df["avg_fantasy_points_l4"], 0)  # No negative points
    
    df["std_fantasy_points_l4"] = np.random.uniform(1.5, 6.0, len(df))
    df["trend_fantasy_points"] = np.random.normal(0, 1.2, len(df))
    
    # Position-specific features
    df["targets_per_game"] = np.where(
        df["position"].isin(["WR", "TE"]), 
        np.random.uniform(2.0, 12.0, len(df)), 
        np.nan
    )
    
    df["snap_share"] = np.random.uniform(0.15, 0.95, len(df))
    df["red_zone_touches"] = np.random.uniform(0.5, 4.0, len(df))
    
    # Matchup data
    opponents = np.random.choice(teams, len(df))
    df["opponent"] = opponents
    df["opponent_def_rank"] = np.random.randint(1, 33, len(df))
    df["vegas_implied_points"] = np.random.uniform(17.0, 31.0, len(df))
    
    # Roster percentages (waiver priority)
    df["roster_percent"] = np.where(
        df["tier"].isin(["starter", "rb1", "wr1", "te1"]),
        np.random.uniform(85, 99, len(df)),  # High-owned players
        np.random.uniform(1, 45, len(df))    # Waiver targets
    )
    
    return df


async def get_player_features(
    week: int, position: Optional[str] = None, player_ids: Optional[List[str]] = None
) -> pd.DataFrame:
    """
    Fetch player features from Feast feature store.

    Args:
        week: NFL week number
        position: Filter by position (optional)
        player_ids: Specific player IDs to fetch (optional)

    Returns:
        DataFrame with player features
    """
    # TODO: Implement Feast feature retrieval
    # For now, return comprehensive mock NFL roster data

    logger.info(f"Generating NFL roster features for week {week}, position: {position}")
    
    # Generate full NFL roster
    df = _generate_nfl_roster_data()
    
    # Apply filters
    if position and position.upper() != "ALL":
        df = df[df["position"] == position.upper()]
        logger.info(f"Filtered to {len(df)} {position} players")
    
    if player_ids:
        df = df[df["player_id"].isin(player_ids)]
        logger.info(f"Filtered to {len(df)} specific players")
    
    # Sort by roster percentage (lower = better waiver target)
    df = df.sort_values("roster_percent")
    
    logger.info(f"Returning {len(df)} players with features")
    return df
