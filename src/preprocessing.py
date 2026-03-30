"""
preprocessing.py - Data cleaning and feature engineering module.

Normalizes dates, handles missing values, and creates derived features
like mood scores, intensity, and seasonal labels.
"""

import logging

import numpy as np
import pandas as pd

AUDIO_FEATURES = [
    "danceability", "energy", "valence", "tempo", "loudness",
    "speechiness", "acousticness", "instrumentalness", "liveness",
    "key", "mode",
]

PITCH_CLASSES = {
    0: "C", 1: "C#", 2: "D", 3: "D#", 4: "E", 5: "F",
    6: "F#", 7: "G", 8: "G#", 9: "A", 10: "A#", 11: "B",
}

SEASONS = {
    1: "Winter", 2: "Winter", 3: "Spring", 4: "Spring",
    5: "Spring", 6: "Summer", 7: "Summer", 8: "Summer",
    9: "Fall", 10: "Fall", 11: "Fall", 12: "Winter",
}

logger = logging.getLogger(__name__)


def normalize_dates(df: pd.DataFrame) -> pd.DataFrame:
    """Convert date columns to datetime and extract year/month/season features.

    Args:
        df: Raw DataFrame with 'release_date' and 'date_added' columns.

    Returns:
        DataFrame with added temporal columns.
    """
    df = df.copy()

    df["release_date"] = pd.to_datetime(df["release_date"], errors="coerce")
    df["date_added"] = pd.to_datetime(df["date_added"], errors="coerce")

    df["release_year"] = df["release_date"].dt.year.astype("Int64")
    df["release_month"] = df["release_date"].dt.month.astype("Int64")
    df["added_year"] = df["date_added"].dt.year.astype("Int64")
    df["added_month"] = df["date_added"].dt.month.astype("Int64")
    df["added_quarter"] = df["date_added"].dt.quarter.astype("Int64")
    df["added_season"] = df["added_month"].map(SEASONS)

    logger.info("Normalized dates and extracted temporal features")
    return df


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Remove rows with missing track IDs or audio features.

    Coerces numeric columns to proper types before dropping NaNs.

    Args:
        df: DataFrame potentially containing missing values.

    Returns:
        Cleaned DataFrame with no missing audio feature data.
    """
    df = df.copy()

    numeric_cols = AUDIO_FEATURES + ["popularity", "duration_ms", "release_year"]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    missing_before = df.isnull().sum()
    missing_cols = missing_before[missing_before > 0]
    if not missing_cols.empty:
        logger.info("Missing values before cleanup:\n%s", missing_cols.to_string())

    df.dropna(subset=["track_id"], inplace=True)
    df.dropna(subset=AUDIO_FEATURES, inplace=True)

    logger.info("After cleanup: %d tracks remaining", len(df))
    return df


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create derived features from existing columns.

    Adds:
        - duration_s / duration_min: track length in seconds/minutes
        - mood_score: weighted combination of valence, energy, danceability
        - intensity: weighted combination of energy, loudness, tempo
        - key_mode: human-readable key + mode (e.g. "C Major")

    Args:
        df: DataFrame with original audio features.

    Returns:
        DataFrame with new derived columns.
    """
    df = df.copy()

    df["duration_s"] = df["duration_ms"] / 1000.0
    df["duration_min"] = df["duration_s"] / 60.0
    df["mood_score"] = df["valence"] * 0.5 + df["energy"] * 0.3 + df["danceability"] * 0.2
    df["intensity"] = df["energy"] * 0.4 + df["loudness"] * 0.3 + df["tempo"] * 0.3 / 200

    df["key_mode"] = df.apply(
        lambda r: f"{PITCH_CLASSES.get(int(r.get('key', -1)), 'N/A')} "
                  f"{'Major' if r.get('mode', 0) == 1 else 'Minor'}",
        axis=1,
    )

    logger.info("Added derived features")
    return df


def sort_and_reset(df: pd.DataFrame) -> pd.DataFrame:
    """Sort by date_added and reset the index.

    Args:
        df: DataFrame with a 'date_added' column.

    Returns:
        Sorted DataFrame with clean integer index.
    """
    df = df.copy()
    df.sort_values("date_added", ascending=True, inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


def preprocess(df: pd.DataFrame, output_path: str = "data/cleaned_data.csv") -> pd.DataFrame:
    """Run the full preprocessing pipeline.

    Pipeline: normalize dates -> handle missing -> derive features -> sort.

    Args:
        df: Raw DataFrame from data collection.
        output_path: Where to save the cleaned CSV.

    Returns:
        Fully preprocessed DataFrame.
    """
    logger.info("Starting preprocessing pipeline")
    df = normalize_dates(df)
    df = handle_missing_values(df)
    df = add_derived_features(df)
    df = sort_and_reset(df)

    df.to_csv(output_path, index=False)
    logger.info("Saved cleaned data to %s (%d tracks)", output_path, len(df))
    return df
