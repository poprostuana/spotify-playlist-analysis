"""
analysis.py - Statistical analysis, clustering, and insight extraction.

Provides core statistics (distributions, correlations), KMeans clustering
with auto-labeling, outlier detection, similarity search, temporal trends,
seasonal analysis, evolution comparison, and artist burst detection.
"""

import logging

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import pairwise_distances
from sklearn.preprocessing import StandardScaler

AUDIO_FEATURES = [
    "danceability", "energy", "valence", "tempo", "loudness",
    "speechiness", "acousticness", "instrumentalness", "liveness",
    "key", "mode",
]

logger = logging.getLogger(__name__)


def _scale_features(df: pd.DataFrame) -> np.ndarray:
    """Standard-scale the audio feature columns.

    Args:
        df: DataFrame with AUDIO_FEATURES columns.

    Returns:
        Scaled numpy array.
    """
    scaler = StandardScaler()
    return scaler.fit_transform(df[AUDIO_FEATURES])


def feature_distributions(df: pd.DataFrame) -> dict:
    """Compute descriptive statistics for all audio features.

    Args:
        df: Preprocessed DataFrame.

    Returns:
        Dict mapping feature names to their describe() statistics.
    """
    return df[AUDIO_FEATURES].describe().to_dict()


def feature_correlations(df: pd.DataFrame) -> pd.DataFrame:
    """Compute Pearson correlation matrix for audio features.

    Args:
        df: Preprocessed DataFrame.

    Returns:
        Correlation matrix as DataFrame.
    """
    return df[AUDIO_FEATURES].corr()


def top_artists(df: pd.DataFrame, n: int = 10) -> pd.Series:
    """Get the most frequent artists in the playlist.

    Handles multi-artist tracks by splitting on ', '.

    Args:
        df: DataFrame with an 'artists' column.
        n: Number of top artists to return.

    Returns:
        Series of artist name -> track count, sorted descending.
    """
    all_artists = df["artists"].str.split(", ").explode()
    return all_artists.value_counts().head(n)


def summary_statistics(df: pd.DataFrame) -> dict:
    """Compute a high-level summary of the playlist.

    Args:
        df: Preprocessed DataFrame.

    Returns:
        Dict with total tracks, unique artists, averages, date range, etc.
    """
    date_range = "N/A"
    if df["date_added"].notna().any():
        date_range = (
            f"{df['date_added'].min().strftime('%Y-%m-%d')} to "
            f"{df['date_added'].max().strftime('%Y-%m-%d')}"
        )

    most_common_key = "N/A"
    if "key_mode" in df.columns and len(df["key_mode"].mode()) > 0:
        most_common_key = df["key_mode"].mode().iloc[0]

    return {
        "total_tracks": len(df),
        "unique_artists": df["artists"].str.split(", ").explode().nunique(),
        "avg_release_year": round(float(df["release_year"].mean()), 1),
        "avg_popularity": round(float(df["popularity"].mean()), 1),
        "avg_duration_min": round(float(df["duration_min"].mean()), 2),
        "date_range_added": date_range,
        "most_common_key": most_common_key,
        "feature_means": {f: round(float(df[f].mean()), 3) for f in AUDIO_FEATURES},
    }


def cluster_songs(df: pd.DataFrame, n_clusters: int = 4) -> tuple[pd.DataFrame, dict]:
    """Cluster songs using KMeans on scaled audio features.

    Auto-labels each cluster based on its centroid profile (e.g.
    "high energy upbeat", "somber moody").

    Args:
        df: Preprocessed DataFrame.
        n_clusters: Number of clusters.

    Returns:
        Tuple of (DataFrame with cluster labels, dict of cluster profiles).
    """
    scaled = _scale_features(df)
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(scaled)

    df = df.copy()
    df["cluster"] = clusters

    profiles = {}
    for c in range(n_clusters):
        mask = df["cluster"] == c
        profile = df.loc[mask, AUDIO_FEATURES].mean()
        label = _label_cluster(profile)
        profiles[c] = {
            "label": label,
            "size": int(mask.sum()),
            "profile": profile.to_dict(),
            "top_tracks": df.loc[mask, ["track_name", "artists"]].head(5).to_dict("records"),
        }
        df.loc[mask, "cluster_label"] = label

    logger.info("Clustered into %d groups: %s", n_clusters,
                {c: p["label"] for c, p in profiles.items()})
    return df, profiles


def _label_cluster(profile: pd.Series) -> str:
    """Assign a human-readable label to a cluster based on feature means."""
    e = float(profile.get("energy", 0.5))
    v = float(profile.get("valence", 0.5))
    a = float(profile.get("acousticness", 0.5))
    d = float(profile.get("danceability", 0.5))
    t = float(profile.get("tempo", 120))
    ins = float(profile.get("instrumentalness", 0))

    if e > 0.7 and v > 0.6:
        return "high energy upbeat"
    if e > 0.7 and v <= 0.5:
        return "intense dark"
    if a > 0.5 and v <= 0.5:
        return "melancholic acoustic"
    if a > 0.5 and v > 0.5:
        return "warm acoustic"
    if d > 0.7 and t > 120:
        return "dance floor"
    if v < 0.35:
        return "somber moody"
    if v > 0.7:
        return "bright cheerful"
    if ins > 0.5:
        return "atmospheric instrumental"
    return "balanced mainstream"


def find_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """Find tracks that are statistically unusual compared to the rest.

    Uses Euclidean distance from the mean in scaled feature space;
    marks the top 5% most distant as outliers.

    Args:
        df: Preprocessed DataFrame.

    Returns:
        DataFrame of outlier tracks with a 'distance' column.
    """
    scaled = _scale_features(df)
    mean_vec = scaled.mean(axis=0)
    distances = np.sqrt(((scaled - mean_vec) ** 2).sum(axis=1))

    threshold = np.percentile(distances, 95)
    mask = distances > threshold

    result = df.loc[mask, ["track_name", "artists"] + AUDIO_FEATURES].copy()
    result["distance"] = distances[mask]
    result.sort_values("distance", ascending=False, inplace=True)

    logger.info("Found %d outlier tracks", len(result))
    return result


def find_similar_pairs(df: pd.DataFrame, top_n: int = 10) -> list[dict]:
    """Find the most similar pairs of songs in the playlist.

    Uses Euclidean distance in scaled feature space.

    Args:
        df: Preprocessed DataFrame.
        top_n: Number of pairs to return.

    Returns:
        List of dicts with song_a, song_b, and distance.
    """
    scaled = _scale_features(df)
    dist_matrix = pairwise_distances(scaled, metric="euclidean")
    np.fill_diagonal(dist_matrix, np.inf)

    pairs = []
    for i in range(len(df)):
        j = int(dist_matrix[i].argmin())
        pairs.append((i, j, float(dist_matrix[i, j])))

    pairs.sort(key=lambda x: x[2])
    seen = set()
    unique = []
    for i, j, d in pairs:
        key = tuple(sorted([i, j]))
        if key not in seen:
            seen.add(key)
            unique.append({"song_a": f"{df.iloc[i]['track_name']} ({df.iloc[i]['artists']})",
                           "song_b": f"{df.iloc[j]['track_name']} ({df.iloc[j]['artists']})",
                           "distance": round(d, 3)})
        if len(unique) >= top_n:
            break

    return unique


def temporal_trends(df: pd.DataFrame) -> dict:
    """Analyze how audio features change over time.

    Computes monthly averages and 3-month rolling means.

    Args:
        df: Preprocessed DataFrame with 'date_added' column.

    Returns:
        Dict with 'monthly_features' and 'monthly_rolling' DataFrames.
    """
    if not df["date_added"].notna().any():
        return {}

    monthly = df.set_index("date_added").resample("ME")[AUDIO_FEATURES].mean()
    rolling = monthly.rolling(window=3, min_periods=1).mean()

    return {"monthly_features": monthly, "monthly_rolling": rolling}


def seasonal_analysis(df: pd.DataFrame) -> dict:
    """Compare audio features across seasons.

    Args:
        df: Preprocessed DataFrame with 'added_season' column.

    Returns:
        Dict with 'seasonal_means' DataFrame.
    """
    season_order = ["Winter", "Spring", "Summer", "Fall"]
    seasonal = df.groupby("added_season")[["energy", "valence", "danceability", "tempo"]].mean()
    seasonal = seasonal.reindex([s for s in season_order if s in seasonal.index])
    return {"seasonal_means": seasonal}


def evolution_analysis(df: pd.DataFrame) -> dict:
    """Compare the first 20% of added songs vs the last 20%.

    Args:
        df: Preprocessed DataFrame sorted by date_added.

    Returns:
        Dict with comparison details and per-feature changes.
    """
    n = len(df)
    split = max(1, n // 5)

    early = df.head(split)
    late = df.tail(split)

    comparison = {}
    for feat in AUDIO_FEATURES:
        early_mean = float(early[feat].mean())
        late_mean = float(late[feat].mean())
        diff = late_mean - early_mean
        comparison[feat] = {
            "early_mean": round(early_mean, 3),
            "late_mean": round(late_mean, 3),
            "change": round(diff, 3),
            "direction": "increased" if diff > 0 else "decreased",
        }

    early_period = "N/A"
    late_period = "N/A"
    if early["date_added"].notna().any():
        early_period = f"{early['date_added'].min()} to {early['date_added'].max()}"
    if late["date_added"].notna().any():
        late_period = f"{late['date_added'].min()} to {late['date_added'].max()}"

    return {
        "comparison": comparison,
        "early_period": early_period,
        "late_period": late_period,
        "early_size": len(early),
        "late_size": len(late),
    }


def artist_burst_analysis(df: pd.DataFrame) -> dict:
    """Detect artists whose songs were added in rapid bursts.

    An artist is considered "burst" if their minimum gap between
    additions is 3 days or fewer.

    Args:
        df: Preprocessed DataFrame.

    Returns:
        Dict mapping artist name -> burst metrics.
    """
    exploded = df.assign(artist=df["artists"].str.split(", ")).explode("artist")
    counts = exploded["artist"].value_counts()
    frequent = counts[counts >= 2].index.tolist()

    bursts = {}
    for artist in frequent[:15]:
        artist_df = exploded[exploded["artist"] == artist].sort_values("date_added")
        dates = artist_df["date_added"].dropna().tolist()

        if len(dates) >= 2:
            gaps = [(dates[i + 1] - dates[i]).days for i in range(len(dates) - 1)]
            avg_gap = sum(gaps) / len(gaps)
            min_gap = min(gaps)
            bursts[artist] = {
                "count": int(counts[artist]),
                "avg_gap_days": round(avg_gap, 1),
                "min_gap_days": min_gap,
                "is_burst": min_gap <= 3,
            }

    return bursts


def compute_pca(df: pd.DataFrame, n_components: int = 2) -> tuple[np.ndarray, pd.DataFrame, np.ndarray]:
    """Reduce audio features to 2D via PCA for visualization.

    Args:
        df: Preprocessed DataFrame.
        n_components: Number of PCA components.

    Returns:
        Tuple of (components array, loadings DataFrame, explained variance ratios).
    """
    scaled = _scale_features(df)
    pca = PCA(n_components=n_components)
    components = pca.fit_transform(scaled)

    loadings = pd.DataFrame(
        pca.components_.T,
        columns=[f"PC{i + 1}" for i in range(n_components)],
        index=AUDIO_FEATURES,
    )

    explained = pca.explained_variance_ratio_
    logger.info("PCA: %.1f%% + %.1f%% = %.1f%% variance explained",
                explained[0] * 100, explained[1] * 100, sum(explained) * 100)

    return components, loadings, explained


def run_full_analysis(df: pd.DataFrame) -> dict:
    """Run the complete analysis pipeline and return all results.

    Args:
        df: Preprocessed DataFrame.

    Returns:
        Dict containing all analysis results: core stats, clustering,
        temporal trends, seasonal, evolution, outliers, similarity,
        artist bursts, and PCA projections.
    """
    logger.info("Running full analysis pipeline")

    df_clustered, cluster_profiles = cluster_songs(df)
    components, pca_loadings, pca_explained = compute_pca(df_clustered)

    df_clustered["pca_x"] = components[:, 0]
    df_clustered["pca_y"] = components[:, 1]

    return {
        "df": df_clustered,
        "summary": summary_statistics(df),
        "distributions": feature_distributions(df),
        "correlations": feature_correlations(df),
        "top_artists": top_artists(df),
        "cluster_profiles": cluster_profiles,
        "pca_loadings": pca_loadings,
        "pca_explained": pca_explained,
        "temporal_trends": temporal_trends(df),
        "seasonal": seasonal_analysis(df),
        "outliers": find_outliers(df),
        "similar_pairs": find_similar_pairs(df),
        "evolution": evolution_analysis(df),
        "artist_bursts": artist_burst_analysis(df),
    }
