"""
visualization.py - Chart generation module.

Creates clean, minimal visualizations with a modern aesthetic.
All charts are saved as high-resolution PNGs to output/charts/.
"""

import logging

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

AUDIO_FEATURES = [
    "danceability", "energy", "valence", "tempo", "loudness",
    "speechiness", "acousticness", "instrumentalness", "liveness",
    "key", "mode",
]

PALETTE = [
    "#636EFA", "#EF553B", "#00CC96", "#AB63FA", "#FFA15A",
    "#19D3F3", "#FF6692", "#B6E880", "#FF97FF", "#FECB52",
]

BG = "#FAFAFA"
TEXT = "#333333"
GRID = "#E0E0E0"

logger = logging.getLogger(__name__)


def _setup_style():
    """Apply global matplotlib style settings."""
    plt.rcParams.update({
        "figure.facecolor": BG,
        "axes.facecolor": BG,
        "axes.edgecolor": GRID,
        "text.color": TEXT,
        "axes.labelcolor": TEXT,
        "xtick.color": TEXT,
        "ytick.color": TEXT,
        "grid.color": GRID,
        "grid.alpha": 0.5,
        "font.family": "sans-serif",
        "font.size": 11,
        "axes.titlesize": 14,
        "axes.labelsize": 12,
    })


def _save(fig: plt.Figure, path: str) -> str:
    """Save a figure to disk and close it."""
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    logger.info("Saved chart: %s", path)
    return path


def plot_feature_distributions(df: pd.DataFrame, output_dir: str = "output/charts") -> list[str]:
    """Create histograms with KDE for key audio features.

    Args:
        df: Preprocessed DataFrame.
        output_dir: Directory to save charts.

    Returns:
        List of saved file paths.
    """
    _setup_style()
    targets = ["energy", "valence", "danceability", "tempo", "acousticness", "speechiness"]
    features = [f for f in targets if f in df.columns]

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for i, feat in enumerate(features):
        ax = axes.flat[i]
        sns.histplot(df[feat], bins=20, ax=ax, color=PALETTE[i], alpha=0.7, edgecolor="white", kde=True)
        ax.set_title(feat.capitalize(), fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.grid(axis="y", alpha=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    for j in range(len(features), 6):
        axes.flat[j].set_visible(False)

    fig.suptitle("Audio Feature Distributions", fontsize=16, fontweight="bold", y=1.02)
    fig.tight_layout()
    return [_save(fig, f"{output_dir}/01_feature_distributions.png")]


def plot_correlation_heatmap(corr: pd.DataFrame, output_dir: str = "output/charts") -> list[str]:
    """Create a lower-triangle correlation heatmap.

    Args:
        corr: Correlation matrix DataFrame.
        output_dir: Directory to save charts.

    Returns:
        List of saved file paths.
    """
    _setup_style()
    fig, ax = plt.subplots(figsize=(10, 8))
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(
        corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
        center=0, vmin=-1, vmax=1, ax=ax, square=True,
        linewidths=0.5, linecolor="white",
        cbar_kws={"shrink": 0.8, "label": "Correlation"},
    )
    ax.set_title("Feature Correlation Matrix", fontsize=16, fontweight="bold", pad=20)
    fig.tight_layout()
    return [_save(fig, f"{output_dir}/02_correlation_heatmap.png")]


def plot_top_artists(artists: pd.Series, output_dir: str = "output/charts") -> list[str]:
    """Create a horizontal bar chart of most frequent artists.

    Args:
        artists: Series of artist name -> track count.
        output_dir: Directory to save charts.

    Returns:
        List of saved file paths.
    """
    _setup_style()
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = PALETTE[:len(artists)]
    bars = ax.barh(range(len(artists)), artists.values, color=colors, alpha=0.8, edgecolor="white")

    ax.set_yticks(range(len(artists)))
    ax.set_yticklabels(artists.index)
    ax.invert_yaxis()
    ax.set_xlabel("Number of Tracks")
    ax.set_title("Most Frequent Artists", fontsize=16, fontweight="bold", pad=15)
    ax.grid(axis="x", alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for bar, val in zip(bars, artists.values):
        ax.text(bar.get_width() + 0.1, bar.get_y() + bar.get_height() / 2, str(val), va="center", fontsize=10)

    fig.tight_layout()
    return [_save(fig, f"{output_dir}/03_top_artists.png")]


def plot_temporal_trends(trends: dict, output_dir: str = "output/charts") -> list[str]:
    """Plot audio feature trends over time with rolling averages.

    Args:
        trends: Dict from analysis.temporal_trends() with 'monthly_features'.
        output_dir: Directory to save charts.

    Returns:
        List of saved file paths.
    """
    _setup_style()
    monthly = trends.get("monthly_features")
    if monthly is None or monthly.empty:
        return []

    features = ["energy", "valence", "danceability", "tempo"]
    fig, axes = plt.subplots(2, 2, figsize=(14, 8))

    for i, feat in enumerate(features):
        if feat not in monthly.columns:
            continue
        ax = axes.flat[i]
        ax.plot(monthly.index, monthly[feat], color=PALETTE[i], linewidth=1.5, alpha=0.8)
        rolling = monthly[feat].rolling(3, min_periods=1).mean()
        ax.plot(monthly.index, rolling, color=PALETTE[i], linewidth=2.5, linestyle="--", alpha=0.9)
        ax.set_title(feat.capitalize(), fontweight="bold")
        ax.grid(axis="y", alpha=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(axis="x", rotation=30)

    fig.suptitle("Feature Trends Over Time (solid = monthly, dashed = rolling)", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    return [_save(fig, f"{output_dir}/04_temporal_trends.png")]


def plot_cluster_visualization(df: pd.DataFrame, profiles: dict, output_dir: str = "output/charts") -> list[str]:
    """Scatter plot of song clusters in PCA space.

    Args:
        df: DataFrame with 'pca_x', 'pca_y', 'cluster', 'cluster_label' columns.
        profiles: Cluster profile dict from analysis.cluster_songs().
        output_dir: Directory to save charts.

    Returns:
        List of saved file paths.
    """
    _setup_style()
    if "pca_x" not in df.columns:
        return []

    fig, ax = plt.subplots(figsize=(12, 8))
    clusters = sorted(df["cluster"].unique())

    for i, c in enumerate(clusters):
        mask = df["cluster"] == c
        label = profiles.get(c, {}).get("label", f"Cluster {c}")
        ax.scatter(
            df.loc[mask, "pca_x"], df.loc[mask, "pca_y"],
            c=PALETTE[i % len(PALETTE)], label=f"{label} (n={mask.sum()})",
            alpha=0.7, s=60, edgecolors="white", linewidth=0.5,
        )

    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title("Song Clusters (PCA Projection)", fontsize=16, fontweight="bold", pad=15)
    ax.legend(frameon=True, fancybox=True, shadow=False, fontsize=9)
    ax.grid(alpha=0.2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return [_save(fig, f"{output_dir}/05_cluster_visualization.png")]


def plot_evolution_comparison(evolution: dict, output_dir: str = "output/charts") -> list[str]:
    """Bar chart comparing early vs late playlist additions.

    Args:
        evolution: Dict from analysis.evolution_analysis().
        output_dir: Directory to save charts.

    Returns:
        List of saved file paths.
    """
    _setup_style()
    comparison = evolution["comparison"]
    features = list(comparison.keys())
    early = [comparison[f]["early_mean"] for f in features]
    late = [comparison[f]["late_mean"] for f in features]

    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(features))
    width = 0.35

    ax.bar(x - width / 2, early, width, label="First 20% (Early)", color=PALETTE[0], alpha=0.8, edgecolor="white")
    ax.bar(x + width / 2, late, width, label="Last 20% (Late)", color=PALETTE[1], alpha=0.8, edgecolor="white")

    ax.set_xticks(x)
    ax.set_xticklabels([f.capitalize() for f in features], rotation=45, ha="right")
    ax.set_ylabel("Mean Value")
    ax.set_title(f"Playlist Evolution: Early vs Late\n({evolution.get('early_period', 'N/A')} vs {evolution.get('late_period', 'N/A')})",
                 fontsize=14, fontweight="bold", pad=15)
    ax.legend(frameon=True, fancybox=True)
    ax.grid(axis="y", alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return [_save(fig, f"{output_dir}/06_evolution_comparison.png")]


def plot_seasonal_patterns(seasonal: dict, output_dir: str = "output/charts") -> list[str]:
    """Grouped bar chart of features by season.

    Args:
        seasonal: Dict from analysis.seasonal_analysis().
        output_dir: Directory to save charts.

    Returns:
        List of saved file paths.
    """
    _setup_style()
    means = seasonal.get("seasonal_means")
    if means is None or means.empty:
        return []

    features = ["energy", "valence", "danceability"]
    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(means.index))
    width = 0.25

    for i, feat in enumerate(features):
        if feat in means.columns:
            ax.bar(x + i * width, means[feat], width, label=feat.capitalize(), color=PALETTE[i], alpha=0.8, edgecolor="white")

    ax.set_xticks(x + width)
    ax.set_xticklabels(means.index)
    ax.set_ylabel("Mean Value")
    ax.set_title("Seasonal Mood Patterns", fontsize=16, fontweight="bold", pad=15)
    ax.legend(frameon=True)
    ax.grid(axis="y", alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return [_save(fig, f"{output_dir}/07_seasonal_patterns.png")]


def plot_mood_energy_scatter(df: pd.DataFrame, output_dir: str = "output/charts") -> list[str]:
    """Scatter plot of valence vs energy, colored by cluster.

    Args:
        df: DataFrame with cluster_label, valence, energy columns.
        output_dir: Directory to save charts.

    Returns:
        List of saved file paths.
    """
    _setup_style()
    fig, ax = plt.subplots(figsize=(10, 8))

    if "cluster_label" in df.columns:
        for i, c in enumerate(sorted(df["cluster"].unique())):
            mask = df["cluster"] == c
            ax.scatter(
                df.loc[mask, "valence"], df.loc[mask, "energy"],
                c=PALETTE[i % len(PALETTE)], alpha=0.6, s=50,
                label=df.loc[mask, "cluster_label"].iloc[0],
                edgecolors="white", linewidth=0.3,
            )
    else:
        ax.scatter(df["valence"], df["energy"], c=PALETTE[0], alpha=0.6, s=50, edgecolors="white", linewidth=0.3)

    ax.set_xlabel("Valence (Happiness)")
    ax.set_ylabel("Energy")
    ax.set_title("Mood-Energy Landscape", fontsize=16, fontweight="bold", pad=15)
    ax.legend(frameon=True, fontsize=8)
    ax.grid(alpha=0.2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return [_save(fig, f"{output_dir}/08_mood_energy_scatter.png")]


def generate_all_charts(results: dict, output_dir: str = "output/charts") -> list[str]:
    """Generate all visualizations from analysis results.

    Args:
        results: Dict from analysis.run_full_analysis().
        output_dir: Directory to save charts.

    Returns:
        List of all saved file paths.
    """
    _setup_style()
    df = results["df"]
    paths = []

    paths.extend(plot_feature_distributions(df, output_dir))
    paths.extend(plot_correlation_heatmap(results["correlations"], output_dir))
    paths.extend(plot_top_artists(results["top_artists"], output_dir))

    if results.get("temporal_trends"):
        paths.extend(plot_temporal_trends(results["temporal_trends"], output_dir))

    paths.extend(plot_cluster_visualization(df, results["cluster_profiles"], output_dir))
    paths.extend(plot_evolution_comparison(results["evolution"], output_dir))
    paths.extend(plot_seasonal_patterns(results["seasonal"], output_dir))
    paths.extend(plot_mood_energy_scatter(df, output_dir))

    logger.info("Generated %d charts", len(paths))
    return paths
