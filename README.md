# Spotify Playlist Analysis

A deep-dive into a Spotify playlist that goes beyond basic statistics — uncovering patterns, clusters, temporal trends, and hidden relationships between songs.

**Playlist:** [Global Top 50](https://open.spotify.com/playlist/37i9dQZF1DX7iB3RCnBnN4)

---

## What it does

- Fetches track metadata and 11 audio features from the Spotify Web API
- Preprocesses and engineers derived features (mood score, intensity, seasonal labels)
- Runs core statistics (distributions, correlations, top artists)
- Performs advanced analysis:
  - **KMeans clustering** with auto-labeled groups (e.g. "high energy upbeat", "somber moody")
  - **PCA projection** for 2D cluster visualization
  - **Temporal trends** — how features evolve month by month
  - **Seasonal patterns** — energy and mood by season
  - **Evolution analysis** — first 20% vs last 20% of playlist additions
  - **Outlier detection** — songs that stand out from the crowd
  - **Similarity search** — closest song pairs in feature space
  - **Artist burst detection** — artists added in rapid succession
- Generates 8 publication-ready charts
- Outputs a full text report with key takeaways

---

## Features analyzed

| Feature | Description |
|---|---|
| `danceability` | How suitable a track is for dancing |
| `energy` | Perceptual intensity and activity |
| `valence` | Musical positiveness (happy vs sad) |
| `tempo` | Estimated BPM |
| `loudness` | Overall loudness in dB |
| `speechiness` | Presence of spoken words |
| `acousticness` | Confidence the track is acoustic |
| `instrumentalness` | Whether a track contains no vocals |
| `liveness` | Presence of a live audience |
| `key` | Musical key (pitch class) |
| `mode` | Major (1) or Minor (0) |

---

## Project structure

```
spotify-playlist-analysis/
├── src/
│   ├── data_collection.py   # Spotify API authentication and data fetching
│   ├── preprocessing.py     # Cleaning, date normalization, feature engineering
│   ├── analysis.py          # Statistics, clustering, outlier detection, trends
│   └── visualization.py     # Chart generation (8 plot types)
├── notebooks/
│   └── exploration.ipynb    # Step-by-step interactive notebook
├── data/                    # CSV outputs (raw + cleaned)
├── output/
│   └── charts/              # PNG chart outputs
├── run.py                   # Main entry point
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

---

## Quick start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Set up Spotify API credentials

Copy `.env.example` to `.env` and fill in your credentials:

```bash
cp .env.example .env
```

Get your credentials at [Spotify Developer Dashboard](https://developer.spotify.com/dashboard).

### 3. Run the analysis

```bash
python run.py
```

This will:
- Fetch data from Spotify (or load from cache)
- Run the full analysis pipeline
- Save charts to `output/charts/`
- Save data to `data/`
- Print a summary to the console

### 4. Explore interactively

```bash
jupyter notebook notebooks/exploration.ipynb
```

---

## Example insights

- The playlist's energy **increased** over time, with newer additions trending faster and louder
- Songs cluster into distinct moods: high-energy upbeat, warm acoustic, somber moody, and balanced mainstream
- Valence and energy are **positively correlated** — happier songs tend to be more energetic
- Some artists appear in rapid "bursts" (multiple tracks added within days of each other)
- Seasonal patterns show slightly higher danceability in summer months

---

## Charts generated

| # | Chart | Description |
|---|---|---|
| 01 | Feature Distributions | Histograms with KDE for energy, valence, danceability, etc. |
| 02 | Correlation Heatmap | Pearson correlations between all audio features |
| 03 | Top Artists | Horizontal bar chart of most frequent artists |
| 04 | Temporal Trends | Feature values over time with rolling averages |
| 05 | Cluster Visualization | 2D PCA scatter plot colored by cluster |
| 06 | Evolution Comparison | Early vs late playlist additions |
| 07 | Seasonal Patterns | Energy, valence, danceability by season |
| 08 | Mood-Energy Landscape | Valence vs energy scatter |

---

## Built with

- [Spotipy](https://spotipy.readthedocs.io/) — Spotify Web API client
- [Pandas](https://pandas.pydata.org/) — Data manipulation
- [scikit-learn](https://scikit-learn.org/) — Clustering, PCA, scaling
- [Matplotlib](https://matplotlib.org/) + [Seaborn](https://seaborn.pydata.org/) — Visualization

---

## License

MIT
