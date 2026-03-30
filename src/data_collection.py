"""
data_collection.py - Spotify Web API data fetching module.

Handles authentication, playlist track retrieval, and audio feature extraction.
Results are cached as CSV to avoid redundant API calls.
"""

import os
import time
import logging

import pandas as pd
import spotipy
from spotipy.oauth2 import SpotifyClientCredentials
from dotenv import load_dotenv

load_dotenv()

AUDIO_FEATURES = [
    "danceability", "energy", "valence", "tempo", "loudness",
    "speechiness", "acousticness", "instrumentalness", "liveness",
    "key", "mode",
]

logger = logging.getLogger(__name__)


def create_spotify_client() -> spotipy.Spotify:
    """Create an authenticated Spotify API client using Client Credentials flow.

    Reads SPOTIPY_CLIENT_ID and SPOTIPY_CLIENT_SECRET from environment
    variables (or .env file).

    Returns:
        Authenticated spotipy.Spotify instance.
    """
    auth_manager = SpotifyClientCredentials(
        client_id=os.getenv("SPOTIPY_CLIENT_ID", ""),
        client_secret=os.getenv("SPOTIPY_CLIENT_SECRET", ""),
    )
    return spotipy.Spotify(auth_manager=auth_manager)


def fetch_playlist_tracks(sp: spotipy.Spotify, playlist_id: str) -> list[dict]:
    """Fetch all tracks from a Spotify playlist.

    Paginates through results automatically with rate-limit delays.

    Args:
        sp: Authenticated Spotify client.
        playlist_id: Spotify playlist URI/ID.

    Returns:
        List of dicts with track metadata (name, artists, album, dates, etc.).
    """
    results = sp.playlist_items(playlist_id, limit=100, offset=0)
    tracks = []

    while results:
        for item in results["items"]:
            track = item.get("track")
            if not track:
                continue
            tracks.append({
                "track_name": track["name"],
                "track_id": track["id"],
                "artists": ", ".join(a["name"] for a in track["artists"]),
                "artist_ids": ", ".join(a["id"] for a in track["artists"]),
                "album": track["album"]["name"],
                "release_date": track["album"].get("release_date"),
                "popularity": track.get("popularity"),
                "date_added": item.get("added_at"),
                "duration_ms": track.get("duration_ms"),
            })

        if results["next"]:
            time.sleep(0.5)
            results = sp.next(results)
        else:
            break

    logger.info("Fetched %d tracks from playlist", len(tracks))
    return tracks


def fetch_audio_features(sp: spotipy.Spotify, track_ids: list[str]) -> list[dict]:
    """Fetch audio features for a list of track IDs in batches of 100.

    Handles rate limits with delays between batches.

    Args:
        sp: Authenticated Spotify client.
        track_ids: List of Spotify track IDs.

    Returns:
        List of audio feature dicts (one per track).
    """
    all_features = []
    batch_size = 100

    for i in range(0, len(track_ids), batch_size):
        batch = track_ids[i : i + batch_size]
        try:
            features = sp.audio_features(batch)
            all_features.extend(features)
            logger.info("Fetched audio features for batch %d", i // batch_size + 1)
        except Exception as e:
            logger.warning("Error fetching features at offset %d: %s", i, e)
            all_features.extend([None] * len(batch))

        if i + batch_size < len(track_ids):
            time.sleep(0.5)

    return all_features


def build_dataset(sp: spotipy.Spotify, playlist_id: str) -> pd.DataFrame:
    """Build a complete dataset by combining track metadata with audio features.

    Args:
        sp: Authenticated Spotify client.
        playlist_id: Spotify playlist URI/ID.

    Returns:
        DataFrame with one row per track, merging metadata and audio features.
    """
    tracks = fetch_playlist_tracks(sp, playlist_id)
    if not tracks:
        logger.error("No tracks found")
        return pd.DataFrame()

    track_ids = [t["track_id"] for t in tracks if t["track_id"]]
    audio_features = fetch_audio_features(sp, track_ids)

    features_map = {}
    for feat in audio_features:
        if feat and feat.get("id"):
            features_map[feat["id"]] = {k: feat.get(k) for k in AUDIO_FEATURES}

    rows = []
    for track in tracks:
        row = track.copy()
        feat = features_map.get(track["track_id"], {})
        for k in AUDIO_FEATURES:
            row[k] = feat.get(k)
        rows.append(row)

    return pd.DataFrame(rows)


def save_data(df: pd.DataFrame, path: str) -> str:
    """Save a DataFrame to CSV.

    Args:
        df: DataFrame to save.
        path: Output file path.

    Returns:
        The path the file was saved to.
    """
    df.to_csv(path, index=False)
    logger.info("Saved data to %s", path)
    return path


def load_or_fetch(
    playlist_id: str = "37i9dQZF1DX7iB3RCnBnN4",
    cache_path: str = "data/raw_data.csv",
) -> pd.DataFrame:
    """Load cached data if available, otherwise fetch from Spotify API.

    Args:
        playlist_id: Spotify playlist ID.
        cache_path: Path to cached CSV file.

    Returns:
        DataFrame with playlist track data.
    """
    if os.path.exists(cache_path):
        logger.info("Loading cached data from %s", cache_path)
        return pd.read_csv(cache_path)

    sp = create_spotify_client()
    df = build_dataset(sp, playlist_id)
    if not df.empty:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        save_data(df, cache_path)
    return df
