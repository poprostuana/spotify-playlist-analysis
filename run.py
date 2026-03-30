import sys
import os
import logging

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

from src.data_collection import load_or_fetch
from src.preprocessing import preprocess
from src.analysis import run_full_analysis
from src.visualization import generate_all_charts


def main():
    df_raw = load_or_fetch()
    if df_raw.empty:
        print("No data. Set SPOTIPY_CLIENT_ID and SPOTIPY_CLIENT_SECRET in .env")
        return

    df = preprocess(df_raw)
    results = run_full_analysis(df)
    paths = generate_all_charts(results)

    summary = results["summary"]
    print(f"\n{'='*50}")
    print(f"  Tracks: {summary['total_tracks']}")
    print(f"  Artists: {summary['unique_artists']}")
    print(f"  Avg Year: {summary['avg_release_year']}")
    print(f"  Charts: {len(paths)} saved to output/charts/")
    print(f"{'='*50}\n")


if __name__ == "__main__":
    main()
