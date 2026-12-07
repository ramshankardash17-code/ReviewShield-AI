"""Download the public Kaggle fake-reviews dataset via kagglehub."""

import os
from pathlib import Path
import shutil
import kagglehub
import pandas as pd

KAGGLE_HANDLE = "mexwell/fake-reviews-dataset"
KAGGLE_FILE_PATH = "fake reviews dataset.csv"

ROOT_DIR = Path(__file__).resolve().parents[1]
OUTPUT_PATH = ROOT_DIR / "datasets" / "raw" / "fake_reviews.csv"


def download_fake_reviews_dataset(force: bool = False) -> Path:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    if OUTPUT_PATH.exists() and not force:
        print(f"Dataset already present at {OUTPUT_PATH} ({OUTPUT_PATH.stat().st_size / 1e6:.2f} MB)")
        return OUTPUT_PATH

    print(f"Downloading Kaggle dataset '{KAGGLE_HANDLE}' via kagglehub...")
    dataset_dir = kagglehub.dataset_download(KAGGLE_HANDLE, force_download=force)
    csv_path = os.path.join(dataset_dir, KAGGLE_FILE_PATH)
    if not os.path.exists(csv_path):
        csv_files = [f for f in os.listdir(dataset_dir) if f.lower().endswith(".csv")]
        if not csv_files:
            raise FileNotFoundError(f"No CSV file found in downloaded Kaggle dataset dir: {dataset_dir}")
        csv_path = os.path.join(dataset_dir, csv_files[0])

    # Verify readability with pandas and copy to datasets/raw/fake_reviews.csv
    df = pd.read_csv(csv_path)
    shutil.copy2(csv_path, OUTPUT_PATH)
    print(f"Saved {len(df)} records to {OUTPUT_PATH} ({OUTPUT_PATH.stat().st_size / 1e6:.2f} MB)")
    return OUTPUT_PATH


if __name__ == "__main__":
    download_fake_reviews_dataset(force=True)
