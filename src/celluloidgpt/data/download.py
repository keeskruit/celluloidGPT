# src/celluloidgpt/data/download.py
""" Standalone script to download the Letterboxd community dataset from Hugging Face Hub. """

from pathlib import Path
from huggingface_hub import hf_hub_download


DATASET_ID = "titouann/letterboxd-140M-movies-ratings-2026"
REVISION = "f770a222c64dd268bcb0e1a68d0dbf86a2df6716"

DATA_DIR = Path("data/raw/community")
DATA_DIR.mkdir(parents=True, exist_ok=True)


for filename in ["data/ratings.parquet", "data/films.parquet"]:
    path = hf_hub_download(
        repo_id=DATASET_ID,
        filename=filename,
        repo_type="dataset",
        revision=REVISION,
        local_dir=DATA_DIR,
    )
    print(f"Downloaded: {path}")
