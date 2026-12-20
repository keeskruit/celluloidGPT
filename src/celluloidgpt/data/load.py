# src/celluloidgpt/data/load.py
""" Functions to load the required datasets. """
from __future__ import annotations
from dataclasses import dataclass
import os
from pathlib import Path
import polars as pl


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "raw"
DATA_DIR_ENV_VAR = "CELLULOIDGPT_DATA_DIR"


def _resolve_data_dir(data_dir: str | os.PathLike[str] | None = None) -> Path:
    if data_dir is not None:
        return Path(data_dir).expanduser().resolve()
    env_dir = os.environ.get(DATA_DIR_ENV_VAR)
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    return DEFAULT_DATA_DIR


@dataclass(frozen=True)
class DatasetLoader:
    """Lazy Polars loader anchored to CelluloidGPT's standardized data layout."""

    data_dir: Path

    @classmethod
    def from_env_or_default(
        cls,
        data_dir: str | os.PathLike[str] | None = None,
    ) -> DatasetLoader:
        return cls(data_dir=_resolve_data_dir(data_dir))

    def _file_path(self, *parts: str) -> Path:
        path = self.data_dir.joinpath(*parts)
        if not path.is_file():
            raise FileNotFoundError(f"Expected dataset file at {path}")
        return path

    def ratings(self) -> pl.LazyFrame:
        """Lazy load community ratings from Parquet."""
        return pl.scan_parquet(self._file_path("community", "data", "ratings.parquet"))

    def films(self) -> pl.LazyFrame:
        """Lazy load community films from Parquet."""
        return pl.scan_parquet(self._file_path("community", "data", "films.parquet"))

    def personal_ratings(self) -> pl.LazyFrame:
        """Lazy load personal ratings from CSV."""
        return pl.scan_csv(self._file_path("personal", "ratings.csv"))