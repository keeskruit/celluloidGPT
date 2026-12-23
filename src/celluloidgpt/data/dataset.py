# src/celluloidgpt/data/dataset.py
"""PyTorch datasets for movie rating interactions."""

from collections.abc import Iterator
from pathlib import Path
import pyarrow.parquet as pq
import torch
from torch.utils.data import IterableDataset


class RatingsDataset(IterableDataset):
    """Stream user-film rating interactions from Parquet in batches."""

    def __init__(
        self,
        parquet_path: str | Path,
        batch_size: int = 1024,
        read_batch_size: int = 100_000,
    ) -> None:
        super().__init__()

        if batch_size <= 0 or read_batch_size <= 0: raise ValueError("batch_size must be positive.")
        self.parquet_path = Path(parquet_path)
        self.batch_size = batch_size
        self.read_batch_size = read_batch_size
        if not self.parquet_path.is_file(): raise FileNotFoundError(self.parquet_path)

    def __iter__(
        self,
    ) -> Iterator[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Read Parquet data and yield model-sized batches."""
        parquet_file = pq.ParquetFile(self.parquet_path)
        for batch in parquet_file.iter_batches(
            batch_size=self.batch_size,
            columns=["user_id", "film_idx", "rating"],
        ):
            user_ids = batch.column("user_id").to_numpy().astype("int64", copy=True)
            film_ids = batch.column("film_idx").to_numpy().astype("int64", copy=True)
            ratings = batch.column("rating").to_numpy().copy()

            for start in range(0, len(ratings), self.batch_size):
                end = start + self.batch_size
                yield (
                    user_ids[start:end],
                    film_ids[start:end],
                    ratings[start:end],
                )



class BPRTripletDataset(IterableDataset):
    """Stream BPR training triplets from Parquet in batches."""

    def __init__(
        self,
        parquet_path: str | Path,
        batch_size: int = 1024,
        read_batch_size: int = 100_000,
    ) -> None:
        super().__init__()
        if batch_size <= 0 or read_batch_size <= 0: raise ValueError("Batch sizes must be positive.")
        self.parquet_path = Path(parquet_path)
        self.batch_size = batch_size
        self.read_batch_size = read_batch_size
        if not self.parquet_path.is_file(): raise FileNotFoundError(self.parquet_path)

    def __iter__(self) -> Iterator[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Read Parquet chunks and yield model-sized batches."""
        parquet_file = pq.ParquetFile(self.parquet_path)
        for batch in parquet_file.iter_batches(batch_size=self.read_batch_size, columns=["user_id", "positive_film_id", "negative_film_id"]):
            user_ids = torch.from_numpy(batch.column("user_id").to_numpy().astype("int64", copy=True))
            positive_film_ids = torch.from_numpy(batch.column("positive_film_id").to_numpy().astype("int64", copy=True))
            negative_film_ids = torch.from_numpy(batch.column("negative_film_id").to_numpy().astype("int64", copy=True))
            for start in range(0, len(user_ids), self.batch_size):
                end = start + self.batch_size
                yield (
                    user_ids[start:end],
                    positive_film_ids[start:end],
                    negative_film_ids[start:end],
                )

