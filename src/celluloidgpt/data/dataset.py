# src/celluloidgpt/data/dataset.py
"""PyTorch datasets for movie rating interactions."""

from collections.abc import Iterator
from pathlib import Path
import pyarrow.parquet as pq
import torch
import polars as pl
from torch.utils.data import Dataset, IterableDataset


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

class FilmMetadataDataset(Dataset):
    """Provide encoded film metadata for content-based models."""

    def __init__(self, parquet_path: str | Path) -> None:
        self.parquet_path = Path(parquet_path)
        if not self.parquet_path.is_file(): raise FileNotFoundError(self.parquet_path)

        films = pl.read_parquet(
            self.parquet_path,
            columns=[
                "film_idx",
                "token_ids",
                "field_ids",
                "year",
                "runtime",
            ],
        )

        self.film_ids = films["film_idx"].to_numpy()
        self.token_ids = films["token_ids"].to_list()
        self.field_ids = films["field_ids"].to_list()
        self.numeric_features = torch.tensor(films.select("year", "runtime").to_numpy(), dtype=torch.float32)

        if len(set(self.film_ids.tolist())) != len(self.film_ids): raise ValueError("Duplicate film_idx values found.")
        if len(self.token_ids) != len(self.field_ids): raise ValueError("Token and field sequence counts differ.")
        for tokens, fields in zip(self.token_ids, self.field_ids):
            if len(tokens) != len(fields): raise ValueError("Token and field sequence lengths differ.")

    def __len__(self) -> int:
        return len(self.film_ids)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        """Return one film's encoded metadata."""

        return {
            "film_idx": torch.tensor(self.film_ids[index], dtype=torch.long),
            "token_ids": torch.tensor(self.token_ids[index], dtype=torch.long),
            "field_ids": torch.tensor(self.field_ids[index], dtype=torch.long),
            "numeric_features": self.numeric_features[index],
        }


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


def collate_film_metadata(
    batch: list[dict[str, torch.Tensor]],
) -> dict[str, torch.Tensor]:
    """Dynamically pad film metadata sequences into a batch."""
    batch_size = len(batch)
    max_length = max((item["token_ids"].size(0) for item in batch), default=0)

    token_ids = torch.zeros((batch_size, max_length), dtype=torch.long)
    field_ids = torch.zeros((batch_size, max_length), dtype=torch.long)
    attention_mask = torch.zeros((batch_size, max_length), dtype=torch.bool)

    for i, item in enumerate(batch):
        length = item["token_ids"].size(0)
        token_ids[i, :length] = item["token_ids"]
        field_ids[i, :length] = item["field_ids"]
        attention_mask[i, :length] = True

    return {
        "film_idx": torch.stack([item["film_idx"] for item in batch]),
        "token_ids": token_ids,
        "field_ids": field_ids,
        "numeric_features": torch.stack([item["numeric_features"] for item in batch]),
        "attention_mask": attention_mask,
    }
