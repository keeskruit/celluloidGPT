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
        """Read Parquet data and yield model-sized tensor batches."""
        parquet_file = pq.ParquetFile(self.parquet_path)
        for batch in parquet_file.iter_batches(
            batch_size=self.read_batch_size,
            columns=["user_id", "film_idx", "rating"],
        ):
            user_ids = torch.from_numpy(batch.column("user_id").to_numpy().astype("int64", copy=True))
            film_ids = torch.from_numpy(batch.column("film_idx").to_numpy().astype("int64", copy=True))
            ratings = torch.from_numpy(batch.column("rating").to_numpy().astype("float32", copy=True))            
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
        films = pl.read_parquet(self.parquet_path, columns=["film_idx", "token_ids", "field_ids", "year", "runtime"])
        self.film_ids = films["film_idx"].to_numpy()
        self.token_ids = films["token_ids"].to_list()
        self.field_ids = films["field_ids"].to_list()
        self.numeric_features = torch.tensor(films.select("year", "runtime").to_numpy(), dtype=torch.float32)

        if len(set(self.film_ids.tolist())) != len(self.film_ids): raise ValueError("Duplicate film_idx values found.")
        if len(self.token_ids) != len(self.field_ids): raise ValueError("Token and field sequence counts differ.")
        for tokens, fields in zip(self.token_ids, self.field_ids):
            if len(tokens) != len(fields): raise ValueError("Token and field sequence lengths differ.")
        self.initialize_lookup()

    def initialize_lookup(self) -> None:
        """Precompute lookup tables and padded metadata for efficient batching."""
        # Create a dense lookup: film_idx -> row in the metadata tensors.
        max_film_id = int(self.film_ids.max())
        self.film_to_row = torch.full((max_film_id + 1,), -1, dtype=torch.long)
        film_ids_tensor = torch.as_tensor(self.film_ids, dtype=torch.long)
        self.film_to_row[film_ids_tensor] = (torch.arange(len(self.film_ids), dtype=torch.long))

        # Pre-pad metadata sequences once, rather than during every batch.
        num_films = len(self.film_ids)
        max_length = max((len(tokens) for tokens in self.token_ids), default=0)
        self.padded_token_ids = torch.zeros((num_films, max_length), dtype=torch.long)
        self.padded_field_ids = torch.zeros((num_films, max_length), dtype=torch.long)
        self.sequence_lengths = torch.tensor([len(tokens) for tokens in self.token_ids], dtype=torch.long)
        for row, (tokens, fields) in enumerate(zip(self.token_ids, self.field_ids)):
            length = len(tokens)
            if length > 0:
                self.padded_token_ids[row, :length] = torch.as_tensor(tokens, dtype=torch.long)
                self.padded_field_ids[row, :length] = torch.as_tensor(fields, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.film_ids)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        """Return one film's encoded metadata."""

        return {
            "film_idx"          : torch.tensor(self.film_ids[index], dtype=torch.long),
            "token_ids"         : torch.tensor(self.token_ids[index], dtype=torch.long),
            "field_ids"         : torch.tensor(self.field_ids[index], dtype=torch.long),
            "numeric_features"  : self.numeric_features[index],
        }

    def get_batch(self, film_ids: torch.Tensor) -> dict[str, torch.Tensor]:
        """Retrieve and dynamically pad metadata for multiple film IDs."""
        film_ids = torch.as_tensor(film_ids, dtype=torch.long, device="cpu").flatten()      
        if film_ids.numel() == 0:                                           raise ValueError("film_ids cannot be empty.")
        if film_ids.min() < 0 or film_ids.max() >= len(self.film_to_row):   raise IndexError("One or more film IDs are outside the lookup range.")
        row_indices = self.film_to_row[film_ids]
        if (row_indices < 0).any():                                         raise KeyError("One or more film IDs have no metadata entry.")
        # Retrieve the original sequence lengths and find the
        # longest sequence in this particular batch.
        lengths = self.sequence_lengths[row_indices]
        max_length = int(lengths.max())
        # Retrieve and trim the padded metadata.
        token_ids = self.padded_token_ids[row_indices, :max_length]
        field_ids = self.padded_field_ids[row_indices, :max_length]
        # Construct the attention mask.
        positions = torch.arange(max_length).unsqueeze(0)
        attention_mask = positions < lengths.unsqueeze(1)
        numeric_features = self.numeric_features[row_indices]

        return {
            "film_idx": film_ids,
            "token_ids": token_ids,
            "field_ids": field_ids,
            "numeric_features": numeric_features,
            "attention_mask": attention_mask,
        }


class ContentDistillationDataset(Dataset):
    """Provide film metadata and teacher embeddings for distillation."""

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
                "teacher_embedding",
            ],
        )
        self.film_ids = films["film_idx"].to_numpy()
        self.token_ids = films["token_ids"].to_list()
        self.field_ids = films["field_ids"].to_list()
        self.numeric_features = torch.tensor(films.select("year", "runtime").to_numpy(), dtype=torch.float32)
        self.teacher_embeddings = torch.tensor(films["teacher_embedding"].to_numpy(), dtype=torch.float32)
        if len(set(self.film_ids.tolist())) != len(self.film_ids): raise ValueError("Duplicate film_idx values found.")
        if len(self.token_ids) != len(self.field_ids):             raise ValueError("Token and field sequence counts differ.")
        for tokens, fields in zip(self.token_ids, self.field_ids):
            if len(tokens) != len(fields):                         raise ValueError("Token and field sequence lengths differ.")
        if self.teacher_embeddings.ndim != 2:                      raise ValueError( "Teacher embeddings must be a two-dimensional tensor.")
        if self.teacher_embeddings.shape[0] != len(self.film_ids): raise ValueError( "Teacher embedding count does not match film count.")

    def __len__(self) -> int:
        return len(self.film_ids)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        """Return one film's metadata and teacher embedding."""
        return {
            "film_idx"          : torch.tensor(self.film_ids[index], dtype=torch.long),
            "token_ids"         : torch.tensor(self.token_ids[index], dtype=torch.long),
            "field_ids"         : torch.tensor(self.field_ids[index], dtype=torch.long),
            "numeric_features"  : self.numeric_features[index],
            "teacher_embedding" : self.teacher_embeddings[index],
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
        token_ids[i, :length]       = item["token_ids"]
        field_ids[i, :length]       = item["field_ids"]
        attention_mask[i, :length]  = True

    return {
        "film_idx"          : torch.stack([item["film_idx"] for item in batch]),
        "token_ids"         : token_ids,
        "field_ids"         : field_ids,
        "numeric_features"  : torch.stack([item["numeric_features"] for item in batch]),
        "attention_mask"    : attention_mask,
    }


def collate_content_distillation(
    batch: list[dict[str, torch.Tensor]],
) -> dict[str, torch.Tensor]:
    """Dynamically pad metadata and stack teacher embeddings."""
    metadata_batch = collate_film_metadata(batch)
    metadata_batch["teacher_embedding"] = torch.stack([item["teacher_embedding"] for item in batch])
    return metadata_batch
