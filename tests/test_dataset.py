import pytest
import numpy as np
import polars as pl
import torch
from celluloidgpt.data.dataset import HybridRatingsDataset
from celluloidgpt.data.dataset import ContentDistillationDataset, collate_content_distillation
from torch.utils.data import DataLoader


def test_hybrid_ratings_dataset(tmp_path):
    interactions_path = tmp_path / "interactions.parquet"
    metadata_path = tmp_path / "metadata.parquet"

    pl.DataFrame(
        {
            "user_id": [10, 11, 12, 13],
            "film_idx": [2, 1, 2, 3],
            "rating": [4.0, 3.5, 5.0, 2.0],
        }
    ).write_parquet(interactions_path)

    pl.DataFrame(
        {
            "film_idx": [1, 2, 3],
            "token_ids": [[10, 11], [20], []],
            "field_ids": [[1, 2], [1], []],
            "year": [0.1, 0.2, 0.3],
            "runtime": [0.4, 0.5, 0.6],
        },
        schema={
            "film_idx": pl.UInt32,
            "token_ids": pl.List(pl.UInt32),
            "field_ids": pl.List(pl.UInt8),
            "year": pl.Float32,
            "runtime": pl.Float32,
        },
    ).write_parquet(metadata_path)

    dataset = HybridRatingsDataset(
        interactions_path=interactions_path,
        metadata_path=metadata_path,
        batch_size=4,
        read_batch_size=4,
    )

    batch = next(iter(dataset))

    assert batch["user_ids"].tolist() == [10, 11, 12, 13]
    assert batch["film_ids"].tolist() == [2, 1, 2, 3]
    assert batch["ratings"].tolist() == [4.0, 3.5, 5.0, 2.0]

    assert batch["unique_film_ids"].tolist() == [1, 2, 3]
    assert batch["inverse_indices"].tolist() == [1, 0, 1, 2]

    assert batch["token_ids"].shape == (3, 2)
    assert batch["field_ids"].shape == (3, 2)
    assert batch["numeric_features"].shape == (3, 2)
    assert batch["attention_mask"].shape == (3, 2)

    assert batch["token_ids"].tolist() == [
        [10, 11],
        [20, 0],
        [0, 0],
    ]


def test_content_distillation_dataset(tmp_path):
    path = tmp_path / "distillation.parquet"

    teacher_embeddings = np.random.default_rng(42).normal(
        size=(3, 64)
    ).astype(np.float32)

    pl.DataFrame(
        {
            "film_idx": [0, 1, 2],
            "token_ids": [[10, 11], [20], []],
            "field_ids": [[1, 2], [1], []],
            "year": [0.1, 0.2, 0.3],
            "runtime": [0.4, 0.5, 0.6],
            "teacher_embedding": teacher_embeddings.tolist(),
        },
        schema={
            "film_idx": pl.UInt32,
            "token_ids": pl.List(pl.UInt32),
            "field_ids": pl.List(pl.UInt8),
            "year": pl.Float32,
            "runtime": pl.Float32,
            "teacher_embedding": pl.Array(pl.Float32, 64),
        },
    ).write_parquet(path)

    dataset = ContentDistillationDataset(path)

    assert len(dataset) == 3

    item = dataset[0]

    assert item["film_idx"].item() == 0
    assert item["token_ids"].tolist() == [10, 11]
    assert item["field_ids"].tolist() == [1, 2]
    assert item["numeric_features"].shape == (2,)
    assert item["teacher_embedding"].shape == (64,)

    torch.testing.assert_close(
        item["teacher_embedding"],
        torch.tensor(teacher_embeddings[0]),
    )


def test_collate_content_distillation(tmp_path):
    path = tmp_path / "distillation.parquet"

    teacher_embeddings = np.random.default_rng(42).normal(
        size=(3, 64)
    ).astype(np.float32)

    pl.DataFrame(
        {
            "film_idx": [0, 1, 2],
            "token_ids": [[10, 11], [20, 21, 22], []],
            "field_ids": [[1, 2], [1, 2, 3], []],
            "year": [0.1, 0.2, 0.3],
            "runtime": [0.4, 0.5, 0.6],
            "teacher_embedding": teacher_embeddings.tolist(),
        },
        schema={
            "film_idx": pl.UInt32,
            "token_ids": pl.List(pl.UInt32),
            "field_ids": pl.List(pl.UInt8),
            "year": pl.Float32,
            "runtime": pl.Float32,
            "teacher_embedding": pl.Array(pl.Float32, 64),
        },
    ).write_parquet(path)

    dataset = ContentDistillationDataset(path)

    loader = DataLoader(
        dataset,
        batch_size=3,
        collate_fn=collate_content_distillation,
    )

    batch = next(iter(loader))

    assert batch["film_idx"].shape == (3,)
    assert batch["token_ids"].shape == (3, 3)
    assert batch["field_ids"].shape == (3, 3)
    assert batch["numeric_features"].shape == (3, 2)
    assert batch["attention_mask"].shape == (3, 3)
    assert batch["teacher_embedding"].shape == (3, 64)

    assert batch["teacher_embedding"].dtype == torch.float32

    assert batch["attention_mask"].tolist() == [
        [True, True, False],
        [True, True, True],
        [False, False, False],
    ]
