import polars as pl
import pytest
import torch
from torch.utils.data import DataLoader
from celluloidgpt.data.metadata import PAD_TOKEN_ID, UNK_TOKEN_ID, MetadataVocabulary
from celluloidgpt.data.dataset import FilmMetadataDataset, collate_film_metadata


@pytest.fixture
def films() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "directors": [
                [{"slug": "director-a"}, {"slug": "director-b"}],
                [{"slug": "director-a"}],
                [{"slug": "director-a"}],
                [{"slug": "director-a"}],
                [{"slug": "director-a"}],
            ],
            "actors": [
                [{"slug": "actor-a"}],
                [{"slug": "actor-a"}],
                [{"slug": "actor-a"}],
                [{"slug": "actor-a"}],
                [{"slug": "actor-a"}],
            ],
            "studios": [
                [{"slug": "studio-a"}],
                [{"slug": "studio-a"}],
                [{"slug": "studio-a"}],
                [{"slug": "studio-a"}],
                [{"slug": "studio-a"}],
            ],
            "countries": [
                ["USA"],
                ["USA"],
                ["France"],
                ["USA"],
                ["USA"],
            ],
            "languages": [
                ["en"],
                ["en"],
                ["fr"],
                ["en"],
                ["en"],
            ],
            "genres": [
                ["Drama"],
                ["Drama"],
                ["Comedy"],
                ["Drama"],
                ["Drama"],
            ],
            "themes": [
                ["Theme A"],
                [],
                ["Theme B"],
                ["Theme A"],
                [],
            ],
            "mini_themes": [
                ["Mini A"],
                [],
                ["Mini B"],
                ["Mini A"],
                [],
            ],
            "nanogenres": [
                ["Nano A"],
                ["Nano A"],
                ["Nano A"],
                ["Nano A"],
                ["Nano A"],
            ],
        }
    )


def test_fit_builds_vocabulary(films: pl.DataFrame) -> None:
    vocabulary = MetadataVocabulary().fit(films)

    assert vocabulary.is_fitted
    assert vocabulary.vocabulary_size > 2


def test_special_token_ids() -> None:
    assert PAD_TOKEN_ID == 0
    assert UNK_TOKEN_ID == 1


def test_known_value_encoding(films: pl.DataFrame) -> None:
    vocabulary = MetadataVocabulary().fit(films)

    token_id = vocabulary.encode_value("genres", "Drama")

    assert token_id >= 2
    assert token_id == vocabulary.encode_value("genres", "Drama")


def test_unknown_value_encoding(films: pl.DataFrame) -> None:
    vocabulary = MetadataVocabulary().fit(films)

    assert vocabulary.encode_value("genres", "Unknown genre") == UNK_TOKEN_ID


def test_rare_values_are_filtered(films: pl.DataFrame) -> None:
    vocabulary = MetadataVocabulary().fit(films)

    # Director B appears only once; the threshold is five.
    assert (
        vocabulary.encode_value("directors", "director-b")
        == UNK_TOKEN_ID
    )

    # Director A appears five times.
    assert vocabulary.encode_value("directors", "director-a") >= 2


def test_save_and_load(
    films: pl.DataFrame,
    tmp_path,
) -> None:
    vocabulary = MetadataVocabulary().fit(films)
    path = tmp_path / "metadata_vocabulary.json"

    vocabulary.save(path)
    loaded = MetadataVocabulary.load(path)

    assert loaded.vocabulary_size == vocabulary.vocabulary_size
    assert loaded.token_to_id == vocabulary.token_to_id
    assert loaded.field_to_id == vocabulary.field_to_id


def test_film_metadata_dataset(tmp_path):
    path = tmp_path / "film_metadata.parquet"

    pl.DataFrame(
        {
            "film_idx": [0, 1, 2],
            "token_ids": [
                [10, 11],
                [20, 21, 22, 23],
                [],
            ],
            "field_ids": [
                [1, 2],
                [1, 2, 3, 4],
                [],
            ],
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
    ).write_parquet(path)

    dataset = FilmMetadataDataset(path)

    assert len(dataset) == 3

    item = dataset[0]

    assert item["film_idx"].item() == 0
    assert item["token_ids"].tolist() == [10, 11]
    assert item["field_ids"].tolist() == [1, 2]
    assert item["numeric_features"].shape == (2,)


def test_collate_film_metadata(tmp_path):
    path = tmp_path / "film_metadata.parquet"

    pl.DataFrame(
        {
            "film_idx": [0, 1, 2],
            "token_ids": [
                [10, 11],
                [20, 21, 22, 23],
                [],
            ],
            "field_ids": [
                [1, 2],
                [1, 2, 3, 4],
                [],
            ],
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
    ).write_parquet(path)

    dataset = FilmMetadataDataset(path)

    loader = DataLoader(
        dataset,
        batch_size=3,
        collate_fn=collate_film_metadata,
    )

    batch = next(iter(loader))

    assert batch["film_idx"].shape == (3,)
    assert batch["token_ids"].shape == (3, 4)
    assert batch["field_ids"].shape == (3, 4)
    assert batch["numeric_features"].shape == (3, 2)
    assert batch["attention_mask"].shape == (3, 4)

    assert batch["attention_mask"].tolist() == [
        [True, True, False, False],
        [True, True, True, True],
        [False, False, False, False],
    ]

    assert batch["token_ids"][0].tolist() == [10, 11, 0, 0]
    assert batch["token_ids"][2].tolist() == [0, 0, 0, 0]

