import pytest
import torch
from celluloidgpt.models.content_encoder import ContentEncoder
import numpy as np
import polars as pl
from celluloidgpt.data.prepare import prepare_content_distillation_data


@pytest.fixture
def encoder() -> ContentEncoder:
    torch.manual_seed(0)
    model = ContentEncoder(
        num_tokens=100,
        num_fields=9,
        embedding_dim=128,
        num_heads=4,
        num_layers=2,
        output_dim=64,
    )
    model.train()
    return model


def test_content_encoder_forward_and_backward(encoder: ContentEncoder):
    token_ids = torch.tensor(
        [
            [10, 11, 12, 0],
            [20, 21, 0, 0],
            [0, 0, 0, 0],
        ],
        dtype=torch.long,
    )
    field_ids = torch.tensor(
        [
            [1, 2, 3, 0],
            [1, 4, 0, 0],
            [0, 0, 0, 0],
        ],
        dtype=torch.long,
    )
    numeric_features = torch.randn(3, 2)
    attention_mask = torch.tensor(
        [
            [True, True, True, False],
            [True, True, False, False],
            [False, False, False, False],
        ],
        dtype=torch.bool,
    )

    embeddings = encoder(
        token_ids=token_ids,
        field_ids=field_ids,
        numeric_features=numeric_features,
        attention_mask=attention_mask,
    )

    # Shape & finiteness
    assert embeddings.shape == (3, 64)
    assert embeddings.dtype == torch.float32
    assert torch.isfinite(embeddings).all(), "Embeddings contain NaN or Inf"

    # Backward pass + non-zero, finite gradients
    loss = embeddings.square().mean()
    assert torch.isfinite(loss)
    loss.backward()

    named_grads = {
        "cls_token": encoder.cls_token,
        "token_embedding": encoder.token_embedding.weight,
        "field_embedding": encoder.field_embedding.weight,
        "numeric_projection": encoder.numeric_projection[0].weight,
    }

    for name, param in named_grads.items():
        assert param.grad is not None, f"Missing gradient for {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient for {name}"
        assert param.grad.abs().sum() > 0, f"Zero gradient for {name}"


def test_prepare_content_distillation_data(tmp_path):
    metadata_path = tmp_path / "film_metadata.parquet"

    pl.DataFrame(
        {
            "film_idx": [0, 1, 2, 3, 4],
            "token_ids": [
                [10, 11],
                [20],
                [],
                [30, 31],
                [40],
            ],
            "field_ids": [
                [1, 2],
                [1],
                [],
                [1, 2],
                [1],
            ],
            "year": [0.1, 0.2, 0.3, 0.4, 0.5],
            "runtime": [0.5, 0.4, 0.3, 0.2, 0.1],
        },
        schema={
            "film_idx": pl.UInt32,
            "token_ids": pl.List(pl.UInt32),
            "field_ids": pl.List(pl.UInt8),
            "year": pl.Float32,
            "runtime": pl.Float32,
        },
    ).write_parquet(metadata_path)

    teacher_embeddings = np.random.default_rng(42).normal(
        size=(5, 64)
    ).astype(np.float32)

    train_path = tmp_path / "distillation_train.parquet"
    validation_path = tmp_path / "distillation_validation.parquet"

    train, validation = prepare_content_distillation_data(
        metadata_path=metadata_path,
        teacher_embeddings=teacher_embeddings,
        train_output_path=train_path,
        validation_output_path=validation_path,
        validation_fraction=0.2,
        seed=42,
    )

    assert train.height == 4
    assert validation.height == 1

    assert train.schema["teacher_embedding"] == pl.Array(
        pl.Float32, 64
    )

    assert validation.schema["teacher_embedding"] == pl.Array(
        pl.Float32, 64
    )

    train_ids = set(train["film_idx"].to_list())
    validation_ids = set(validation["film_idx"].to_list())

    assert train_ids.isdisjoint(validation_ids)
    assert train_ids | validation_ids == set(range(5))

    # Verify that the teacher targets remain correctly aligned.
    for row in train.iter_rows(named=True):
        expected = teacher_embeddings[row["film_idx"]]
        actual = np.asarray(row["teacher_embedding"])

        np.testing.assert_array_equal(actual, expected)

    assert train_path.is_file()
    assert validation_path.is_file()
