
"""Train the Stage 3 content-collaborative recommender."""

from pathlib import Path
import json
import random

import numpy as np
import torch

from celluloidgpt.data.dataset import FilmMetadataDataset, RatingsDataset
from celluloidgpt.models.content_encoder import ContentEncoder
from celluloidgpt.models.content_collaborative import (
    ContentCollaborativeRecommender,
)
from celluloidgpt.models.matrix_factorization import MatrixFactorization
from celluloidgpt.training.content_collaborative import (
    precompute_film_embeddings,
    train_content_collaborative,
)


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MF_CHECKPOINT = PROJECT_ROOT / "checkpoints/matrixfactorization/best_model.pt"
CONTENT_CHECKPOINT = PROJECT_ROOT / "checkpoints/content_encoder/best_model.pt"
METADATA_PATH = PROJECT_ROOT / "data/processed/content/film_metadata.parquet"
TRAIN_PATH = PROJECT_ROOT / "data/processed/splits/train.parquet"
VAL_PATH = PROJECT_ROOT / "data/processed/splits/validation.parquet"
EMBEDDING_CACHE = PROJECT_ROOT / "data/processed/content/content_embeddings.pt"
OUTPUT_CHECKPOINT = PROJECT_ROOT / "checkpoints/content_collaborative/best_model.pt"
OUTPUT_HISTORY = PROJECT_ROOT / "checkpoints/content_collaborative/training_history.json"

NUM_TOKENS = 70_225
NUM_FIELDS = 9
CONTENT_DIM = 64
BATCH_SIZE = 1024
READ_BATCH_SIZE = 100_000

EPOCHS = 10
PATIENCE = 3
SPARSE_LR = 1e-3
DENSE_LR = 1e-3
REG_WEIGHT = 1e-4

SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_checkpoint(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    return torch.load(
        path,
        map_location="cpu",
        weights_only=True,
    )


def load_mf_model() -> MatrixFactorization:
    checkpoint = load_checkpoint(MF_CHECKPOINT)
    state = checkpoint["model_state_dict"]

    num_users, embedding_dim = state["user_embeddings.weight"].shape
    num_films = state["film_embeddings.weight"].shape[0]

    model = MatrixFactorization(
        num_users=num_users,
        num_films=num_films,
        embedding_dim=embedding_dim,
    )

    model.load_state_dict(state)
    model.to(DEVICE)
    model.eval()

    print(f"Loaded MF checkpoint: {MF_CHECKPOINT}")
    print(f"Users: {num_users:,} | Films: {num_films:,}")
    print(f"Embedding dimension: {embedding_dim}")

    return model


def load_content_encoder() -> ContentEncoder:
    checkpoint = load_checkpoint(CONTENT_CHECKPOINT)

    encoder = ContentEncoder(
        num_tokens=NUM_TOKENS,
        num_fields=NUM_FIELDS,
        output_dim=CONTENT_DIM,
    )

    encoder.load_state_dict(checkpoint["model_state_dict"])
    encoder.to(DEVICE)
    encoder.eval()
    encoder.requires_grad_(False)

    print(f"Loaded ContentEncoder checkpoint: {CONTENT_CHECKPOINT}")

    return encoder


def load_content_embeddings(
    content_encoder: ContentEncoder,
    metadata_dataset: FilmMetadataDataset,
    num_films: int,
) -> torch.Tensor:
    """Load cached embeddings or precompute them from the ContentEncoder."""

    if EMBEDDING_CACHE.is_file():
        print(f"Loading cached content embeddings: {EMBEDDING_CACHE}")
        embeddings = torch.load(
            EMBEDDING_CACHE,
            map_location="cpu",
            weights_only=True,
        )

        if embeddings.shape != (num_films, CONTENT_DIM):
            raise ValueError(
                "Cached content embedding shape does not match the current "
                f"dataset/model. Expected {(num_films, CONTENT_DIM)}, "
                f"got {tuple(embeddings.shape)}. Remove the cache and rerun."
            )

        return embeddings

    print("Precomputing film content embeddings...")

    EMBEDDING_CACHE.parent.mkdir(parents=True, exist_ok=True)

    embeddings = precompute_film_embeddings(
        content_encoder=content_encoder,
        metadata_dataset=metadata_dataset,
        batch_size=BATCH_SIZE,
        device=DEVICE,
        output_path=EMBEDDING_CACHE,
    )

    if embeddings.shape != (num_films, CONTENT_DIM):
        raise ValueError(
            f"Unexpected content embedding shape: {tuple(embeddings.shape)}"
        )

    print(f"Saved content embeddings: {EMBEDDING_CACHE}")
    print(f"Embedding matrix shape: {tuple(embeddings.shape)}")

    return embeddings.cpu()


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main() -> None:
    set_seed(SEED)

    print("=" * 65)
    print("Stage 3: Content-Collaborative Recommender")
    print("=" * 65)
    print(f"Device: {DEVICE}")

    if DEVICE.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(DEVICE)}")

    # Load pretrained models.
    mf_model = load_mf_model()
    content_encoder = load_content_encoder()

    num_users = mf_model.user_embeddings.num_embeddings
    num_films = mf_model.film_embeddings.num_embeddings
    embedding_dim = mf_model.user_embeddings.embedding_dim

    # Load film metadata.
    print("\nLoading film metadata...")
    metadata_dataset = FilmMetadataDataset(METADATA_PATH)

    # Precompute or reuse content embeddings.
    content_embedding_matrix = load_content_embeddings(
        content_encoder=content_encoder,
        metadata_dataset=metadata_dataset,
        num_films=num_films,
    )

    # Build the content-collaborative model.
    model = ContentCollaborativeRecommender(
        content_encoder=content_encoder,
        num_users=num_users,
        num_films=num_films,
        embedding_dim=embedding_dim,
        content_dim=CONTENT_DIM,
    )

    print(f"\nModel parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Load streamed rating datasets.
    print("\nLoading rating datasets...")

    train_dataset = RatingsDataset(
        parquet_path=TRAIN_PATH,
        batch_size=BATCH_SIZE,
        read_batch_size=READ_BATCH_SIZE,
    )

    val_dataset = RatingsDataset(
        parquet_path=VAL_PATH,
        batch_size=BATCH_SIZE,
        read_batch_size=READ_BATCH_SIZE,
    )

    # Train Stage 3.
    print("\nStarting Stage 3 training...")
    print(f"Epochs: {EPOCHS}")
    print(f"Early stopping patience: {PATIENCE}")
    print(f"Regularization weight: {REG_WEIGHT}")

    history = train_content_collaborative(
        model=model,
        mf_model=mf_model,
        content_embedding_matrix=content_embedding_matrix,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        checkpoint_path=OUTPUT_CHECKPOINT,
        device=DEVICE,
        epochs=EPOCHS,
        sparse_lr=SPARSE_LR,
        dense_lr=DENSE_LR,
        reg_weight=REG_WEIGHT,
        patience=PATIENCE,
    )

    # Save training history.
    OUTPUT_HISTORY.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_HISTORY.open("w", encoding="utf-8") as file:
        json.dump(history, file, indent=4)

    print("\n" + "=" * 65)
    print("Stage 3 training complete.")
    print(f"Best checkpoint: {OUTPUT_CHECKPOINT}")
    print(f"Training history: {OUTPUT_HISTORY}")
    print("=" * 65)


if __name__ == "__main__":
    main()
