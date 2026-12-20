
"""Fit a new user representation for a pretrained matrix factorisation model."""

from dataclasses import dataclass

import polars as pl
import torch
from torch import nn


@dataclass
class PersonalizedUser:
    """Fitted representation of a new user."""

    embedding: torch.Tensor
    bias: torch.Tensor
    best_epoch: int
    train_rmse: float
    validation_rmse: float


def fit_user_embedding(
    model: nn.Module,
    personal_ratings_path: str,
    embedding_dim: int = 64,
    learning_rate: float = 0.03,
    reg_weight: float = 1e-3,
    max_epochs: int = 1000,
    patience: int = 50,
    validation_fraction: float = 0.2,
    seed: int = 42,
) -> PersonalizedUser:
    """Fit a new user embedding while keeping the pretrained model frozen."""

    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1.")

    if embedding_dim != model.user_embeddings.embedding_dim:                    #type: ignore
        raise ValueError("Embedding dimension does not match the model.")

    # Load personal ratings.
    ratings = pl.read_parquet(personal_ratings_path)

    film_ids = torch.tensor(
        ratings["film_idx"].to_numpy(),
        dtype=torch.long,
    )
    actual = torch.tensor(
        ratings["rating"].to_numpy(),
        dtype=torch.float32,
    )

    if len(actual) < 2:
        raise ValueError("At least two personal ratings are required.")

    # Freeze the pretrained model.
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    device = next(model.parameters()).device
    film_ids = film_ids.to(device)
    actual = actual.to(device)

    # Extract the fixed film representations and biases.
    with torch.no_grad():
        film_vectors = model.film_embeddings(film_ids).detach()                 #type: ignore
        film_biases = model.film_biases(film_ids).squeeze(-1).detach()          #type: ignore
        global_bias = model.global_bias.detach()                                #type: ignore

    # Deterministic train/validation split.
    generator = torch.Generator().manual_seed(seed)
    permutation = torch.randperm(len(actual), generator=generator)

    n_validation = max(1, round(len(actual) * validation_fraction))
    validation_indices = permutation[:n_validation].to(device)
    train_indices = permutation[n_validation:].to(device)

    # Only these two parameters will be optimised.
    user_embedding = nn.Parameter(
        torch.zeros(1, embedding_dim, device=device)
    )
    user_bias = nn.Parameter(torch.zeros(1, device=device))

    optimizer = torch.optim.Adam(
        [user_embedding, user_bias],
        lr=learning_rate,
    )

    best_validation_rmse = float("inf")
    best_epoch = 0
    best_state = None
    epochs_without_improvement = 0

    for epoch in range(1, max_epochs + 1):
        model.train(False)
        optimizer.zero_grad(set_to_none=True)

        # Predictions for the fitting ratings.
        train_film_vectors = film_vectors[train_indices]
        train_film_biases = film_biases[train_indices]
        train_actual = actual[train_indices]

        predictions = (
            global_bias
            + user_bias
            + train_film_biases
            + (train_film_vectors * user_embedding).sum(dim=-1)
        )

        mse_loss = torch.mean((predictions - train_actual) ** 2)

        regularisation_loss = (
            user_embedding.square().sum()
            + user_bias.square().sum()
        )

        loss = mse_loss + reg_weight * regularisation_loss

        loss.backward()
        optimizer.step()

        # Evaluate on ratings not used for fitting.
        with torch.no_grad():
            validation_predictions = (
                global_bias
                + user_bias
                + film_biases[validation_indices]
                + (
                    film_vectors[validation_indices] * user_embedding
                ).sum(dim=-1)
            )

            validation_rmse = torch.sqrt(
                torch.mean(
                    (validation_predictions - actual[validation_indices]) ** 2
                )
            ).item()

        if validation_rmse < best_validation_rmse:
            best_validation_rmse = validation_rmse
            best_epoch = epoch
            best_state = (
                user_embedding.detach().clone(),
                user_bias.detach().clone(),
            )
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= patience:
            break

    if best_state is None:
        raise RuntimeError("Personal embedding fitting failed.")

    # Restore the best validation checkpoint.
    user_embedding, user_bias = best_state

    with torch.no_grad():
        train_predictions = (
            global_bias
            + user_bias
            + film_biases[train_indices]
            + (film_vectors[train_indices] * user_embedding).sum(dim=-1)
        )

        train_rmse = torch.sqrt(
            torch.mean(
                (train_predictions - actual[train_indices]) ** 2
            )
        ).item()

    return PersonalizedUser(
        embedding=user_embedding.detach(),
        bias=user_bias.detach(),
        best_epoch=best_epoch,
        train_rmse=train_rmse,
        validation_rmse=best_validation_rmse,
    )
