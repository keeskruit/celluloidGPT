
"""Training and evaluation utilities for collaborative filtering."""

from pathlib import Path

import torch
from torch import nn
from torch.optim import Adam
from torch.utils.data import DataLoader

from celluloidgpt.models.matrix_factorization import MatrixFactorization


def evaluate_model(
    model: MatrixFactorization,
    dataloader: DataLoader,
    device: torch.device,
) -> dict[str, float]:
    """Evaluate rating predictions using RMSE and MAE."""

    model.eval()

    squared_error_sum = 0.0
    absolute_error_sum = 0.0
    total = 0

    with torch.no_grad():
        for user_ids, film_ids, ratings in dataloader:
            user_ids = user_ids.to(device)
            film_ids = film_ids.to(device)
            ratings = ratings.to(device)

            predictions = model(user_ids, film_ids)

            squared_error_sum += (
                (predictions - ratings).square().sum().item()
            )
            absolute_error_sum += (
                (predictions - ratings).abs().sum().item()
            )
            total += ratings.numel()

    if total == 0:
        raise ValueError("Cannot evaluate an empty dataset.")

    return {
        "rmse": (squared_error_sum / total) ** 0.5,
        "mae": absolute_error_sum / total,
    }


def _get_project_root() -> Path:
    current = Path(__file__).resolve()
    for parent in current.parents:
        if (parent / "pyproject.toml").exists() or (parent / ".git").exists():
            return parent
    return current.parents[3]


def train_model(
    model: MatrixFactorization,
    train_loader: DataLoader,
    validation_loader: DataLoader,
    epochs: int = 5,
    learning_rate: float = 1e-3,
    reg_weight: float = 1e-4,
    device: torch.device | str | None = None,
) -> list[dict[str, float]]:
    """Train matrix factorisation and save the best validation checkpoint."""

    if epochs <= 0:
        raise ValueError("epochs must be positive.")
    if learning_rate <= 0:
        raise ValueError("learning_rate must be positive.")
    if reg_weight < 0:
        raise ValueError("reg_weight cannot be negative.")

    if device is None:
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
    else:
        device = torch.device(device)

    model = model.to(device)
    sparse_optimizer = torch.optim.SparseAdam(
        [
            model.user_embeddings.weight,
            model.film_embeddings.weight,
        ],
        lr=learning_rate,
    )

    dense_optimizer = Adam(
        [
            model.user_biases.weight,
            model.film_biases.weight,
            model.global_bias,
        ],
        lr=learning_rate,
    )
    criterion = nn.MSELoss()
    
    model_slug = model.__class__.__name__.strip().lower()
    project_root = _get_project_root()
    checkpoint_path = project_root / "checkpoints" / model_slug / "best_model.pt"
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    best_val_rmse = float("inf")
    history: list[dict[str, float]] = []

    print(f"Training on: {device}")

    for epoch in range(1, epochs + 1):
        model.train()

        squared_error_sum = 0.0
        absolute_error_sum = 0.0
        total = 0
        objective_sum = 0.0

        for user_ids, film_ids, ratings in train_loader:
            user_ids = user_ids.to(device)
            film_ids = film_ids.to(device)
            ratings = ratings.to(device)

            sparse_optimizer.zero_grad(set_to_none=True)
            dense_optimizer.zero_grad(set_to_none=True)

            predictions = model(user_ids, film_ids)
            mse_loss = criterion(predictions, ratings)

            # Regularise the embeddings and biases used in this batch.
            user_vectors = model.user_embeddings(user_ids)
            film_vectors = model.film_embeddings(film_ids)
            user_biases = model.user_biases(user_ids).squeeze(-1)
            film_biases = model.film_biases(film_ids).squeeze(-1)

            regularisation_loss = (
                user_vectors.square().sum(dim=1)
                + film_vectors.square().sum(dim=1)
                + user_biases.square()
                + film_biases.square()
            ).mean()

            loss = mse_loss + reg_weight * regularisation_loss

            loss.backward()
            sparse_optimizer.step()
            dense_optimizer.step()

            batch_size = ratings.numel()

            squared_error_sum += (
                (predictions.detach() - ratings).square().sum().item()
            )
            absolute_error_sum += (
                (predictions.detach() - ratings).abs().sum().item()
            )
            objective_sum += loss.detach().item() * batch_size
            total += batch_size

        if total == 0:
            raise ValueError("Cannot train on an empty dataset.")

        train_metrics = {
            "rmse": (squared_error_sum / total) ** 0.5,
            "mae": absolute_error_sum / total,
            "loss": objective_sum / total,
        }

        val_metrics = evaluate_model(
            model=model,
            dataloader=validation_loader,
            device=device,
        )

        epoch_metrics = {
            "epoch": float(epoch),
            "train_rmse": train_metrics["rmse"],
            "train_mae": train_metrics["mae"],
            "train_loss": train_metrics["loss"],
            "val_rmse": val_metrics["rmse"],
            "val_mae": val_metrics["mae"],
        }
        history.append(epoch_metrics)

        print(
            f"Epoch {epoch}/{epochs} | "
            f"Train RMSE: {train_metrics['rmse']:.4f} | "
            f"Train MAE: {train_metrics['mae']:.4f} | "
            f"Val RMSE: {val_metrics['rmse']:.4f} | "
            f"Val MAE: {val_metrics['mae']:.4f}"
        )

        if val_metrics["rmse"] < best_val_rmse:
            best_val_rmse = val_metrics["rmse"]

            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "sparse_optimizer_state_dict": sparse_optimizer.state_dict(),
                    "dense_optimizer_state_dict": dense_optimizer.state_dict(),
                    "val_rmse": val_metrics["rmse"],
                    "val_mae": val_metrics["mae"],
                },
                checkpoint_path,
            )

            print(f"Saved best checkpoint: {checkpoint_path}")

    return history
