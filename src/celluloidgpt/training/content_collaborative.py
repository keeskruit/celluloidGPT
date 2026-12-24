# src/celluloidgpt/models/content_collaborative.py

"""Training utilities for the content-collaborative recommender."""

from pathlib import Path
import torch
from torch import nn
from tqdm.auto import tqdm
from celluloidgpt.data.dataset import FilmMetadataDataset, RatingsDataset
from celluloidgpt.models.content_collaborative import ContentCollaborativeRecommender


@torch.no_grad()
def precompute_film_embeddings(
    content_encoder: nn.Module,
    metadata_dataset: FilmMetadataDataset,
    batch_size: int = 1024,
    device: torch.device | str = "cuda",
    output_path: str | Path | None = None,
) -> torch.Tensor:
    """Precompute one content embedding for every film."""
    if batch_size <= 0: raise ValueError("batch_size must be positive.")
    device = torch.device(device)
    content_encoder.to(device)
    was_training = content_encoder.training
    content_encoder.eval()
    film_ids = torch.tensor(metadata_dataset.film_ids, dtype=torch.long)
    if film_ids.numel() == 0: raise ValueError("Metadata dataset contains no films.")
    num_films = int(film_ids.max()) + 1
    embedding_matrix = None
    try:
        for start in range(0, len(film_ids), batch_size):
            batch_film_ids = film_ids[start : start + batch_size]
            metadata = metadata_dataset.get_batch(batch_film_ids)
            embeddings = content_encoder(
                token_ids=metadata["token_ids"].to(device),
                field_ids=metadata["field_ids"].to(device),
                numeric_features=metadata["numeric_features"].to(device),
                attention_mask=metadata["attention_mask"].to(device),
            )
            if embedding_matrix is None:
                embedding_matrix = torch.zeros(
                    num_films,
                    embeddings.shape[-1],
                    dtype=embeddings.dtype,
                    device="cpu",
                )
            embedding_matrix[batch_film_ids] = embeddings.cpu()

    finally:
        content_encoder.train(was_training)
    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(embedding_matrix, output_path)
    return embedding_matrix                                     # type: ignore


def create_optimizers(
    model: ContentCollaborativeRecommender,
    sparse_lr: float = 1e-3,
    dense_lr: float = 1e-3,
) -> tuple[torch.optim.Optimizer, torch.optim.Optimizer]:
    """Create separate optimizers for sparse and dense parameters."""
    sparse_parameters = [model.user_embeddings.weight, model.film_residuals.weight]
    sparse_parameter_ids = {id(parameter) for parameter in sparse_parameters}
    dense_parameters = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad
        and id(parameter) not in sparse_parameter_ids
    ]

    sparse_optimizer = torch.optim.SparseAdam(sparse_parameters, lr=sparse_lr)
    dense_optimizer = torch.optim.Adam(dense_parameters, lr=dense_lr)
    return sparse_optimizer, dense_optimizer


def train_one_epoch(
    model: ContentCollaborativeRecommender,
    ratings_dataset: RatingsDataset,
    content_embedding_matrix: torch.Tensor,
    sparse_optimizer: torch.optim.Optimizer,
    dense_optimizer: torch.optim.Optimizer,
    device: torch.device,
    reg_weight: float = 1e-4,
) -> dict[str, float]:
    """Train the model for one epoch."""
    model.train()
    model.content_encoder.eval()
    total_squared_error = 0.0
    total_loss = 0.0
    total_samples = 0
    progress_bar = tqdm(
        ratings_dataset,
        desc="Training",
        unit="batch",
        dynamic_ncols=True,
    )

    for batch_idx, (user_ids, film_ids, ratings) in enumerate(progress_bar, start=1):
        user_ids = user_ids.to(device)
        film_ids = film_ids.to(device)
        ratings = ratings.to(device)

        # Retrieve each unique film embedding only once.
        unique_film_ids, inverse_indices = torch.unique(film_ids, return_inverse=True)
        unique_embeddings = content_embedding_matrix[unique_film_ids]
        batch_embeddings = unique_embeddings[inverse_indices]
        sparse_optimizer.zero_grad()
        dense_optimizer.zero_grad()
        predictions = model.score(user_ids, film_ids, batch_embeddings)
        mse_loss = torch.mean((predictions - ratings).pow(2))
        regularization = model.regularization(user_ids, film_ids)
        loss = mse_loss + reg_weight * regularization
        loss.backward()
        sparse_optimizer.step()
        dense_optimizer.step()

        batch_size = ratings.size(0)
        total_squared_error += torch.sum((predictions.detach() - ratings).pow(2)).item()
        total_loss += loss.item() * batch_size
        total_samples += batch_size
        progress_bar.set_postfix(loss=f"{loss.item():.4f}")

    if total_samples == 0: raise ValueError("Training dataset produced no interactions.")
    return {
        "mse": total_squared_error / total_samples,
        "rmse": (total_squared_error / total_samples) ** 0.5,
        "loss": total_loss / total_samples,
    }


@torch.no_grad()
def evaluate(
    model: ContentCollaborativeRecommender,
    ratings_dataset: RatingsDataset,
    content_embedding_matrix: torch.Tensor,
    device: torch.device,
) -> dict[str, float]:
    """Evaluate the model using RMSE and MAE."""
    model.eval()

    total_squared_error = 0.0
    total_absolute_error = 0.0
    total_samples = 0
    progress_bar = tqdm(
        ratings_dataset,
        desc="Validation",
        unit="batch",
        dynamic_ncols=True,
    )

    for batch_idx, (user_ids, film_ids, ratings) in enumerate(progress_bar, start=1):
        user_ids = user_ids.to(device)
        film_ids = film_ids.to(device)
        ratings = ratings.to(device)

        unique_film_ids, inverse_indices = torch.unique(film_ids, return_inverse=True)
        unique_embeddings = content_embedding_matrix[unique_film_ids]
        batch_embeddings = unique_embeddings[inverse_indices]
        predictions = model.score(
            user_ids,
            film_ids,
            batch_embeddings,
        )

        errors = predictions - ratings

        total_squared_error += errors.pow(2).sum().item()
        total_absolute_error += errors.abs().sum().item()
        total_samples += ratings.size(0)
        progress_bar.set_postfix(mse=f"{total_squared_error / total_samples:.4f}")

    if total_samples == 0: raise ValueError("Evaluation dataset produced no interactions.")
    mse = total_squared_error / total_samples
    return {
        "mse": mse,
        "rmse": mse ** 0.5,
        "mae": total_absolute_error / total_samples,
    }


def train_content_collaborative(
    model: ContentCollaborativeRecommender,
    mf_model: nn.Module,
    content_embedding_matrix: torch.Tensor,
    train_dataset: RatingsDataset,
    val_dataset: RatingsDataset,
    checkpoint_path: str | Path,
    device: torch.device | str = "cuda",
    epochs: int = 10,
    sparse_lr: float = 1e-3,
    dense_lr: float = 1e-3,
    reg_weight: float = 1e-4,
    patience: int = 3,
) -> list[dict[str, float]]:
    """Initialise from MF and train the content-collaborative model."""
    if epochs <= 0 or patience <= 0: raise ValueError("epochs and patience must be positive.")
    device = torch.device(device)
    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    model.to(device)
    mf_model.to(device)
    mf_model.eval()

    # Freeze the content encoder throughout Stage 3.
    model.content_encoder.requires_grad_(False)
    model.content_encoder.eval()
    content_embedding_matrix = content_embedding_matrix.to(device)

    # Start from the existing MF solution.
    model.initialize_from_mf(mf_model=mf_model, content_embedding_matrix=content_embedding_matrix)
    sparse_optimizer, dense_optimizer = create_optimizers(model, sparse_lr=sparse_lr, dense_lr=dense_lr)

    history = []
    best_val_rmse = float("inf")
    epochs_without_improvement = 0

    for epoch in range(1, epochs + 1):
        train_metrics = train_one_epoch(
            model=model,
            ratings_dataset=train_dataset,
            content_embedding_matrix=content_embedding_matrix,
            sparse_optimizer=sparse_optimizer,
            dense_optimizer=dense_optimizer,
            device=device,
            reg_weight=reg_weight,
        )

        val_metrics = evaluate(
            model=model,
            ratings_dataset=val_dataset,
            content_embedding_matrix=content_embedding_matrix,
            device=device,
        )

        metrics = {
            "epoch": epoch,
            "train_rmse": train_metrics["rmse"],
            "train_loss": train_metrics["loss"],
            "val_rmse": val_metrics["rmse"],
            "val_mae": val_metrics["mae"],
        }
        history.append(metrics)

        print(
            f"Epoch {epoch:02d}/{epochs} | "
            f"Train RMSE: {train_metrics['rmse']:.6f} | "
            f"Val RMSE: {val_metrics['rmse']:.6f} | "
            f"Val MAE: {val_metrics['mae']:.6f}"
        )

        if val_metrics["rmse"] < best_val_rmse:
            best_val_rmse = val_metrics["rmse"]
            epochs_without_improvement = 0

            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "val_rmse": best_val_rmse,
                    "val_mae": val_metrics["mae"],
                },
                checkpoint_path,
            )

            print("  Saved new best checkpoint.")

        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= patience:
            print("Early stopping triggered.")
            break

    # Restore the best validation checkpoint.
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )
    model.load_state_dict(checkpoint["model_state_dict"])

    print(
        f"Best checkpoint: epoch {checkpoint['epoch']} | "
        f"Val RMSE: {checkpoint['val_rmse']:.6f}"
    )

    return history



def train_content_adaptation(
    model: ContentCollaborativeRecommender,
    mf_model: nn.Module,
    content_embedding_matrix: torch.Tensor,
    train_dataset: RatingsDataset,
    val_dataset: RatingsDataset,
    checkpoint_path: str | Path,
    device: torch.device | str = "cuda",
    epochs: int = 10,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 3,
) -> list[dict[str, float]]:
    """Train a content projection while preserving the MF solution."""

    from tqdm.auto import tqdm

    if epochs <= 0 or patience <= 0:
        raise ValueError("epochs and patience must be positive.")

    device = torch.device(device)
    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    model.to(device)
    mf_model.to(device)
    mf_model.eval()

    content_embedding_matrix = content_embedding_matrix.to(device)

    # Initialise all collaborative parameters from MF.
    model.initialize_from_mf(
        mf_model=mf_model,
        content_embedding_matrix=content_embedding_matrix,
    )

    # Start with the exact MF film embeddings and no content adjustment.
    with torch.no_grad():
        model.content_projection.weight.zero_()
        model.film_residuals.weight.copy_(
            mf_model.film_embeddings.weight
        )

    # Freeze everything except the content projection.
    model.requires_grad_(False)
    model.content_projection.weight.requires_grad_(True)

    model.eval()
    optimizer = torch.optim.Adam(
        [model.content_projection.weight],
        lr=learning_rate,
        weight_decay=weight_decay,
    )

    # Verify that initialization reproduces MF predictions.
    with torch.no_grad():
        test_users = torch.tensor([0, 1, 2], device=device)
        test_films = torch.tensor([0, 1, 2], device=device)

        mf_predictions = mf_model(test_users, test_films)
        initial_predictions = model.score(
            test_users,
            test_films,
            content_embedding_matrix[test_films],
        )

        max_difference = (
            mf_predictions - initial_predictions
        ).abs().max().item()

    print(f"Initial MF prediction difference: {max_difference:.8f}")

    if max_difference > 1e-5:
        raise RuntimeError(
            "Content adaptation initialization does not reproduce MF."
        )

    history = []
    best_val_rmse = float("inf")
    epochs_without_improvement = 0

    for epoch in range(1, epochs + 1):
        # ---------------------------------------------------------
        # Training
        # ---------------------------------------------------------
        model.eval()
        squared_error_sum = 0.0
        total_interactions = 0

        progress = tqdm(
            train_dataset,
            desc=f"Epoch {epoch:02d} Training",
            unit="batch",
            dynamic_ncols=True,
        )

        for user_ids, film_ids, ratings in progress:
            user_ids = user_ids.to(device)
            film_ids = film_ids.to(device)
            ratings = ratings.to(device)

            unique_films, inverse_indices = torch.unique(
                film_ids,
                return_inverse=True,
            )

            unique_embeddings = content_embedding_matrix[unique_films]
            batch_embeddings = unique_embeddings[inverse_indices]

            optimizer.zero_grad(set_to_none=True)

            predictions = model.score(
                user_ids,
                film_ids,
                batch_embeddings,
            )

            mse_loss = (predictions - ratings).pow(2).mean()

            mse_loss.backward()
            optimizer.step()

            squared_error_sum += (
                predictions.detach() - ratings
            ).pow(2).sum().item()

            total_interactions += ratings.numel()

            progress.set_postfix(
                mse=f"{mse_loss.item():.4f}"
            )

        train_rmse = (
            squared_error_sum / total_interactions
        ) ** 0.5

        # ---------------------------------------------------------
        # Validation
        # ---------------------------------------------------------
        val_metrics = evaluate(
            model=model,
            ratings_dataset=val_dataset,
            content_embedding_matrix=content_embedding_matrix,
            device=device,
        )

        metrics = {
            "epoch": epoch,
            "train_rmse": train_rmse,
            "val_rmse": val_metrics["rmse"],
            "val_mae": val_metrics["mae"],
        }

        history.append(metrics)

        print(
            f"Epoch {epoch:02d}/{epochs} | "
            f"Train RMSE: {train_rmse:.6f} | "
            f"Val RMSE: {val_metrics['rmse']:.6f} | "
            f"Val MAE: {val_metrics['mae']:.6f}"
        )

        if val_metrics["rmse"] < best_val_rmse:
            best_val_rmse = val_metrics["rmse"]
            epochs_without_improvement = 0

            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "val_rmse": best_val_rmse,
                    "val_mae": val_metrics["mae"],
                },
                checkpoint_path,
            )

            print("  Saved new best checkpoint.")

        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= patience:
            print("Early stopping triggered.")
            break

    # Restore the best checkpoint.
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )

    model.load_state_dict(checkpoint["model_state_dict"])

    print(
        f"Best checkpoint: epoch {checkpoint['epoch']} | "
        f"Val RMSE: {checkpoint['val_rmse']:.6f}"
    )

    return history
