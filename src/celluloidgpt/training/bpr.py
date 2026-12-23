# src/celluloidgpt/training/bpr.py
"""Training loop for Bayesian Personalised Ranking."""
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from celluloidgpt.data.dataset import BPRTripletDataset
from celluloidgpt.models.bpr import BPRMatrixFactorization, BiasedBPRMatrixFactorization, bpr_loss


def _run_epoch(
    model: BPRMatrixFactorization,
    loader: DataLoader,
    device: torch.device,
    reg_weight: float,
    optimizer: torch.optim.SparseAdam | None = None,
    dense_optimizer: torch.optim.Adam | None = None,
) -> dict[str, float]:
    """Run one training or validation epoch."""

    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    total_correct = 0
    total_score_difference = 0.0
    total_samples = 0

    for user_ids, positive_ids, negative_ids in loader:
        user_ids = user_ids.to(device)
        positive_ids = positive_ids.to(device)
        negative_ids = negative_ids.to(device)
        if training: 
            optimizer.zero_grad(set_to_none=True)
            if dense_optimizer is not None:
                dense_optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            positive_scores, negative_scores, reg_loss = model(
                user_ids,
                positive_ids,
                negative_ids,
            )

            loss = bpr_loss(
                positive_scores,
                negative_scores,
                reg_loss,
                reg_weight=reg_weight,
            )

            if training:
                loss.backward()
                optimizer.step()
                if dense_optimizer is not None:
                    dense_optimizer.step()

        batch_size = user_ids.size(0)
        total_loss += loss.item() * batch_size
        total_correct += (positive_scores > negative_scores).sum().item()
        total_score_difference += (positive_scores - negative_scores).sum().item()
        total_samples += batch_size

    if total_samples == 0: raise ValueError("The dataset contains no triplets.")

    return {
        "loss": total_loss / total_samples,
        "pairwise_accuracy": total_correct / total_samples,
        "mean_score_difference": (total_score_difference / total_samples)
    }


def train_bpr(
    model: BPRMatrixFactorization,
    train_path: str | Path,
    validation_path: str | Path,
    checkpoint_path: str | Path,
    epochs: int = 5,
    batch_size: int = 1024,
    read_batch_size: int = 100_000,
    learning_rate: float = 1e-3,
    reg_weight: float = 1e-4,
    patience: int = 2,
    device: str | torch.device | None = None,
) -> list[dict[str, float]]:
    """Train BPR matrix factorisation with validation-based early stopping."""

    if epochs <= 0: raise ValueError("epochs must be positive.")
    if patience <= 0: raise ValueError("patience must be positive.")
    if learning_rate <= 0: raise ValueError("learning_rate must be positive.")
    if reg_weight < 0: raise ValueError("reg_weight must be non-negative.")

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else: device = torch.device(device)

    model = model.to(device)

    train_dataset = BPRTripletDataset(
        train_path,
        batch_size=batch_size,
        read_batch_size=read_batch_size,
    )
    validation_dataset = BPRTripletDataset(
        validation_path,
        batch_size=batch_size,
        read_batch_size=read_batch_size,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=None,
        num_workers=0,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=None,
        num_workers=0,
    )

    optimizer = torch.optim.SparseAdam(
        [
            model.user_embeddings.weight,
            model.film_embeddings.weight,
        ],
        lr=learning_rate,
    )

    dense_parameters = [
        parameter
        for name, parameter in model.named_parameters()
        if name in {
            "user_biases.weight",
            "film_biases.weight",
            "global_bias",
        }
    ]
    dense_optimizer = torch.optim.Adam(dense_parameters, lr=learning_rate) if dense_parameters else None

    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    history: list[dict[str, float]] = []
    best_accuracy = float("-inf")
    best_epoch = 0
    epochs_without_improvement = 0

    print(f"Training on: {device}")

    for epoch in range(1, epochs + 1):
        train_metrics = _run_epoch(
            model=model,
            loader=train_loader,
            device=device,
            reg_weight=reg_weight,
            optimizer=optimizer,
            dense_optimizer=dense_optimizer,
        )

        validation_metrics = _run_epoch(
            model=model,
            loader=validation_loader,
            device=device,
            reg_weight=reg_weight,
        )

        epoch_metrics = {
            "epoch": float(epoch),
            "train_loss": train_metrics["loss"],
            "train_pairwise_accuracy": train_metrics[
                "pairwise_accuracy"
            ],
            "train_mean_score_difference": train_metrics[
                "mean_score_difference"
            ],
            "validation_loss": validation_metrics["loss"],
            "validation_pairwise_accuracy": validation_metrics[
                "pairwise_accuracy"
            ],
            "validation_mean_score_difference": validation_metrics[
                "mean_score_difference"
            ],
        }

        history.append(epoch_metrics)

        print(
            f"Epoch {epoch}/{epochs} | "
            f"Train loss: {train_metrics['loss']:.4f} | "
            f"Train accuracy: "
            f"{train_metrics['pairwise_accuracy']:.4f} | "
            f"Val loss: {validation_metrics['loss']:.4f} | "
            f"Val accuracy: "
            f"{validation_metrics['pairwise_accuracy']:.4f}"
        )

        current_accuracy = validation_metrics["pairwise_accuracy"]

        if current_accuracy > best_accuracy:
            best_accuracy = current_accuracy
            best_epoch = epoch
            epochs_without_improvement = 0

            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "validation_pairwise_accuracy": best_accuracy,
                    "config": {
                        "learning_rate": learning_rate,
                        "reg_weight": reg_weight,
                        "batch_size": batch_size,
                    },
                },
                checkpoint_path,
            )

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

    print(f"Best epoch: {best_epoch}")
    print(f"Best validation accuracy: {best_accuracy:.4f}")
    print(f"Checkpoint saved to: {checkpoint_path}")

    return history
