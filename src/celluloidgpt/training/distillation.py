# src/celluloidgpt/training/distillation.py
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader


def _run_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> dict[str, float]:
    """Run one training or validation epoch."""

    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    total_cosine_similarity = 0.0
    total_samples = 0

    with torch.set_grad_enabled(training):
        for batch in dataloader:
            token_ids = batch["token_ids"].to(device, non_blocking=True)
            field_ids = batch["field_ids"].to(device, non_blocking=True)
            numeric_features = batch["numeric_features"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            targets = batch["teacher_embedding"].to(device, non_blocking=True)
            predictions = model(
                token_ids=token_ids,
                field_ids=field_ids,
                numeric_features=numeric_features,
                attention_mask=attention_mask,
            )
            loss = F.mse_loss(predictions, targets)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
            batch_size = targets.size(0)
            cosine_similarity = F.cosine_similarity(
                predictions.detach(),
                targets,
                dim=1,
            )
            total_loss += loss.item() * batch_size
            total_cosine_similarity += cosine_similarity.sum().item()
            total_samples += batch_size

    if total_samples == 0: raise ValueError("The dataloader produced no samples.")
    mean_loss = total_loss / total_samples
    return {
        "mse": mean_loss,
        "rmse": mean_loss**0.5,
        "cosine_similarity": total_cosine_similarity / total_samples,
    }


def train_content_encoder(
    model: nn.Module,
    train_loader: DataLoader,
    validation_loader: DataLoader,
    device: torch.device,
    checkpoint_path: str | Path,
    epochs: int = 30,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-5,
    patience: int = 5,
) -> list[dict[str, float]]:
    """Train a content encoder to distil collaborative film embeddings."""

    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    model = model.to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )

    best_validation_mse = float("inf")
    epochs_without_improvement = 0
    history = []

    for epoch in range(1, epochs + 1):
        train_metrics = _run_epoch(
            model=model,
            dataloader=train_loader,
            device=device,
            optimizer=optimizer,
        )

        validation_metrics = _run_epoch(
            model=model,
            dataloader=validation_loader,
            device=device,
        )

        epoch_metrics = {
            "epoch": epoch,
            "train_mse": train_metrics["mse"],
            "train_rmse": train_metrics["rmse"],
            "train_cosine_similarity": train_metrics["cosine_similarity"],
            "validation_mse": validation_metrics["mse"],
            "validation_rmse": validation_metrics["rmse"],
            "validation_cosine_similarity": validation_metrics[
                "cosine_similarity"
            ],
        }
        history.append(epoch_metrics)

        print(
            f"Epoch {epoch:02d}/{epochs} | "
            f"Train MSE: {train_metrics['mse']:.6f} | "
            f"Val MSE: {validation_metrics['mse']:.6f} | "
            f"Val cosine: "
            f"{validation_metrics['cosine_similarity']:.4f}"
        )

        if validation_metrics["mse"] < best_validation_mse:
            best_validation_mse = validation_metrics["mse"]
            epochs_without_improvement = 0

            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "validation_mse": validation_metrics["mse"],
                    "validation_rmse": validation_metrics["rmse"],
                    "validation_cosine_similarity": validation_metrics[
                        "cosine_similarity"
                    ],
                },
                checkpoint_path,
            )
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= patience:
            print(f"Early stopping after epoch {epoch}.")
            break

    print(f"Best validation MSE: {best_validation_mse:.6f}")
    print(f"Best checkpoint saved to: {checkpoint_path}")

    return history
