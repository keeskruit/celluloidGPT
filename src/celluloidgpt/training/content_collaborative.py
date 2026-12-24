#src/celluloidgpt/training/content_collaborative.py
"""Training utilities for the content-aware collaborative recommender."""

from __future__ import annotations
import time
import warnings
from pathlib import Path
from typing import Any
import torch
import torch.nn.functional as F
from torch import nn
from celluloidgpt.models.content_collaborative import ContentAwareCollaborativeRecommender


def _make_optimizers(
    model: ContentAwareCollaborativeRecommender,
    sparse_lr: float,
    content_lr: float,
    bias_lr: float,
) -> tuple[torch.optim.Optimizer | None, torch.optim.Optimizer | None]:
    """Create separate optimizers for sparse factors, content, and biases."""
    sparse_parameters = [parameter for parameter in model.sparse_parameters() if parameter.requires_grad]
    content_parameters = [parameter for parameter in model.content_encoder.parameters() if parameter.requires_grad]
    bias_parameters = [parameter for module in (model.user_biases, model.film_biases) for parameter in module.parameters() if parameter.requires_grad]
    if model.global_bias.requires_grad:
        bias_parameters.append(model.global_bias)
    sparse_optimizer = (torch.optim.SparseAdam(sparse_parameters, lr=sparse_lr) if sparse_parameters else None)

    dense_groups = []
    if content_parameters:
        dense_groups.append({"params": content_parameters, "lr": content_lr, "name": "content"})
    if bias_parameters:
        dense_groups.append({"params": bias_parameters, "lr": bias_lr, "name": "biases"})
    dense_optimizer = (torch.optim.Adam(dense_groups) if dense_groups else None)
    return sparse_optimizer, dense_optimizer


def _clip_gradients(
    model: ContentAwareCollaborativeRecommender,
    max_norm: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Clip sparse and dense gradients separately."""
    dense_parameters = [parameter for parameter in model.parameters() if parameter.requires_grad and parameter.grad is not None and parameter.grad.layout == torch.strided]
    device = next(model.parameters()).device
    sparse_norm = torch.zeros((), device=device)
    if dense_parameters:
        dense_norm = nn.utils.clip_grad_norm_(dense_parameters, max_norm).detach()
    else:
        dense_norm = torch.zeros((), device=sparse_norm.device)
    return sparse_norm, dense_norm


def _move_metadata_to_device(
    metadata_dataset: Any,
    unique_film_ids: torch.Tensor,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Fetch metadata for unique film IDs and transfer it to the target device."""
    metadata = metadata_dataset.get_batch(unique_film_ids.cpu())
    return {
        key: value.to(device, non_blocking=True)
        for key, value in metadata.items()
        if key != "film_idx"
    }


def _autocast_context(device: torch.device, enabled: bool):
    """Return an autocast context; AMP is only enabled on CUDA."""
    return torch.amp.autocast(
        device_type=device.type,
        dtype=torch.float16,
        enabled=enabled and device.type == "cuda",
    )


def _run_training_epoch(
    model: ContentAwareCollaborativeRecommender,
    metadata_dataset: Any,
    train_dataset: Any,
    sparse_optimizer: torch.optim.Optimizer | None,
    dense_optimizer: torch.optim.Optimizer | None,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    *,
    lambda_user: float,
    lambda_residual: float,
    lambda_bias: float,
    amp: bool,
    max_grad_norm: float,
    max_batches: int | None,
    log_interval: int,
    epoch: int,
) -> dict[str, float]:
    """Run one training pass, optionally limited to a benchmark subset."""
    model.train()
    total_squared_error = 0.0
    total_absolute_error = 0.0
    total_interactions = 0
    total_unique_films = 0
    batches = 0
    started = time.perf_counter()
    last_log = started
    for batch_index, (user_ids, film_ids, ratings) in enumerate(train_dataset, start=1):
        if max_batches is not None and batch_index > max_batches: break
        with torch.profiler.record_function("data_transfer"):
            user_ids = user_ids.to(device, non_blocking=True)
            film_ids = film_ids.to(device, non_blocking=True)
            ratings = ratings.to(device, non_blocking=True)
        with torch.profiler.record_function("unique_films"):
            unique_film_ids, inverse_indices = torch.unique(film_ids, sorted=True, return_inverse=True)
        with torch.profiler.record_function("metadata_transfer"):
            metadata = _move_metadata_to_device(metadata_dataset, unique_film_ids, device)

        if sparse_optimizer is not None: sparse_optimizer.zero_grad(set_to_none=True)
        if dense_optimizer is not None: dense_optimizer.zero_grad(set_to_none=True)

        with torch.profiler.record_function("model_forward"):
            with _autocast_context(device, amp):
                predictions = model(
                    user_ids=user_ids,
                    film_ids=film_ids,
                    unique_film_ids=unique_film_ids,
                    film_inverse_indices=inverse_indices,
                    token_ids=metadata["token_ids"],
                    field_ids=metadata["field_ids"],
                    numeric_features=metadata["numeric_features"],
                    attention_mask=metadata["attention_mask"],
                )

        with torch.profiler.record_function("loss+regularization"):
            rating_loss = F.mse_loss(predictions.float(), ratings.float())
            user_reg, residual_reg, bias_reg = model.regularization(
                user_ids,
                unique_film_ids,
                regularize_users=model.user_embeddings.weight.requires_grad,
                regularize_film_residuals=model.film_residuals.weight.requires_grad,
                regularize_user_biases=model.user_biases.weight.requires_grad,
                regularize_film_biases=model.film_biases.weight.requires_grad,
            )

        loss = (rating_loss + lambda_user * user_reg + lambda_residual * residual_reg + lambda_bias * bias_reg)
        with torch.profiler.record_function("backward"):
            scaler.scale(loss).backward()

        with torch.profiler.record_function("gradient_unscale+clip"):
            if sparse_optimizer is not None: scaler.unscale_(sparse_optimizer)
            if dense_optimizer is not None: scaler.unscale_(dense_optimizer)
            sparse_grad_norm, dense_grad_norm = _clip_gradients(model, max_grad_norm)
                    
        with torch.profiler.record_function("optimizer_step"):
            if sparse_optimizer is not None: scaler.step(sparse_optimizer)
            if dense_optimizer is not None: scaler.step(dense_optimizer)
            scaler.update()

        errors = predictions.detach().float() - ratings.float()
        batch_size = ratings.numel()
        total_squared_error += float(errors.square().sum().item())
        total_absolute_error += float(errors.abs().sum().item())
        total_interactions += batch_size
        total_unique_films += unique_film_ids.numel()
        batches += 1

        if log_interval > 0 and batches % log_interval == 0:
            now = time.perf_counter()
            interval_seconds = now - last_log
            interval_batches = log_interval
            print(
                f"  Epoch {epoch:02d} | Batch {batches:,} | "
                f"{interval_batches / max(interval_seconds, 1e-9):.2f} batches/s | "
                f"{total_unique_films / batches:.1f} unique films/batch | "
                f"loss {float(rating_loss.detach().item()):.5f} | "
                f"grad norms sparse/dense "
                f"{sparse_grad_norm:.3f}/{dense_grad_norm:.3f}"
            )
            last_log = now

    elapsed = time.perf_counter() - started
    if total_interactions == 0: raise ValueError("The training dataset produced no interactions.")

    mse = total_squared_error / total_interactions
    return {
        "mse": mse,
        "rmse": mse**0.5,
        "mae": total_absolute_error / total_interactions,
        "interactions": float(total_interactions),
        "batches": float(batches),
        "unique_films_per_batch": total_unique_films / batches,
        "batches_per_second": batches / max(elapsed, 1e-9),
        "interactions_per_second": total_interactions / max(elapsed, 1e-9),
        "elapsed_seconds": elapsed,
    }


@torch.inference_mode()
def _run_validation(
    model: ContentAwareCollaborativeRecommender,
    metadata_dataset: Any,
    validation_dataset: Any,
    device: torch.device,
    *,
    amp: bool,
    max_batches: int | None,
) -> dict[str, float]:
    """Evaluate rating prediction without regularisation or optimizer updates."""

    model.eval()
    squared_error = 0.0
    absolute_error = 0.0
    total_interactions = 0
    batches = 0
    total_unique_films = 0
    started = time.perf_counter()
    for batch_index, (user_ids, film_ids, ratings) in enumerate(validation_dataset, start=1):
        if max_batches is not None and batch_index > max_batches: break
        user_ids = user_ids.to(device, non_blocking=True)
        film_ids = film_ids.to(device, non_blocking=True)
        ratings = ratings.to(device, non_blocking=True)
        unique_film_ids, inverse_indices = torch.unique(film_ids, sorted=True, return_inverse=True)
        metadata = _move_metadata_to_device(metadata_dataset, unique_film_ids, device)

        with _autocast_context(device, amp):
            predictions = model(
                user_ids=user_ids,
                film_ids=film_ids,
                unique_film_ids=unique_film_ids,
                film_inverse_indices=inverse_indices,
                token_ids=metadata["token_ids"],
                field_ids=metadata["field_ids"],
                numeric_features=metadata["numeric_features"],
                attention_mask=metadata["attention_mask"],
            )

        errors = predictions.float() - ratings.float()
        squared_error += float(errors.square().sum().item())
        absolute_error += float(errors.abs().sum().item())
        total_interactions += ratings.numel()
        total_unique_films += unique_film_ids.numel()
        batches += 1

    if total_interactions == 0: raise ValueError("The validation dataset produced no interactions.")
    elapsed = time.perf_counter() - started
    mse = squared_error / total_interactions

    return {
        "mse": mse,
        "rmse": mse**0.5,
        "mae": absolute_error / total_interactions,
        "interactions": float(total_interactions),
        "batches": float(batches),
        "unique_films_per_batch": total_unique_films / batches,
        "batches_per_second": batches / max(elapsed, 1e-9),
        "elapsed_seconds": elapsed,
    }


@torch.inference_mode()
def _content_residual_diagnostics(
    model: ContentAwareCollaborativeRecommender,
    metadata_dataset: Any,
    device: torch.device,
    film_interaction_counts: torch.Tensor | None,
    *,
    amp: bool,
    sample_size: int = 2048,
) -> dict[str, float]:
    """Measure content/residual norms and residual norms by film-frequency bucket."""

    model.eval()
    film_ids = torch.as_tensor(metadata_dataset.film_ids, dtype=torch.long)
    sample_ids = film_ids[: min(sample_size, film_ids.numel())]
    sample_metadata = _move_metadata_to_device(metadata_dataset, sample_ids, device)

    with _autocast_context(device, amp):
        content_vectors = model.content_encoder(
            token_ids=sample_metadata["token_ids"],
            field_ids=sample_metadata["field_ids"],
            numeric_features=sample_metadata["numeric_features"],
            attention_mask=sample_metadata["attention_mask"],
        )

    residual_vectors = model.film_residuals(sample_ids.to(device))
    content_norms = content_vectors.float().norm(dim=-1)
    residual_norms = residual_vectors.float().norm(dim=-1)

    mean_content_norm = float(content_norms.mean().item())
    mean_residual_norm = float(residual_norms.mean().item())

    diagnostics = {
        "mean_content_norm": mean_content_norm,
        "mean_residual_norm": mean_residual_norm,
        "residual_content_norm_ratio": mean_residual_norm / max(mean_content_norm, 1e-12),
    }

    if film_interaction_counts is not None:
        counts = torch.as_tensor(film_interaction_counts).flatten()
        if counts.numel() != model.film_residuals.num_embeddings: raise ValueError("film_interaction_counts must contain one count per encoded film.")
        all_residual_norms = (model.film_residuals.weight.detach().float().norm(dim=-1).cpu())
        counts = counts.cpu()
        buckets = (
            ("1_5", 1, 5),
            ("6_20", 6, 20),
            ("21_100", 21, 100),
            ("101_1000", 101, 1000),
            ("gt_1000", 1001, None),
        )
        for name, lower, upper in buckets:
            mask = counts >= lower
            if upper is not None:
                mask &= counts <= upper
            if mask.any():
                diagnostics[f"residual_norm_bucket_{name}"] = float(all_residual_norms[mask].mean().item())
                diagnostics[f"residual_bucket_count_{name}"] = float(mask.sum().item())
    return diagnostics


def train_content_aware_collaborative(
    model: ContentAwareCollaborativeRecommender,
    metadata_dataset: Any,
    train_dataset: Any,
    val_dataset: Any,
    checkpoint_path: str | Path,
    device: torch.device,
    *,
    sparse_lr: float = 1e-3,
    content_lr: float = 3e-4,
    bias_lr: float = 1e-3,
    lambda_user: float = 1e-4,
    lambda_residual: float = 1e-3,
    lambda_bias: float = 1e-4,
    max_epochs: int = 20,
    patience: int = 3,
    benchmark_max_train_batches: int | None = None,
    benchmark_max_val_batches: int | None = None,
    amp: bool = True,
    max_grad_norm: float = 1.0,
    log_interval: int = 50,
    film_interaction_counts: torch.Tensor | None = None,
) -> list[dict[str, float]]:
    """Train the content-aware collaborative recommender.

    Supplying either benchmark batch limit activates benchmark mode. Benchmark
    runs never save checkpoints and never trigger early stopping.
    """
    if max_epochs <= 0:                                                                 raise ValueError("max_epochs must be positive.")
    if patience <= 0:                                                                   raise ValueError("patience must be positive.")
    if max_grad_norm <= 0:                                                              raise ValueError("max_grad_norm must be positive.")
    if benchmark_max_train_batches is not None and benchmark_max_train_batches <= 0:    raise ValueError("benchmark_max_train_batches must be positive.")
    if benchmark_max_val_batches is not None and benchmark_max_val_batches <= 0:        raise ValueError("benchmark_max_val_batches must be positive.")
    device = torch.device(device)
    model = model.to(device)

    if device.type != "cuda" and amp:
        warnings.warn("AMP is only enabled on CUDA; disabling AMP.", stacklevel=2)
        amp = False

    sparse_optimizer, dense_optimizer = _make_optimizers(model, sparse_lr, content_lr, bias_lr)
    scaler = torch.amp.GradScaler("cuda", enabled=amp and device.type == "cuda")
    benchmark_mode = (benchmark_max_train_batches is not None or benchmark_max_val_batches is not None)

    history: list[dict[str, float]] = []
    best_validation_rmse = float("inf")
    epochs_without_improvement = 0

    if benchmark_mode:
        print(
            "BENCHMARK MODE | "
            f"train batches={benchmark_max_train_batches or 'unlimited'} | "
            f"validation batches={benchmark_max_val_batches or 'unlimited'} | "
            "checkpoints disabled"
        )

    for epoch in range(1, max_epochs + 1):
        if hasattr(train_dataset, "set_epoch"):
            train_dataset.set_epoch(epoch)

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        train_metrics = _run_training_epoch(
            model=model,
            metadata_dataset=metadata_dataset,
            train_dataset=train_dataset,
            sparse_optimizer=sparse_optimizer,
            dense_optimizer=dense_optimizer,
            scaler=scaler,
            device=device,
            lambda_user=lambda_user,
            lambda_residual=lambda_residual,
            lambda_bias=lambda_bias,
            amp=amp,
            max_grad_norm=max_grad_norm,
            max_batches=benchmark_max_train_batches,
            log_interval=log_interval,
            epoch=epoch,
        )

        validation_metrics = _run_validation(
            model=model,
            metadata_dataset=metadata_dataset,
            validation_dataset=val_dataset,
            device=device,
            amp=amp,
            max_batches=benchmark_max_val_batches,
        )

        diagnostics = _content_residual_diagnostics(
            model=model,
            metadata_dataset=metadata_dataset,
            device=device,
            film_interaction_counts=film_interaction_counts,
            amp=amp,
        )

        peak_memory_gb = (
            torch.cuda.max_memory_allocated(device) / (1024**3)
            if device.type == "cuda"
            else 0.0
        )

        epoch_metrics = {
            "epoch"                             : float(epoch),
            "train_mse"                         : train_metrics["mse"],
            "train_rmse"                        : train_metrics["rmse"],
            "train_mae"                         : train_metrics["mae"],
            "train_batches"                     : train_metrics["batches"],
            "train_interactions"                : train_metrics["interactions"],
            "train_batches_per_second"          : train_metrics["batches_per_second"],
            "train_interactions_per_second"     : train_metrics["interactions_per_second"],
            "train_unique_films_per_batch"      : train_metrics["unique_films_per_batch"],
            "train_elapsed_seconds"             : train_metrics["elapsed_seconds"],
            "validation_mse"                    : validation_metrics["mse"],
            "validation_rmse"                   : validation_metrics["rmse"],
            "validation_mae"                    : validation_metrics["mae"],
            "validation_batches_per_second"     : validation_metrics["batches_per_second"],
            "validation_unique_films_per_batch" : validation_metrics["unique_films_per_batch"],
            "peak_gpu_memory_gb": peak_memory_gb,
            **diagnostics,
        }
        history.append(epoch_metrics)

        print(
            f"\nEpoch {epoch:02d}/{max_epochs} | "
            f"Train RMSE {train_metrics['rmse']:.5f} | "
            f"Val RMSE {validation_metrics['rmse']:.5f} | "
            f"Val MAE {validation_metrics['mae']:.5f}"
        )
        print(
            f"  Throughput: {train_metrics['batches_per_second']:.2f} batches/s, "
            f"{train_metrics['interactions_per_second']:.0f} interactions/s | "
            f"{train_metrics['unique_films_per_batch']:.1f} unique films/batch"
        )
        print(
            f"  Norms: content {diagnostics['mean_content_norm']:.4f}, "
            f"residual {diagnostics['mean_residual_norm']:.4f}, "
            f"ratio {diagnostics['residual_content_norm_ratio']:.4f} | "
            f"peak VRAM {peak_memory_gb:.2f} GB"
        )

        if benchmark_mode:
            print("Benchmark pass complete; no checkpoint was written.")
            break

        if validation_metrics["rmse"] < best_validation_rmse:
            best_validation_rmse = validation_metrics["rmse"]
            epochs_without_improvement = 0

            checkpoint_path = Path(checkpoint_path)
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "sparse_optimizer_state_dict": (
                        sparse_optimizer.state_dict()
                        if sparse_optimizer is not None
                        else None
                    ),
                    "dense_optimizer_state_dict": (
                        dense_optimizer.state_dict()
                        if dense_optimizer is not None
                        else None
                    ),
                    "validation_rmse": validation_metrics["rmse"],
                    "validation_mae": validation_metrics["mae"],
                    "config": {
                        "sparse_lr": sparse_lr,
                        "content_lr": content_lr,
                        "bias_lr": bias_lr,
                        "lambda_user": lambda_user,
                        "lambda_residual": lambda_residual,
                        "lambda_bias": lambda_bias,
                        "amp": amp,
                    },
                },
                checkpoint_path,
            )
            print(f"  Saved best checkpoint: {checkpoint_path}")
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= patience:
            print(f"Early stopping after epoch {epoch}.")
            break

    if not benchmark_mode:
        print(f"Best validation RMSE: {best_validation_rmse:.6f}")

    return history
