
"""Evaluation metrics for rating prediction."""

import torch


def rmse(
    predictions: torch.Tensor,
    targets: torch.Tensor,
) -> torch.Tensor:
    """Calculate root mean squared error."""
    return torch.sqrt(torch.mean((predictions - targets) ** 2))


def mae(
    predictions: torch.Tensor,
    targets: torch.Tensor,
) -> torch.Tensor:
    """Calculate mean absolute error."""
    return torch.mean(torch.abs(predictions - targets))
