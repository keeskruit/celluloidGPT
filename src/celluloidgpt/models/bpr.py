"""Bayesian Personalised Ranking matrix factorisation."""

import torch
import torch.nn.functional as F
from torch import nn


class BPRMatrixFactorization(nn.Module):
    """Learn user and film embeddings for pairwise ranking."""

    def __init__(self, num_users: int, num_films: int, embedding_dim: int = 64) -> None:
        super().__init__()
        if num_users <= 0 or num_films <= 0: raise ValueError("Number of users and films must be positive.")
        if embedding_dim <= 0: raise ValueError("embedding_dim must be positive.")
        self.user_embeddings = nn.Embedding(num_users, embedding_dim, sparse=True)
        self.film_embeddings = nn.Embedding(num_films, embedding_dim, sparse=True)
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        nn.init.normal_(self.user_embeddings.weight, std=0.05)
        nn.init.normal_(self.film_embeddings.weight, std=0.05)

    def score(
        self,
        user_ids: torch.Tensor,
        film_ids: torch.Tensor,
    ) -> torch.Tensor:
        user_vectors = self.user_embeddings(user_ids)
        film_vectors = self.film_embeddings(film_ids)
        return (user_vectors * film_vectors).sum(dim=-1)

    def forward(
        self,
        user_ids: torch.Tensor,
        positive_film_ids: torch.Tensor,
        negative_film_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return positive scores, negative scores and regularisation."""
        user_vectors = self.user_embeddings(user_ids)
        positive_vectors = self.film_embeddings(positive_film_ids)
        negative_vectors = self.film_embeddings(negative_film_ids)
        positive_scores = (user_vectors * positive_vectors).sum(dim=-1)
        negative_scores = (user_vectors * negative_vectors).sum(dim=-1)
        regularisation_loss = (
            user_vectors.square().sum(dim=-1)
            + positive_vectors.square().sum(dim=-1)
            + negative_vectors.square().sum(dim=-1)
        ).mean()
        return positive_scores, negative_scores, regularisation_loss


def bpr_loss(
    positive_scores: torch.Tensor,
    negative_scores: torch.Tensor,
    regularisation_loss: torch.Tensor,
    reg_weight: float = 1e-4,
) -> torch.Tensor:
    """Calculate the regularised Bayesian Personalised Ranking loss."""
    if reg_weight < 0: raise ValueError("reg_weight must be non-negative.")
    ranking_loss = F.softplus(negative_scores - positive_scores).mean()
    return ranking_loss + reg_weight * regularisation_loss
