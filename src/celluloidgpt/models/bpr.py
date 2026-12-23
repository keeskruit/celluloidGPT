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

    def regularisation(
        self,
        user_ids: torch.Tensor,
        positive_film_ids: torch.Tensor,
        negative_film_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Calculate embedding regularisation."""
        user_vectors = self.user_embeddings(user_ids)
        positive_vectors = self.film_embeddings(positive_film_ids)
        negative_vectors = self.film_embeddings(negative_film_ids)
        return (
            user_vectors.square().sum(dim=-1)
            + positive_vectors.square().sum(dim=-1)
            + negative_vectors.square().sum(dim=-1)
        ).mean()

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
        regularisation_loss = self.regularisation(user_ids, positive_film_ids, negative_film_ids)
        return positive_scores, negative_scores, regularisation_loss


class BiasedBPRMatrixFactorization(BPRMatrixFactorization):
    """BPR matrix factorisation with user and film biases."""

    def __init__(
        self,
        num_users: int,
        num_films: int,
        embedding_dim: int = 64,
    ) -> None:
        super().__init__(num_users, num_films, embedding_dim)

        self.user_biases = nn.Embedding(num_users, 1)
        self.film_biases = nn.Embedding(num_films, 1)
        self.global_bias = nn.Parameter(torch.zeros(1))

        nn.init.zeros_(self.user_biases.weight)
        nn.init.zeros_(self.film_biases.weight)

    def score(
        self,
        user_ids: torch.Tensor,
        film_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Calculate preference scores including biases."""
        interaction = super().score(user_ids, film_ids)
        user_bias = self.user_biases(user_ids).squeeze(-1)
        film_bias = self.film_biases(film_ids).squeeze(-1)
        return (self.global_bias + user_bias + film_bias + interaction)

    def regularisation(
        self,
        user_ids: torch.Tensor,
        positive_film_ids: torch.Tensor,
        negative_film_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Regularise embeddings and bias terms."""
        embedding_reg = super().regularisation(user_ids, positive_film_ids, negative_film_ids)
        user_bias = self.user_biases(user_ids).squeeze(-1)
        positive_bias = self.film_biases(positive_film_ids).squeeze(-1)
        negative_bias = self.film_biases(negative_film_ids).squeeze(-1)
        bias_reg = (user_bias.square() + positive_bias.square() + negative_bias.square()).mean()
        return embedding_reg + bias_reg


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
