
"""Biased matrix factorisation model for movie ratings."""

import torch
from torch import nn


class MatrixFactorization(nn.Module):
    """Predict user ratings using latent embeddings and bias terms."""

    def __init__(
        self,
        num_users: int,
        num_films: int,
        embedding_dim: int = 64,
    ) -> None:
        super().__init__()

        if num_users <= 0 or num_films <= 0:
            raise ValueError("Number of users and films must be positive.")
        if embedding_dim <= 0:
            raise ValueError("Embedding dimension must be positive.")

        self.user_embeddings = nn.Embedding(num_users, embedding_dim, sparse=True)
        self.film_embeddings = nn.Embedding(num_films, embedding_dim, sparse=True)

        self.user_biases = nn.Embedding(num_users, 1)
        self.film_biases = nn.Embedding(num_films, 1)

        self.global_bias = nn.Parameter(torch.zeros(1))

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        """Initialise embeddings and biases."""

        nn.init.normal_(self.user_embeddings.weight, std=0.05)
        nn.init.normal_(self.film_embeddings.weight, std=0.05)

        nn.init.zeros_(self.user_biases.weight)
        nn.init.zeros_(self.film_biases.weight)

    def score(
        self,
        user_ids: torch.Tensor,
        film_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Predict ratings for user-film pairs."""
        user_vectors = self.user_embeddings(user_ids)
        film_vectors = self.film_embeddings(film_ids)
        user_bias = self.user_biases(user_ids).squeeze(-1)
        film_bias = self.film_biases(film_ids).squeeze(-1)
        interaction = (user_vectors * film_vectors).sum(dim=-1)
        return self.global_bias + user_bias + film_bias + interaction

    def forward(
        self,
        user_ids: torch.Tensor,
        film_ids: torch.Tensor,
    ) -> torch.Tensor:
        return self.score(user_ids, film_ids)
