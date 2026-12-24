# src/celluloidgpt/models/content_collaborative.py
"""Content-informed collaborative filtering model."""

import torch
from torch import nn


class ContentCollaborativeRecommender(nn.Module):
    """Combine content embeddings with trainable collaborative residuals."""

    def __init__(
        self,
        content_encoder: nn.Module,
        num_users: int,
        num_films: int,
        embedding_dim: int = 64,
        content_dim: int = 64,
    ) -> None:
        super().__init__()
        if num_users <= 0 or num_films <= 0:        raise ValueError("Number of users and films must be positive.")
        if embedding_dim <= 0 or content_dim <= 0:  raise ValueError("Embedding dimensions must be positive.")

        self.num_users = num_users
        self.num_films = num_films
        self.embedding_dim = embedding_dim
        self.content_dim = content_dim

        self.content_encoder = content_encoder

        # Project content representations into the collaborative space.
        self.content_projection = nn.Linear(content_dim, embedding_dim, bias=False)
        
        # Collaborative user and film representations.
        self.user_embeddings = nn.Embedding(num_users, embedding_dim, sparse=True)
        self.film_residuals = nn.Embedding(num_films, embedding_dim, sparse=True)

        # Rating biases.
        self.user_biases = nn.Embedding(num_users, 1)
        self.film_biases = nn.Embedding(num_films, 1)
        self.global_bias = nn.Parameter(torch.zeros(1))

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        """Initialise model parameters."""

        nn.init.normal_(self.user_embeddings.weight, std=0.05)
        nn.init.normal_(self.film_residuals.weight, std=0.05)
        nn.init.zeros_(self.user_biases.weight)
        nn.init.zeros_(self.film_biases.weight)

        # Identity projection when input and output dimensions match.
        if self.content_dim == self.embedding_dim:
            nn.init.eye_(self.content_projection.weight)
        else:
            nn.init.xavier_uniform_(self.content_projection.weight)

    def compose_film_embeddings(
        self,
        film_ids: torch.Tensor,
        content_embeddings: torch.Tensor,
    ) -> torch.Tensor:
        """Combine projected content embeddings and collaborative residuals.

        content_embeddings must contain one embedding per film ID,
        in the same order.
        """
        if film_ids.ndim != 1:                                                  raise ValueError("film_ids must have shape [batch].")
        if content_embeddings.ndim != 2:                                        raise ValueError("content_embeddings must have shape [batch, content_dim].")
        if content_embeddings.shape != (film_ids.size(0), self.content_dim):    raise ValueError("Film IDs and content embeddings have incompatible shapes.")
        content_vectors = self.content_projection(content_embeddings)
        residual_vectors = self.film_residuals(film_ids)
        return content_vectors + residual_vectors

    def score(
        self,
        user_ids: torch.Tensor,
        film_ids: torch.Tensor,
        content_embeddings: torch.Tensor,
    ) -> torch.Tensor:
        """Predict ratings for user-film pairs."""
        if user_ids.shape != film_ids.shape: raise ValueError("user_ids and film_ids must have matching shapes.")
        film_vectors = self.compose_film_embeddings(film_ids, content_embeddings)
        user_vectors = self.user_embeddings(user_ids)
        interaction = (user_vectors * film_vectors).sum(dim=-1)
        user_bias = self.user_biases(user_ids).squeeze(-1)
        film_bias = self.film_biases(film_ids).squeeze(-1)
        return self.global_bias + user_bias + film_bias + interaction

    def forward(
        self,
        user_ids: torch.Tensor,
        film_ids: torch.Tensor,
        content_embeddings: torch.Tensor,
    ) -> torch.Tensor:
        return self.score(user_ids, film_ids, content_embeddings)

    def score_from_content_matrix(
        self,
        user_ids: torch.Tensor,
        film_ids: torch.Tensor,
        content_embedding_matrix: torch.Tensor,
    ) -> torch.Tensor:
        """Predict ratings using a precomputed matrix of all film embeddings."""
        film_content = content_embedding_matrix[film_ids]
        return self.score(user_ids, film_ids, film_content)

    @torch.no_grad()
    def initialize_from_mf(
        self,
        mf_model: nn.Module,
        content_embedding_matrix: torch.Tensor,
    ) -> None:
        """Initialise collaborative parameters from a trained MF model.

        The content residuals are calculated so that the resulting film
        representations exactly reproduce the MF film embeddings.
        """
        if mf_model.user_embeddings.weight.shape != self.user_embeddings.weight.shape:  raise ValueError("MF and hybrid user embedding shapes do not match.")       #type: ignore
        if mf_model.film_embeddings.weight.shape != self.film_residuals.weight.shape:   raise ValueError("MF and hybrid film embedding shapes do not match.")       #type: ignore
        if content_embedding_matrix.shape != (self.num_films, self.content_dim):        raise ValueError("Content embedding matrix has an incompatible shape.")
        device = self.user_embeddings.weight.device
        dtype = self.user_embeddings.weight.dtype
        content_embeddings = content_embedding_matrix.to(device=device, dtype=dtype)
        # Transfer user representations and rating biases.
        self.user_embeddings.weight.copy_(mf_model.user_embeddings.weight)  #type: ignore
        self.user_biases.weight.copy_(mf_model.user_biases.weight)          #type: ignore
        self.film_biases.weight.copy_(mf_model.film_biases.weight)          #type: ignore
        self.global_bias.copy_(mf_model.global_bias)                        #type: ignore
        # Calculate the residual needed to reproduce MF film vectors.
        projected_content = self.content_projection(content_embeddings)
        residuals = (mf_model.film_embeddings.weight - projected_content)   #type: ignore
        self.film_residuals.weight.copy_(residuals)

    def regularization(
        self,
        user_ids: torch.Tensor,
        film_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Return mean squared user and film residual norms."""
        user_vectors = self.user_embeddings(user_ids)
        film_residuals = self.film_residuals(film_ids)
        user_biases = self.user_biases(user_ids).squeeze(-1)
        film_biases = self.film_biases(film_ids).squeeze(-1)

        user_penalty = user_vectors.pow(2).sum(dim=-1).mean()
        residual_penalty = film_residuals.pow(2).sum(dim=-1).mean()
        user_bias_penalty = user_biases.pow(2).mean()
        film_bias_penalty = film_biases.pow(2).mean()
        
        return user_penalty + residual_penalty + user_bias_penalty + film_bias_penalty
