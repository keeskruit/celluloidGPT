#src/celluloidgpt/models/content_collaborative.py
"""Content-aware collaborative model for film rating prediction."""
import torch
from torch import nn
from celluloidgpt.models.content_encoder import ContentEncoder


class ContentAwareCollaborativeRecommender(nn.Module):
    """Predict ratings using content-derived film representations and collaborative factors."""

    def __init__(
        self,
        num_users: int,
        num_films: int,
        content_encoder: ContentEncoder,
        embedding_dim: int = 64,
        global_bias_init: float = 0.0,
    ) -> None:
        super().__init__()
        if num_users <= 0 or num_films <= 0:    raise ValueError("Number of users and films must be positive.")
        if embedding_dim <= 0:                  raise ValueError("Embedding dimension must be positive.")
        self.embedding_dim = embedding_dim
        self.content_encoder = content_encoder
        self.user_embeddings = nn.Embedding(num_users, embedding_dim, sparse=True)
        self.film_residuals = nn.Embedding(num_films, embedding_dim, sparse=True)
        self.user_biases = nn.Embedding(num_users, 1)
        self.film_biases = nn.Embedding(num_films, 1)
        self.global_bias = nn.Parameter(torch.tensor([global_bias_init], dtype=torch.float32))
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        """Initialise collaborative parameters."""
        nn.init.normal_(self.user_embeddings.weight, mean=0.0, std=0.05)
        nn.init.zeros_(self.film_residuals.weight)
        nn.init.zeros_(self.user_biases.weight)
        nn.init.zeros_(self.film_biases.weight)

    def encode_films(
        self,
        film_ids: torch.Tensor,
        token_ids: torch.Tensor,
        field_ids: torch.Tensor,
        numeric_features: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Combine content-derived film representations with learned residuals."""
        if film_ids.ndim != 1: raise ValueError("film_ids must have shape [batch].")
        content_vectors = self.content_encoder(
            token_ids=token_ids,
            field_ids=field_ids,
            numeric_features=numeric_features,
            attention_mask=attention_mask,
        )
        residual_vectors = self.film_residuals(film_ids)
        if content_vectors.shape != residual_vectors.shape: raise ValueError(f"Content encoder output and film residuals must have matching shapes. Got {content_vectors.shape} and {residual_vectors.shape}.")
        if content_vectors.size(-1) != self.embedding_dim:  raise ValueError( f"Expected content dimension {self.embedding_dim}, but got {content_vectors.size(-1)}.")
        return content_vectors + residual_vectors

    def score_from_film_vectors(
        self,
        user_ids: torch.Tensor,
        film_ids: torch.Tensor,
        film_vectors: torch.Tensor,
    ) -> torch.Tensor:
        """Predict ratings using already-computed film representations."""
        if user_ids.ndim != 1 or film_ids.ndim != 1:                        raise ValueError("user_ids and film_ids must have shape [batch].")
        if user_ids.shape != film_ids.shape:                                raise ValueError("user_ids and film_ids must have matching shapes.")
        if film_vectors.shape != (user_ids.size(0), self.embedding_dim):    raise ValueError(f"film_vectors must have shape [{user_ids.size(0)}, {self.embedding_dim}].")
        user_vectors = self.user_embeddings(user_ids)
        user_bias = self.user_biases(user_ids).squeeze(-1)
        film_bias = self.film_biases(film_ids).squeeze(-1)
        interaction = (user_vectors * film_vectors).sum(dim=-1)
        return self.global_bias + user_bias + film_bias + interaction

    def forward(
        self,
        user_ids: torch.Tensor,
        film_ids: torch.Tensor,
        unique_film_ids: torch.Tensor,
        film_inverse_indices: torch.Tensor,
        token_ids: torch.Tensor,
        field_ids: torch.Tensor,
        numeric_features: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Predict ratings while encoding each distinct film only once."""
        if user_ids.ndim != 1 or film_ids.ndim != 1:        raise ValueError("user_ids and film_ids must have shape [batch].")
        if user_ids.shape != film_ids.shape:                raise ValueError("user_ids and film_ids must have matching shapes.")
        if film_inverse_indices.shape != film_ids.shape:    raise ValueError("film_inverse_indices must match the interaction batch.")
        unique_film_vectors = self.encode_films(
            film_ids=unique_film_ids,
            token_ids=token_ids,
            field_ids=field_ids,
            numeric_features=numeric_features,
            attention_mask=attention_mask,
        )
        interaction_film_vectors = unique_film_vectors[film_inverse_indices]
        return self.score_from_film_vectors(user_ids=user_ids, film_ids=film_ids, film_vectors=interaction_film_vectors)

    def sparse_parameters(self):
        """Parameters that require SparseAdam."""
        yield self.user_embeddings.weight
        yield self.film_residuals.weight

    def dense_parameters(self):
        """Parameters that require a standard dense optimizer."""
        yield from self.content_encoder.parameters()
        yield from self.user_biases.parameters()
        yield from self.film_biases.parameters()
        yield self.global_bias

    def regularization(
        self,
        user_ids: torch.Tensor,
        unique_film_ids: torch.Tensor,
        *,
        regularize_users: bool = True,
        regularize_film_residuals: bool = True,
        regularize_user_biases: bool = True,
        regularize_film_biases: bool = True,
    ):
        zero = self.global_bias.new_zeros(())
        user_penalty = zero
        residual_penalty = zero
        bias_penalty = zero
        if regularize_users or regularize_user_biases:
            unique_user_ids = torch.unique(user_ids)
        if regularize_users:
            user_vectors = self.user_embeddings(unique_user_ids)
            user_penalty = user_vectors.pow(2).sum(dim=-1).mean()
        if regularize_film_residuals:
            residuals = self.film_residuals(unique_film_ids)
            residual_penalty = residuals.pow(2).sum(dim=-1).mean()
        if regularize_user_biases:
            user_biases = self.user_biases(unique_user_ids).squeeze(-1)
            bias_penalty = bias_penalty + user_biases.pow(2).mean()
        if regularize_film_biases:
            film_biases = self.film_biases(unique_film_ids).squeeze(-1)
            bias_penalty = bias_penalty + film_biases.pow(2).mean()

        return user_penalty, residual_penalty, bias_penalty
