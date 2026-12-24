# src/celluloidgpt/models/content_encoder.py
"""Field-aware Transformer encoder for film metadata."""

import torch
from torch import nn


class ContentEncoder(nn.Module):
    """Encode categorical and numerical film metadata into dense embeddings."""

    def __init__(
        self,
        num_tokens: int,
        num_fields: int,
        embedding_dim: int = 128,
        num_heads: int = 4,
        num_layers: int = 2,
        feedforward_dim: int = 256,
        dropout: float = 0.1,
        output_dim: int = 64,
        num_numeric_features: int = 2,
    ) -> None:
        super().__init__()

        if embedding_dim % num_heads != 0: raise ValueError("embedding_dim must be divisible by num_heads.")

        self.token_embedding = nn.Embedding(num_embeddings=num_tokens, embedding_dim=embedding_dim, padding_idx=0)
        self.field_embedding = nn.Embedding(num_embeddings=num_fields + 1, embedding_dim=embedding_dim, padding_idx=0)
        self.cls_token = nn.Parameter(torch.empty(1, 1, embedding_dim))
        nn.init.normal_(self.cls_token, mean=0.0, std=0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=num_heads,
            dim_feedforward=feedforward_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer=encoder_layer,
            num_layers=num_layers,
            norm=nn.LayerNorm(embedding_dim),
        )

        self.numeric_projection = nn.Sequential(
            nn.Linear(num_numeric_features, embedding_dim),
            nn.GELU(),
            nn.LayerNorm(embedding_dim),
        )

        self.fusion = nn.Sequential(
            nn.Linear(embedding_dim * 2, embedding_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(embedding_dim),
            nn.Linear(embedding_dim, output_dim),
        )

    def forward(
        self,
        token_ids: torch.Tensor,
        field_ids: torch.Tensor,
        numeric_features: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Return one dense embedding per film."""
        if token_ids.ndim != 2:                     raise ValueError("token_ids must have shape [batch, sequence].")
        if field_ids.shape != token_ids.shape:      raise ValueError("field_ids and token_ids must have matching shapes.")
        if attention_mask.shape != token_ids.shape: raise ValueError("attention_mask and token_ids must have matching shapes.")
        if numeric_features.ndim != 2:              raise ValueError("numeric_features must have shape [batch, features].")
        batch_size = token_ids.size(0)
        if numeric_features.size(0) != batch_size: raise ValueError("All input tensors must have the same batch size.")

        # Combine token identity and metadata field identity.
        token_embeddings = self.token_embedding(token_ids)
        field_embeddings = self.field_embedding(field_ids)
        embeddings = token_embeddings + field_embeddings
        # Prepend a learnable CLS token to every film sequence.
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        embeddings = torch.cat([cls_tokens, embeddings], dim=1)
        # True indicates a position that the Transformer must ignore.
        padding_mask = torch.cat([torch.zeros(batch_size, 1, dtype=torch.bool, device=attention_mask.device), ~attention_mask], dim=1)
        # Encode the metadata sequence.
        encoded = self.transformer(embeddings, src_key_padding_mask=padding_mask)
        # The CLS position aggregates information from the metadata.
        cls_embedding = encoded[:, 0]
        # Project numerical features into the same representation space.
        numeric_embedding = self.numeric_projection(numeric_features)
        # Fuse categorical and numerical representations.
        combined = torch.cat([cls_embedding, numeric_embedding], dim=1)
        return self.fusion(combined)
