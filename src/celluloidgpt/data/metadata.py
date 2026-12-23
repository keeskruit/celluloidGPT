# src/celluloidgpt/data/metadata.py
"""Metadata vocabulary construction for film content encoding."""
from __future__ import annotations
import json
from collections.abc import Mapping
from pathlib import Path
import polars as pl


# Special token IDs.
PAD_TOKEN_ID = 0
UNK_TOKEN_ID = 1

# Metadata fields and their minimum occurrence thresholds.
# The order here also determines the field IDs.
FIELD_CONFIG = {
    "directors":    {"min_frequency": 5, "max_items": 3},
    "actors":       {"min_frequency": 10, "max_items": 48},
    "studios":      {"min_frequency": 5, "max_items": 9},
    "countries":    {"min_frequency": 1, "max_items": 4},
    "languages":    {"min_frequency": 1, "max_items": 4},
    "genres":       {"min_frequency": 1, "max_items": 5},
    "themes":       {"min_frequency": 1, "max_items": 5},
    "mini_themes":  {"min_frequency": 1, "max_items": 5},
    "nanogenres":   {"min_frequency": 5, "max_items": 10},
}

ENTITY_FIELDS = {"directors", "actors", "studios"}


class MetadataVocabulary:
    """Map typed film metadata values to contiguous token IDs."""

    def __init__(self) -> None:
        self.token_to_id: dict[str, dict[str, int]] = {}
        self.field_to_id: dict[str, int] = {
            field: index + 1
            for index, field in enumerate(FIELD_CONFIG)
        }
        self.is_fitted = False

    @staticmethod
    def _value_frequencies(
        films: pl.DataFrame,
        field: str,
    ) -> pl.DataFrame:
        """Return metadata values and their occurrence counts."""
        values = films.select(pl.col(field).explode().alias("value"))
        if field in ENTITY_FIELDS:
            values = values.select(pl.col("value").struct.field("slug").alias("value"))

        return (
            values
            .filter(
                pl.col("value").is_not_null()
                & (pl.col("value") != "")
            )
            .group_by("value")
            .len()
        )

    def fit(self, films: pl.DataFrame) -> MetadataVocabulary:
        """Build field-specific vocabularies from film metadata."""
        missing_columns = set(FIELD_CONFIG) - set(films.columns)
        if missing_columns: raise ValueError(f"Missing metadata columns: {sorted(missing_columns)}")
        self.token_to_id = {}
        next_token_id = 2
        for field, config in FIELD_CONFIG.items():
            frequencies = self._value_frequencies(films, field)
            retained_values = (
                frequencies
                .filter(
                    pl.col("len") >= config["min_frequency"]
                )
                .sort(
                    ["len", "value"],
                    descending=[True, False],
                )
                .get_column("value")
                .to_list()
            )
            field_vocabulary = {}
            for value in retained_values:
                field_vocabulary[value] = next_token_id
                next_token_id += 1
            self.token_to_id[field] = field_vocabulary
        self.is_fitted = True
        return self

    def encode_value(self, field: str, value: str | None) -> int:
        """Convert one metadata value into its token ID."""
        if not self.is_fitted: raise RuntimeError("Vocabulary must be fitted before encoding.")
        if field not in self.token_to_id: raise ValueError(f"Unknown metadata field: {field}")
        if value is None: return UNK_TOKEN_ID
        return self.token_to_id[field].get(value, UNK_TOKEN_ID)

    @property
    def vocabulary_size(self) -> int:
        """Return the total number of token IDs, including special tokens."""
        if not self.is_fitted: raise RuntimeError("Vocabulary has not been fitted.")
        return 2 + sum(len(vocabulary) for vocabulary in self.token_to_id.values())

    def save(self, path: str | Path) -> None:
        """Save the vocabulary and field configuration as JSON."""
        if not self.is_fitted: raise RuntimeError("Cannot save an unfitted vocabulary.")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        state = {
            "token_to_id": self.token_to_id,
            "field_to_id": self.field_to_id,
            "field_config": FIELD_CONFIG,
        }
        path.write_text(json.dumps(state, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> MetadataVocabulary:
        """Load a previously fitted vocabulary."""
        path = Path(path)
        state = json.loads(path.read_text(encoding="utf-8"))
        if state["field_config"] != FIELD_CONFIG:
            raise ValueError(
                "Saved vocabulary configuration does not match "
                "the current FIELD_CONFIG."
            )
        vocabulary = cls()
        vocabulary.token_to_id = {
            field: {value: int(token_id) for value, token_id in values.items()}
            for field, values in state["token_to_id"].items()
        }
        vocabulary.field_to_id = {
            field: int(field_id)
            for field, field_id in state["field_to_id"].items()
        }
        vocabulary.is_fitted = True
        return vocabulary
