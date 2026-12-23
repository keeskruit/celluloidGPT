# src/celluloidgpt/data/encode.py
"""Encode film identifiers for PyTorch models."""
from __future__ import annotations
import polars as pl
from pathlib import Path
import math
from celluloidgpt.data.metadata import MetadataVocabulary, FIELD_CONFIG, ENTITY_FIELDS

class FilmEncoder:
    """Map film slugs to contiguous integer indices."""

    def __init__(self) -> None:
        self.mapping: pl.DataFrame | None = None

    @property
    def num_films(self) -> int:
        if self.mapping is None: raise RuntimeError("FilmEncoder has not been fitted.")
        return self.mapping.height

    def fit(self, ratings: pl.LazyFrame) -> "FilmEncoder":
        """Learn the film-to-index mapping from training ratings."""
        self.mapping = (ratings.select("film_slug").unique().sort("film_slug").collect().with_row_index("film_idx").with_columns(pl.col("film_idx").cast(pl.UInt32)))
        return self

    def transform(self, ratings: pl.LazyFrame) -> pl.LazyFrame:
        """Replace film slugs with their encoded indices."""
        if self.mapping is None: raise RuntimeError("FilmEncoder has not been fitted.")
        mapping = self.mapping.lazy()
        unknown_films = (ratings.select("film_slug").unique().join(mapping.select("film_slug"), on="film_slug", how="anti").limit(1).collect())
        if unknown_films.height > 0: raise ValueError(f"Encountered unknown film slugs: {unknown_films['film_slug'].to_list()}")
        return (
            ratings
            .join(mapping, on="film_slug", how="left")
            .select(
                pl.col("user_id").cast(pl.UInt32),
                pl.col("film_idx").cast(pl.UInt32),
                pl.col("rating").cast(pl.Float32),
            )
        )


class MetadataEncoder:
    """Encode film metadata into typed token sequences and numerical features."""

    def __init__(self, vocabulary: MetadataVocabulary) -> None:
        if not vocabulary.is_fitted: raise ValueError("Metadata vocabulary must be fitted.")
        self.vocabulary = vocabulary
        self.numeric_stats: dict[str, dict[str, float]] = {}
        self.is_fitted = False

    def fit(self, films: pl.DataFrame) -> MetadataEncoder:
        """Fit numerical feature statistics on training film metadata."""
        required_columns = {"year", "runtime_minutes"}
        missing_columns = required_columns - set(films.columns)
        if missing_columns: raise ValueError(f"Missing numerical metadata columns: {sorted(missing_columns)}")

        stats = films.select(
            pl.col("year").cast(pl.Float64).mean().alias("year_mean"),
            pl.col("year").cast(pl.Float64).std().alias("year_std"),
            (pl.col("runtime_minutes").cast(pl.Float64) + 1).log().mean().alias("runtime_mean"),
            (pl.col("runtime_minutes").cast(pl.Float64) + 1).log().std().alias("runtime_std"),
        ).row(0, named=True)

        self.numeric_stats = {
            "year": {
                "mean": stats["year_mean"],
                "std": stats["year_std"],
            },
            "runtime": {
                "mean": stats["runtime_mean"],
                "std": stats["runtime_std"],
            },
        }

        for field, values in self.numeric_stats.items():
            if values["mean"] is None or values["std"] is None: raise ValueError(f"Insufficient non-null values to fit {field} statistics.")
            if not math.isfinite(values["mean"]): raise ValueError(f"Invalid mean for {field}.")
            if not math.isfinite(values["std"]) or values["std"] == 0: values["std"] = 1.0
        self.is_fitted = True
        return self

    def _encode_numeric(
        self,
        value: int | float | None,
        feature: str,
        log_transform: bool = False,
    ) -> float:
        """Transform and standardise one numerical feature."""
        if value is None: return 0.0            # Mean imputation results in a standardised value of zero.
        value = float(value)
        if log_transform:
            if value < 0: raise ValueError(f"Runtime cannot be negative: {value}")
            value = math.log1p(value)
        stats = self.numeric_stats[feature]
        return (value - stats["mean"]) / stats["std"]

    @staticmethod
    def _extract_values(
        field: str,
        values: list | None,
    ) -> list[str]:
        """Extract string values from a metadata list."""
        if values is None: return []
        extracted = []
        for value in values:
            if value is None: continue
            if field in ENTITY_FIELDS:
                if not isinstance(value, dict): raise TypeError(f"Expected struct values in {field}, got {type(value)}.")
                value = value.get("slug")
            if value is not None and value != "": extracted.append(value)
        return extracted

    def _encode_metadata(
        self,
        film: dict,
    ) -> tuple[list[int], list[int]]:
        """Encode one film's categorical metadata."""
        token_ids = []
        field_ids = []
        for field, config in FIELD_CONFIG.items():
            values = self._extract_values(field, film[field])
            # Preserve source ordering when applying the maximum length.
            values = values[:config["max_items"]]
            for value in values:
                token_ids.append(self.vocabulary.encode_value(field, value))
                field_ids.append(self.vocabulary.field_to_id[field])
        return token_ids, field_ids
    
    def save_stats(self, path: str | Path) -> None:
        """Save fitted numerical feature statistics."""
        import json
        if not self.is_fitted: raise RuntimeError("Cannot save statistics before fitting.")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.numeric_stats, indent=2), encoding="utf-8")

    def load_stats(self, path: str | Path) -> MetadataEncoder:
        """Load previously fitted numerical feature statistics."""
        import json
        path = Path(path)
        self.numeric_stats = json.loads(path.read_text(encoding="utf-8"))
        self.is_fitted = True
        return self

    def transform(
        self,
        films: pl.DataFrame,
        film_mapping: pl.DataFrame,
    ) -> pl.DataFrame:
        """Encode films and align their representations with film_idx."""
        if not self.is_fitted: raise RuntimeError("MetadataEncoder must be fitted before transforming.")
        required_mapping_columns = {"film_slug", "film_idx"}
        missing_mapping_columns = (required_mapping_columns - set(film_mapping.columns))
        if missing_mapping_columns: raise ValueError(f"Film mapping is missing columns: {sorted(missing_mapping_columns)}")

        missing_films = (
            film_mapping
            .select("film_slug")
            .join(
                films.select("film_slug"),
                on="film_slug",
                how="anti",
            )
        )

        if missing_films.height > 0: raise ValueError(f"{missing_films.height} mapped films have no metadata.")

        joined = (
            film_mapping
            .join(films, on="film_slug", how="left")
            .sort("film_idx")
        )

        token_sequences = []
        field_sequences = []
        year_features = []
        runtime_features = []

        for film in joined.iter_rows(named=True):
            token_ids, field_ids = self._encode_metadata(film)
            token_sequences.append(token_ids)
            field_sequences.append(field_ids)
            year_features.append(
                self._encode_numeric(
                    film["year"],
                    feature="year",
                )
            )

            runtime_features.append(
                self._encode_numeric(
                    film["runtime_minutes"],
                    feature="runtime",
                    log_transform=True,
                )
            )

        return pl.DataFrame(
            {
                "film_idx": joined["film_idx"],
                "token_ids": token_sequences,
                "field_ids": field_sequences,
                "year": year_features,
                "runtime": runtime_features,
            },
            schema={
                "film_idx": pl.UInt32,
                "token_ids": pl.List(pl.UInt32),
                "field_ids": pl.List(pl.UInt8),
                "year": pl.Float32,
                "runtime": pl.Float32,
            },
        )
