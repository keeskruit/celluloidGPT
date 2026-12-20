# src/celluloidgpt/data/encode.py
"""Encode film identifiers for PyTorch models."""

import polars as pl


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