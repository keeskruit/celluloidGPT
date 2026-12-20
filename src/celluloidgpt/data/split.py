# src/celluloidgpt/data/split.py
"""Functions to split the Letterboxd community dataset."""

import polars as pl


def create_interaction_split(
    ratings: pl.LazyFrame,
    train_fraction: float = 0.8,
    validation_fraction: float = 0.1,
    seed: int = 42,
) -> tuple[pl.LazyFrame, pl.LazyFrame, pl.LazyFrame]:
    """Split ratings into training, validation and test sets.

    Uses a deterministic hash of user_id and film_slug to assign
    each interaction to a split.
    """
    if not 0 < train_fraction < 1: raise ValueError("train_fraction must be between 0 and 1.")
    if not 0 < validation_fraction < 1: raise ValueError("validation_fraction must be between 0 and 1.")
    if train_fraction + validation_fraction >= 1: raise ValueError("The fractions must sum to less than 1.")

    split = ratings.with_columns(
        (
            pl.struct(["user_id", "film_slug"]).hash(seed=seed) % 100
        ).alias("_split")
    )

    train = (
        split
        .filter(pl.col("_split") < train_fraction * 100)
        .drop("_split")
    )

    validation = (
        split
        .filter(
            (pl.col("_split") >= train_fraction * 100)
            & (
                pl.col("_split")
                < (train_fraction + validation_fraction) * 100
            )
        )
        .drop("_split")
    )

    test = (
        split
        .filter(
            pl.col("_split")
            >= (train_fraction + validation_fraction) * 100
        )
        .drop("_split")
    )

    return train, validation, test