# src/celluloidgpt/data/prepare.py
"""Prepare encoded collaborative filtering datasets."""
from pathlib import Path
import duckdb
import polars as pl
from celluloidgpt.data.encode import FilmEncoder
PROJECT_ROOT = Path(__file__).parent.parent.parent.parent


def _sql_path(path: Path) -> str:
    """Escape a filesystem path for use as a SQL string literal."""
    return str(path.resolve()).replace("'", "''")


def _shuffle_parquet(
    input_path: Path,
    output_path: Path,
    temp_dir: Path,
    seed: int = 42,
) -> None:
    """Globally shuffle Parquet interactions using a disk-backed sort."""

    temp_dir.mkdir(parents=True, exist_ok=True)

    connection = duckdb.connect()
    try:
        connection.execute("SET memory_limit = '6GB'")
        connection.execute(f"SET temp_directory = '{_sql_path(temp_dir)}'")
        connection.execute("SET threads = 4")

        connection.execute(
            f"""
            COPY (
                SELECT user_id, film_idx, rating
                FROM read_parquet('{_sql_path(input_path)}')
                ORDER BY hash(struct_pack(user_id := user_id, film_idx := film_idx, rating := rating, seed := {seed}))
            )
            TO '{_sql_path(output_path)}'
            (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )
    finally:
        connection.close()


def prepare_encoded_splits(
    train: pl.LazyFrame,
    validation: pl.LazyFrame,
    test: pl.LazyFrame,
    split_output_dir: str | Path,
    mapping_output_dir: str | Path,
    shuffle_seed: int = 42,
) -> FilmEncoder:
    """Encode and persist collaborative filtering datasets."""

    split_output_dir = Path(split_output_dir)
    split_output_dir.mkdir(parents=True, exist_ok=True)
    print(split_output_dir)
    encoder = FilmEncoder().fit(train)
    encoder.mapping.write_parquet(mapping_output_dir / "film_mapping.parquet")      #type: ignore


    # Write training interactions to an intermediate Parquet file.
    unsorted_train_path = split_output_dir / "_train_unsorted.parquet"
    train_path = split_output_dir / "train.parquet"

    encoder.transform(train).sink_parquet(
        unsorted_train_path,
        compression="zstd",
    )

    # Globally shuffle the training interactions using DuckDB.
    _shuffle_parquet(
        input_path=unsorted_train_path,
        output_path=train_path,
        temp_dir=split_output_dir / "_duckdb_tmp",
        seed=shuffle_seed,
    )

    # Remove the intermediate training file after successful shuffling.
    unsorted_train_path.unlink()

    # Validation and test do not need to be shuffled.
    for name, split in {
        "validation": validation,
        "test": test,
    }.items():
        encoder.transform(split).sink_parquet(
            split_output_dir / f"{name}.parquet",
            compression="zstd",
        )

    return encoder


def prepare_personal_data(
        personal_ratings_path: Path = PROJECT_ROOT / "data/raw/personal/ratings.csv",
        mapping_path: Path = PROJECT_ROOT / "data/processed/collaborative/film_mapping.parquet",
        films_path: Path = PROJECT_ROOT / "data/raw/community/data/films.parquet",
        out_path: Path = PROJECT_ROOT / "data/processed/collaborative/personal_ratings.parquet",
    ):
    """Encode personal ratings using the mapping from the collaborative data preparation"""
    personal = pl.scan_csv(personal_ratings_path)
    mapping = pl.scan_parquet(mapping_path)
    films = pl.scan_parquet(films_path)

    matched = (
        personal
        .with_columns(
            pl.col("TmdbId").cast(pl.UInt32, strict=False).alias("_tmdb_id"),
            pl.col("Rating").cast(pl.Float32).alias("rating"),
        )
        .join(
            films.select("tmdb_id", "film_slug"),
            left_on="_tmdb_id",
            right_on="tmdb_id",
            how="inner",
        )
        # Map film slugs to the indices used during MF training.
        .join(
            mapping,
            on="film_slug",
            how="inner",
        )
        .select(
            pl.col("film_idx").cast(pl.UInt32),
            pl.col("rating"),
            pl.col("Name").alias("film_name"),
            pl.col("Year").alias("year"),
            pl.col("TmdbId").alias("tmdb_id"),
            pl.col("film_slug"),
        )
    )
    personal_df = matched.collect()

    # Calculate matching coverage.
    total_ratings = pl.scan_csv(personal_ratings_path).select(pl.len()).collect().item()
    matched_ratings = matched.collect().height
    unmatched_ratings = total_ratings - matched_ratings

    print(f"Personal ratings: {total_ratings:,}")
    print(f"Matched ratings:  {matched_ratings:,}")
    print(f"Unmatched ratings: {unmatched_ratings:,}")
    print(f"Matching coverage: {matched_ratings / total_ratings:.2%}")
    # Check that every matched rating maps to a unique film.
    duplicate_films = (personal_df.group_by("film_idx").len().filter(pl.col("len") > 1))
    if duplicate_films.height > 0:
        raise ValueError(f"Found {duplicate_films.height} duplicate film indices in personal ratings.")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    personal_df.write_parquet(out_path, compression="zstd")
    print(f"Saved encoded personal ratings to: {out_path}")
    return personal_df
