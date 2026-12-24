# src/celluloidgpt/data/prepare.py
"""Prepare encoded collaborative filtering datasets."""
from pathlib import Path
import duckdb
import polars as pl
import numpy as np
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


def prepare_bpr_triplets(
    train_path: str | Path,
    output_path: str | Path,
    seed: int = 42,
) -> Path:
    """Generate one negative pairing for each eligible positive interaction.

    A user is eligible if they have at least one positive and one negative
    interaction. Negative films are cycled through when a user has more
    positive than negative interactions.
    """
    train_path = Path(train_path).resolve()
    output_path = Path(output_path).resolve()
    if not train_path.is_file(): raise FileNotFoundError(train_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    temp_dir = output_path.parent / "duckdb_tmp"
    temp_dir.mkdir(parents=True, exist_ok=True)
    train_sql = _sql_path(train_path)
    output_sql = _sql_path(output_path)
    temp_sql = _sql_path(temp_dir)

    query = f"""
        WITH positive_ranked AS (
            SELECT
                user_id,
                film_idx AS positive_film_id,
                ROW_NUMBER() OVER (
                    PARTITION BY user_id
                    ORDER BY
                        hash(struct_pack(
                            user_id := user_id,
                            film_idx := film_idx,
                            seed := {seed}
                        )),
                        film_idx
                ) AS positive_rank
            FROM read_parquet('{train_sql}')
            WHERE rating >= 4.0
        ),

        negative_ranked AS (
            SELECT
                user_id,
                film_idx AS negative_film_id,
                ROW_NUMBER() OVER (
                    PARTITION BY user_id
                    ORDER BY
                        hash(struct_pack(
                            user_id := user_id,
                            film_idx := film_idx,
                            seed := {seed}
                        )),
                        film_idx
                ) AS negative_rank,
                COUNT(*) OVER (
                    PARTITION BY user_id
                ) AS n_negatives
            FROM read_parquet('{train_sql}')
            WHERE rating <= 2.5
        ),

        triplets AS (
            SELECT
                p.user_id,
                p.positive_film_id,
                n.negative_film_id
            FROM positive_ranked AS p
            INNER JOIN negative_ranked AS n
                ON p.user_id = n.user_id
                AND n.negative_rank =
                    ((p.positive_rank - 1) % n.n_negatives) + 1
        )

        SELECT
            user_id,
            positive_film_id,
            negative_film_id
        FROM triplets
        ORDER BY
            hash(struct_pack(
                user_id := user_id,
                positive_film_id := positive_film_id,
                negative_film_id := negative_film_id,
                seed := {seed}
            )),
            user_id,
            positive_film_id
    """

    connection = duckdb.connect()

    try:
        # Keep DuckDB's memory use below the machine's 16 GB RAM limit.
        connection.execute("SET memory_limit = '10GB'")
        connection.execute(f"SET temp_directory = '{temp_sql}'")
        connection.execute(
            f"""
            COPY ({query})
            TO '{output_sql}'
            (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )
    finally:
        connection.close()
    return output_path


def prepare_content_distillation_data(
    metadata_path: str | Path,
    teacher_embeddings: np.ndarray,
    train_output_path: str | Path,
    validation_output_path: str | Path,
    validation_fraction: float = 0.1,
    seed: int = 42,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Prepare film metadata and MF embeddings for distillation."""
    if not 0 < validation_fraction < 1: raise ValueError("validation_fraction must be between 0 and 1.")

    teacher_embeddings = np.asarray(teacher_embeddings, dtype=np.float32)
    if teacher_embeddings.ndim != 2: raise ValueError("teacher_embeddings must have shape [num_films, embedding_dim].")
    if not np.isfinite(teacher_embeddings).all(): raise ValueError("Teacher embeddings contain non-finite values.")

    metadata_path = Path(metadata_path)
    train_output_path = Path(train_output_path)
    validation_output_path = Path(validation_output_path)
    if not metadata_path.is_file(): raise FileNotFoundError(metadata_path)

    metadata = pl.read_parquet(metadata_path)
    required_columns = {"film_idx", "token_ids", "field_ids", "year", "runtime"}
    missing_columns = required_columns - set(metadata.columns)
    if missing_columns: raise ValueError(f"Missing metadata columns: {sorted(missing_columns)}")

    # Sort and validate the film mapping.
    metadata = metadata.sort("film_idx")
    if metadata["film_idx"].n_unique() != metadata.height: raise ValueError("Duplicate film_idx values found.")
    num_films = metadata.height
    embedding_dim = teacher_embeddings.shape[1]
    if num_films != teacher_embeddings.shape[0]: raise ValueError(f"Metadata contains {num_films} films, but teacher embeddings contain {teacher_embeddings.shape[0]}.")
    expected_film_ids = np.arange(num_films)
    if not np.array_equal(metadata["film_idx"].to_numpy(), expected_film_ids): raise ValueError("film_idx values must be contiguous and start at zero.")

    # Create a film-indexed teacher embedding table.
    teacher_data = pl.DataFrame(
        {
            "film_idx": pl.Series(
                "film_idx",
                expected_film_ids,
                dtype=pl.UInt32,
            ),
            "teacher_embedding": pl.Series(
                "teacher_embedding",
                teacher_embeddings,
                dtype=pl.Array(pl.Float32, embedding_dim),
            ),
        }
    )

    # Align metadata and teacher embeddings by film_idx.
    combined = (
        metadata
        .join(
            teacher_data,
            on="film_idx",
            how="left",
        )
        .sort("film_idx")
    )

    if combined["teacher_embedding"].null_count() > 0: raise ValueError("Some films have no corresponding teacher embedding.")

    # Create a deterministic, random film-level split.
    rng = np.random.default_rng(seed)
    num_validation = round(num_films * validation_fraction)
    validation_indices = rng.choice(num_films, size=num_validation, replace=False)
    validation_mask = np.zeros(num_films, dtype=bool)
    validation_mask[validation_indices] = True

    combined = combined.with_columns(pl.Series("_is_validation", validation_mask))
    train = (combined.filter(~pl.col("_is_validation")).drop("_is_validation"))
    validation = (combined.filter(pl.col("_is_validation")).drop("_is_validation"))

    # Save the prepared datasets.
    train_output_path.parent.mkdir(parents=True, exist_ok=True)
    validation_output_path.parent.mkdir(parents=True, exist_ok=True)
    train.write_parquet(train_output_path)
    validation.write_parquet(validation_output_path)
    return train, validation