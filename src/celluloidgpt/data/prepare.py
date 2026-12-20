
"""Prepare encoded collaborative filtering datasets."""

from pathlib import Path

import duckdb
import polars as pl

from celluloidgpt.data.encode import FilmEncoder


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


def prepare_collaborative_data(
    train: pl.LazyFrame,
    validation: pl.LazyFrame,
    test: pl.LazyFrame,
    output_dir: str | Path,
    shuffle_seed: int = 42,
) -> FilmEncoder:
    """Encode and persist collaborative filtering datasets."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(output_dir)
    encoder = FilmEncoder().fit(train)
    encoder.mapping.write_parquet(output_dir / "film_mapping.parquet")      #type: ignore


    # Write training interactions to an intermediate Parquet file.
    unsorted_train_path = output_dir / "_train_unsorted.parquet"
    train_path = output_dir / "train.parquet"

    encoder.transform(train).sink_parquet(
        unsorted_train_path,
        compression="zstd",
    )

    # Globally shuffle the training interactions using DuckDB.
    _shuffle_parquet(
        input_path=unsorted_train_path,
        output_path=train_path,
        temp_dir=output_dir / "_duckdb_tmp",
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
            output_dir / f"{name}.parquet",
            compression="zstd",
        )

    return encoder
