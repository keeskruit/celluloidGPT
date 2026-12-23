# src/celluloidgpt/evaluation/predict.py
"""Generate model scores for user-film interactions."""

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch import nn
from celluloidgpt.data.dataset import RatingsDataset


def predict_interactions(
    model: nn.Module,
    interactions_path: str | Path,
    output_path: str | Path,
    batch_size: int = 1024,
    read_batch_size: int = 100_000,
    device: str | torch.device | None = None,
) -> Path:
    """Score user-film interactions and write predictions to Parquet."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)

    model = model.to(device)
    was_training = model.training
    model.eval()

    dataset = RatingsDataset(
        parquet_path=interactions_path,
        batch_size=batch_size,
        read_batch_size=read_batch_size,
    )

    schema = pa.schema([
        ("user_id", pa.uint32()),
        ("film_idx", pa.uint32()),
        ("rating", pa.float32()),
        ("score", pa.float32()),
    ])

    try:
        with pq.ParquetWriter(
            output_path,
            schema=schema,
            compression="zstd",
        ) as writer:
            with torch.inference_mode():
                for user_ids, film_ids, ratings in dataset:
                    # Ensure inputs are CPU tensors first.
                    user_ids = torch.as_tensor(user_ids, dtype=torch.long)
                    film_ids = torch.as_tensor(film_ids, dtype=torch.long)
                    ratings = torch.as_tensor(ratings, dtype=torch.float32)

                    # Move model inputs to the selected device.
                    scores = model.score(user_ids.to(device), film_ids.to(device)) #type: ignore
                    table = pa.Table.from_arrays(
                        [
                            pa.array(user_ids.numpy().astype(np.uint32), type=pa.uint32()),
                            pa.array(film_ids.numpy().astype(np.uint32), type=pa.uint32()),
                            pa.array(ratings.numpy(), type=pa.float32(),),
                            pa.array(scores.cpu().numpy().astype(np.float32), type=pa.float32()),
                        ],
                        schema=schema,
                    )
                    writer.write_table(table)
    finally:
        model.train(was_training)

    return output_path
