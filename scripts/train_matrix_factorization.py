from torch.utils.data import DataLoader
from celluloidgpt.training.matrix_factorization import train_model
from celluloidgpt.models.matrix_factorization import MatrixFactorization
from celluloidgpt.data.dataset import RatingsDataset


train_dataset = RatingsDataset(
    parquet_path="../data/processed/collaborative/train.parquet",
    batch_size=1024,
)

validation_dataset = RatingsDataset(
    parquet_path="../data/processed/collaborative/validation.parquet",
    batch_size=1024,
)

train_loader = DataLoader(
    train_dataset,
    batch_size=None,
    num_workers=0,
)

validation_loader = DataLoader(
    validation_dataset,
    batch_size=None,
    num_workers=0,
)

model = MatrixFactorization(
    num_users=263_100,
    num_films=159_093,
    embedding_dim=64,
)

history = train_model(
    model=model,
    train_loader=train_loader,
    validation_loader=validation_loader,
    epochs=5,
    learning_rate=1e-3,
    reg_weight=1e-4,
)
