import torch
from torch.utils.data import DataLoader
from celluloidgpt.data.dataset import BPRTripletDataset
from celluloidgpt.models.bpr import BPRMatrixFactorization, BiasedBPRMatrixFactorization, bpr_loss
from celluloidgpt.training.bpr import train_bpr, _run_epoch
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


model = BPRMatrixFactorization(
    num_users=263_100,
    num_films=159_093,
    embedding_dim=64,
)

history = train_bpr(
    model=model,
    train_path="/data/processed/splits/bpr/bpr_train.parquet",
    validation_path="/data/processed/splits/bpr/bpr_validation.parquet",
    checkpoint_path="/checkpoints/bpr/best_model.pt",
    epochs=5,
    batch_size=1024,
    read_batch_size=100_000,
    learning_rate=1e-3,
    reg_weight=1e-4,
    patience=2,
)

model = BiasedBPRMatrixFactorization(
    num_users=263_100,
    num_films=159_093,
    embedding_dim=64,
)

history = train_bpr(
    model=model,
    train_path="/data/processed/splits/bpr/bpr_train.parquet",
    validation_path="/data/processed/splits/bpr/bpr_validation.parquet",
    checkpoint_path="/checkpoints/biased_bpr/best_model.pt",
    epochs=5,
    batch_size=1024,
    read_batch_size=100_000,
    learning_rate=1e-3,
    reg_weight=1e-4,
    patience=2,
)