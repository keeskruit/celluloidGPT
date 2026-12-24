import torch
from pathlib import Path
from celluloidgpt.data.prepare import prepare_content_distillation_data


CHECKPOINT_PATH = Path("checkpoints/matrixfactorization/best_model.pt")
METADATA_PATH = Path("data/processed/content/film_metadata.parquet")
OUTPUT_DIR =  Path("data/processed/content") 

checkpoint = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=False)
teacher_embeddings = (
    checkpoint["model_state_dict"]["film_embeddings.weight"]
    .detach()
    .cpu()
    .numpy()
)

train_path = OUTPUT_DIR / "distillation_train.parquet"
validation_path = OUTPUT_DIR / "distillation_validation.parquet"

train_data, validation_data = prepare_content_distillation_data(
    metadata_path=METADATA_PATH,
    teacher_embeddings=teacher_embeddings,
    train_output_path=train_path,
    validation_output_path=validation_path,
    validation_fraction=0.1,
    seed=42,
)

print(f"Training films: {len(train_data):,}")
print(f"Validation films: {len(validation_data):,}")
print(f"Saved training data to: {train_path}")
print(f"Saved validation data to: {validation_path}")


