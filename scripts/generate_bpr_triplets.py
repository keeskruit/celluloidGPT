from celluloidgpt.data.prepare import prepare_bpr_triplets

train_path = prepare_bpr_triplets(
    train_path="data/processed/collaborative/train.parquet",
    output_path="data/processed/collaborative/bpr_train.parquet",
    seed=42,
)

print(f"Saved BPR triplets to {train_path}")


validation_path = prepare_bpr_triplets(
    train_path="data/processed/collaborative/validation.parquet",
    output_path="data/processed/collaborative/bpr_validation.parquet",
    seed=42,
)

print(f"Saved BPR triplets to {validation_path}")

test_path = prepare_bpr_triplets(
    train_path="data/processed/collaborative/test.parquet",
    output_path="data/processed/collaborative/bpr_test.parquet",
    seed=42,
)

print(f"Saved BPR triplets to {test_path}")