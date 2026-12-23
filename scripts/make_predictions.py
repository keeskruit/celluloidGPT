from celluloidgpt.evaluation.predict import predict_interactions
from celluloidgpt.models.matrix_factorization import MatrixFactorization
from celluloidgpt.models.bpr import BPRMatrixFactorization
import torch
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

test_path = "data/processed/collaborative/test.parquet"

mf_model = MatrixFactorization(
    num_users=263_100,
    num_films=159_093,
    embedding_dim=64,
).to(device)

# Load the best validation checkpoint (epoch 3).
checkpoint = torch.load(
    "checkpoints/matrixfactorization/best_model.pt",
    map_location=device,
    weights_only=True,
)

mf_model.load_state_dict(checkpoint["model_state_dict"])
mf_model.eval()

mf_output = predict_interactions(
    model=mf_model,          #type: ignore
    interactions_path=test_path,
    output_path="data/processed/evaluation/mf_test_predictions.parquet",
)

### BPR Model
bpr_model = BPRMatrixFactorization(
    num_users=263_100,
    num_films=159_093,
    embedding_dim=64,
).to(device)

checkpoint = torch.load(
    "checkpoints/bpr/best_model.pt",
    map_location=device,
    weights_only=True,
)

bpr_model.load_state_dict(checkpoint["model_state_dict"])
bpr_model.eval()

bpr_output = predict_interactions(
    model=bpr_model,  
    interactions_path=test_path,
    output_path="data/processed/evaluation/bpr_test_predictions.parquet",
)

print(mf_output)
print(bpr_output)