import polars as pl
from celluloidgpt.data.load import DatasetLoader
from celluloidgpt.data.split import create_interaction_split
from celluloidgpt.data.prepare import prepare_collaborative_data, prepare_personal_data, PROJECT_ROOT

# Load the ratings as a LazyFrame
loader = DatasetLoader.from_env_or_default()
ratings = loader.ratings()

# Create the three splits
train, validation, test = create_interaction_split(ratings)

encoder = prepare_collaborative_data(
    train=train,
    validation=validation,
    test=test,
    output_dir="/data/processed/collaborative",
)

prepare_personal_data()
