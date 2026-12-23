# scripts/encode_metadata_vocab.py
from pathlib import Path
import polars as pl
from celluloidgpt.data.load import DatasetLoader
from celluloidgpt.data.encode import MetadataEncoder
from celluloidgpt.data.metadata import MetadataVocabulary

CONTENT_DIR = Path("data/processed/content")
film_mapping_path = CONTENT_DIR / "film_mapping.parquet"

loader = DatasetLoader.from_env_or_default()

films = loader.films().collect()
film_mappings = pl.read_parquet(CONTENT_DIR / "film_mapping.parquet")
train_films = (film_mappings.join(films, on="film_slug", how="left"))

### 1. Fit vocabulary
vocabulary = MetadataVocabulary().fit(train_films)

print("Vocabulary size:", vocabulary.vocabulary_size)

for field, values in vocabulary.token_to_id.items():
    print(f"{field}: {len(values):,}")

vocabulary.save("data/processed/content/metadata_vocabulary.json")

### 2. Encode film metadata
encoder = MetadataEncoder(vocabulary)
encoder.fit(train_films)
encoder.save_stats("data/processed/content/metadata_stats.json")
encoded_films = encoder.transform(
    films=films,
    film_mapping=film_mappings,
)

output_path = CONTENT_DIR / "film_metadata.parquet"
encoded_films.write_parquet(output_path)


print(f"Encoded films: {encoded_films.height:,}")
print(f"Saved to: {output_path}")

print("\nSequence length statistics:")
print(
    encoded_films
    .select(pl.col("token_ids").list.len().alias("sequence_length"))
    .describe()
)

print("\nNumerical feature statistics:")
print(encoded_films.select("year", "runtime").describe())
