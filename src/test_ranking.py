
import json
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent.parent

EMBEDDINGS_FILE = ROOT / "data/processed/embeddings.npy"
METADATA_FILE = ROOT / "data/processed/embedding_metadata.json"

MODEL_NAME = "all-MiniLM-L6-v2"

# Load document embeddings
embeddings = np.load(
    EMBEDDINGS_FILE,
    allow_pickle=False
)

# Load metadata
with open(METADATA_FILE, "r", encoding="utf-8") as file:
    metadata = json.load(file)

# Load embedding model
model = SentenceTransformer(MODEL_NAME)

# Define query
query = "What is the MCA third semester evening tuition fee?"

# Generate query embedding
query_embedding = model.encode(
    query,
    convert_to_numpy=True,
    normalize_embeddings=True
)

# Calculate similarity scores
similarities = embeddings @ query_embedding

# Rank indices from highest to lowest
ranked_indices = np.argsort(similarities)[::-1]

# Verify ranking
ranked_scores = similarities[ranked_indices]

assert len(ranked_indices) == len(metadata)

assert len(set(ranked_indices)) == len(metadata)

assert np.all(
    ranked_scores[:-1] >= ranked_scores[1:]
)

# Display results
print("=" * 60)
print("DOCUMENT RANKING TEST")
print("=" * 60)

print("Query:", query)
print("Total ranked chunks:", len(ranked_indices))

print("\nTOP 10 RANKED CHUNKS")

for rank, index in enumerate(
    ranked_indices[:10],
    start=1
):

    index = int(index)
    record = metadata[index]

    print("\nRank:", rank)
    print("Vector index:", index)
    print("Chunk ID:", record["chunk_id"])
    print("Document:", record["document"])
    print("Page:", record["page"])
    print("Similarity:", round(
        float(similarities[index]), 6
    ))

print("\nBOTTOM 3 RANKED CHUNKS")

for rank, index in enumerate(
    ranked_indices[-3:],
    start=len(ranked_indices) - 2
):

    index = int(index)

    print(
        "Rank:", rank,
        "| Chunk:", metadata[index]["chunk_id"],
        "| Similarity:",
        round(float(similarities[index]), 6)
    )

print("\nRANKING VERIFICATION PASSED")
