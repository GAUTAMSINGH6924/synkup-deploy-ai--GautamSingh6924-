
import json
import time
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent.parent

EMBEDDINGS_FILE = ROOT / "data/processed/embeddings.npy"
METADATA_FILE = ROOT / "data/processed/embedding_metadata.json"

MODEL_NAME = "all-MiniLM-L6-v2"
TOP_K = 3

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

# Define student question
query = "What is the MCA third semester evening tuition fee?"

# Validate Top-K
if not 1 <= TOP_K <= len(metadata):
    raise ValueError("Invalid TOP_K value")

# Start retrieval timer
start_time = time.perf_counter()

# Generate query embedding
query_embedding = model.encode(
    query,
    convert_to_numpy=True,
    normalize_embeddings=True
)

# Calculate similarity scores
similarities = embeddings @ query_embedding

# Rank all chunks
ranked_indices = np.argsort(similarities)[::-1]

# Select top K indices
top_indices = ranked_indices[:TOP_K]

# Store retrieved results
results = []

for rank, index in enumerate(top_indices, start=1):

    index = int(index)
    record = metadata[index]

    result = {
        "rank": rank,
        "vector_index": index,
        "chunk_id": record["chunk_id"],
        "document": record["document"],
        "page": record["page"],
        "similarity": float(similarities[index]),
        "token_count": record["token_count"],
        "text": record["text"]
    }

    results.append(result)

retrieval_time = time.perf_counter() - start_time

# Verify retrieved results
assert len(results) == TOP_K

assert len({
    result["chunk_id"] for result in results
}) == TOP_K

assert all(
    results[i]["similarity"] >= results[i + 1]["similarity"]
    for i in range(len(results) - 1)
)

# Display retrieved results
print("\n" + "=" * 60)
print("TOP-K RETRIEVAL TEST")
print("=" * 60)

print("Query:", query)
print("Top-K:", TOP_K)
print("Retrieved chunks:", len(results))

for result in results:

    print("\n" + "-" * 60)

    print("Rank:", result["rank"])
    print("Chunk ID:", result["chunk_id"])
    print("Document:", result["document"])
    print("Page:", result["page"])
    print("Similarity:", round(result["similarity"], 6))
    print("Token count:", result["token_count"])

    print("\nRetrieved text:")
    print(result["text"])

# Calculate context statistics
total_tokens = sum(
    result["token_count"] for result in results
)

total_characters = sum(
    len(result["text"]) for result in results
)

unique_documents = len({
    result["document"] for result in results
})

unique_pages = len({
    (result["document"], result["page"])
    for result in results
})

print("\n" + "=" * 60)
print("RETRIEVAL STATISTICS")
print("=" * 60)

print("Retrieved chunks:", len(results))
print("Unique documents:", unique_documents)
print("Unique source pages:", unique_pages)
print("Total embedding tokens:", total_tokens)
print("Total characters:", total_characters)
print("Retrieval time:", round(retrieval_time * 1000, 4), "ms")

print("\nTOP-K RETRIEVAL VERIFIED")
