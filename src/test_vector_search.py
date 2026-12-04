
import json
import time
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

# Load document metadata
with open(METADATA_FILE, "r", encoding="utf-8") as file:
    metadata = json.load(file)

# Load embedding model
print("Loading embedding model...")

model = SentenceTransformer(MODEL_NAME)

# Define student question
query = "What is the MCA third semester evening tuition fee?"

# Generate query embedding
query_embedding = model.encode(
    query,
    convert_to_numpy=True,
    normalize_embeddings=True
)

# Calculate similarity scores
start_time = time.perf_counter()

similarities = embeddings @ query_embedding

search_time = time.perf_counter() - start_time

# Validate similarity scores
assert similarities.shape == (len(metadata),)
assert np.isfinite(similarities).all()

# Identify highest and lowest scoring vectors
best_index = int(np.argmax(similarities))
worst_index = int(np.argmin(similarities))

# Display results
print("\n" + "=" * 60)
print("VECTOR SIMILARITY TEST")
print("=" * 60)

print("Query:", query)
print("Document matrix shape:", embeddings.shape)
print("Query embedding shape:", query_embedding.shape)
print("Similarity scores shape:", similarities.shape)
print("Total similarity scores:", len(similarities))

print("\nFirst 10 similarity scores:")
print(similarities[:10])

print("\nSIMILARITY STATISTICS")

print("Minimum similarity:", float(similarities.min()))
print("Maximum similarity:", float(similarities.max()))
print("Average similarity:", float(similarities.mean()))

print("\nHIGHEST SCORING CHUNK")

print("Vector index:", best_index)
print("Chunk ID:", metadata[best_index]["chunk_id"])
print("Document:", metadata[best_index]["document"])
print("Page:", metadata[best_index]["page"])
print("Similarity:", float(similarities[best_index]))

print("\nRetrieved text:")
print(metadata[best_index]["text"])

print("\nLOWEST SCORING CHUNK")

print("Vector index:", worst_index)
print("Chunk ID:", metadata[worst_index]["chunk_id"])
print("Document:", metadata[worst_index]["document"])
print("Page:", metadata[worst_index]["page"])
print("Similarity:", float(similarities[worst_index]))

print("\nSearch time:", round(search_time * 1000, 4), "ms")

print("\nVECTOR SIMILARITY TEST COMPLETED")
