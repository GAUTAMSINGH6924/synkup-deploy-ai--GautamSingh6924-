
import json
import time
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = ROOT / "data/processed/chunks.json"

EMBEDDINGS_FILE = ROOT / "data/processed/embeddings.npy"

METADATA_FILE = ROOT / "data/processed/embedding_metadata.json"

MODEL_NAME = "all-MiniLM-L6-v2"

# Load verified chunks
with open(INPUT_FILE, "r", encoding="utf-8") as file:
    chunks = json.load(file)

if not chunks:
    raise ValueError("No chunks available for embedding")

# Load pretrained model
print("Loading embedding model...")

model = SentenceTransformer(MODEL_NAME)

# Extract text from every chunk
texts = [chunk["text"] for chunk in chunks]

# Prevent silent truncation
for chunk in chunks:

    token_count = len(model.tokenizer(
        chunk["text"],
        add_special_tokens=True,
        truncation=False
    )["input_ids"])

    if not 2 < token_count <= model.max_seq_length:
        raise ValueError(
            f"Invalid token count: {chunk['chunk_id']}"
        )

print("Total chunks:", len(texts))
print("Generating embeddings...")

start_time = time.perf_counter()

# Generate normalized embeddings
embeddings = model.encode(
    texts,
    batch_size=16,
    show_progress_bar=True,
    convert_to_numpy=True,
    normalize_embeddings=True
)

elapsed_time = time.perf_counter() - start_time

# Save embedding matrix
np.save(EMBEDDINGS_FILE, embeddings)

# Create corresponding metadata
metadata = []

for index, chunk in enumerate(chunks):

    metadata.append({
        "vector_index": index,
        "chunk_id": chunk["chunk_id"],
        "document": chunk["document"],
        "page": chunk["page"],
        "chunk_number": chunk["chunk_number"],
        "token_count": chunk["token_count"],
        "text": chunk["text"]
    })

# Save metadata
with open(METADATA_FILE, "w", encoding="utf-8") as file:

    json.dump(
        metadata,
        file,
        indent=4,
        ensure_ascii=False
    )

print("\n" + "=" * 60)
print("EMBEDDING GENERATION COMPLETED")
print("=" * 60)

print("Model:", MODEL_NAME)
print("Total chunks:", len(chunks))
print("Embedding shape:", embeddings.shape)
print("Embedding dimensions:", embeddings.shape[1])
print("Total numerical values:", embeddings.size)
print("Data type:", embeddings.dtype)
print("Metadata records:", len(metadata))

print("Generation time:", round(elapsed_time, 2), "seconds")

print("Average time per chunk:", round(
    elapsed_time / len(chunks), 4
), "seconds")

print("Embedding file size:", round(
    EMBEDDINGS_FILE.stat().st_size / 1024, 2
), "KB")

print("\nEmbeddings saved to:", EMBEDDINGS_FILE)
print("Metadata saved to:", METADATA_FILE)
