
import json
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

EMBEDDINGS_FILE = ROOT / "data/processed/embeddings.npy"
METADATA_FILE = ROOT / "data/processed/embedding_metadata.json"
CHUNKS_FILE = ROOT / "data/processed/chunks.json"

EXPECTED_DIMENSIONS = 384

# Load generated files
embeddings = np.load(
    EMBEDDINGS_FILE,
    allow_pickle=False
)

with open(METADATA_FILE, "r", encoding="utf-8") as file:
    metadata = json.load(file)

with open(CHUNKS_FILE, "r", encoding="utf-8") as file:
    chunks = json.load(file)

errors = []

# 1. Verify matrix shape
expected_shape = (len(chunks), EXPECTED_DIMENSIONS)

if embeddings.shape != expected_shape:
    errors.append("Incorrect embedding matrix shape")

# 2. Verify data type
if embeddings.dtype != np.float32:
    errors.append("Unexpected embedding data type")

# 3. Check metadata count
if len(metadata) != len(chunks):
    errors.append("Metadata count mismatch")

# 4. Check for invalid numerical values
nan_count = int(np.isnan(embeddings).sum())
inf_count = int(np.isinf(embeddings).sum())

if nan_count > 0:
    errors.append("NaN values detected")

if inf_count > 0:
    errors.append("Infinite values detected")

# 5. Verify vector normalization
norms = np.linalg.norm(embeddings, axis=1)

normalized = np.allclose(
    norms,
    1.0,
    atol=1e-5,
    rtol=0
)

if not normalized:
    errors.append("Vectors are not normalized")

# 6. Check metadata alignment
alignment_failures = 0

fields = [
    "chunk_id",
    "document",
    "page",
    "chunk_number",
    "token_count",
    "text"
]

for index, (record, chunk) in enumerate(
    zip(metadata, chunks)
):

    if (
        record["vector_index"] != index
        or any(
            record[field] != chunk[field]
            for field in fields
        )
    ):
        alignment_failures += 1

if alignment_failures:
    errors.append("Metadata alignment failed")

# 7. Check self-similarity
self_similarities = np.sum(
    embeddings * embeddings,
    axis=1
)

self_similarity_valid = np.allclose(
    self_similarities,
    1.0,
    atol=1e-5,
    rtol=0
)

if not self_similarity_valid:
    errors.append("Self-similarity check failed")

# Display results
print("=" * 60)
print("EMBEDDING VERIFICATION")
print("=" * 60)

print("Expected shape:", expected_shape)
print("Actual shape:", embeddings.shape)
print("Data type:", embeddings.dtype)
print("Metadata records:", len(metadata))

print("\nNUMERICAL VALIDATION")
print("NaN values:", nan_count)
print("Infinite values:", inf_count)

print("Minimum vector norm:", float(norms.min()))
print("Maximum vector norm:", float(norms.max()))
print("All vectors normalized:", normalized)

print("\nMETADATA VALIDATION")
print("Alignment failures:", alignment_failures)

print("\nSIMILARITY VALIDATION")
print("Self-similarity valid:", self_similarity_valid)

print("\nSAMPLE EMBEDDING")
print("Chunk ID:", metadata[0]["chunk_id"])
print("Document:", metadata[0]["document"])
print("Page:", metadata[0]["page"])
print("First 10 values:", embeddings[0][:10])

print("\nTotal errors:", len(errors))

for error in errors:
    print(error)

if errors:
    raise SystemExit("VERIFICATION FAILED")

print("\nVERIFICATION PASSED")
