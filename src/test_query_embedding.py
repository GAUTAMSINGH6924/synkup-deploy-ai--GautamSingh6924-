import numpy as np
from sentence_transformers import SentenceTransformer

MODEL_NAME = "all-MiniLM-L6-v2"

# Load the same embedding model used on Day 9
print("Loading embedding model...")

model = SentenceTransformer(MODEL_NAME)

# Define a student question
query = "What is the MCA third semester evening tuition fee?"

# Check query token count
token_count = len(model.tokenizer(
    query,
    add_special_tokens=True,
    truncation=False
)["input_ids"])

if token_count > model.max_seq_length:
    raise ValueError("Query exceeds model token limit")

# Generate query embedding
query_embedding = model.encode(
    query,
    convert_to_numpy=True,
    normalize_embeddings=True
)

# Calculate vector norm
vector_norm = np.linalg.norm(query_embedding)

# Display results
print("\n" + "=" * 60)
print("QUERY EMBEDDING TEST")
print("=" * 60)

print("Query:", query)
print("Model:", MODEL_NAME)
print("Token count:", token_count)
print("Embedding shape:", query_embedding.shape)
print("Embedding dimensions:", query_embedding.size)
print("Data type:", query_embedding.dtype)
print("Vector norm:", vector_norm)

print("\nFirst 10 values:")
print(query_embedding[:10])

# Verify query embedding
assert query_embedding.shape == (384,)
assert np.isfinite(query_embedding).all()
assert np.isclose(vector_norm, 1.0, atol=1e-5, rtol=0)

print("\nQUERY EMBEDDING VERIFIED")
