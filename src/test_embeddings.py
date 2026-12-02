
from sentence_transformers import SentenceTransformer

# Load the pretrained embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Sample sentences
sentences = [
    "What is the tuition fee for MCA?",
    "How much does the MCA course cost?",
    "When does the examination start?"
]

# Generate normalized embeddings
embeddings = model.encode(
    sentences,
    normalize_embeddings=True
)

# Display embedding information
print("Embedding shape:", embeddings.shape)
print("Embedding dimensions:", embeddings.shape[1])
print("Model token limit:", model.max_seq_length)

print("\nFirst 10 values of the first embedding:")
print(embeddings[0][:10])

# Calculate similarity
similarities = embeddings @ embeddings.T

print("\nSimilarity matrix:")
print(similarities)

print("\nSentence A vs B:", similarities[0][1])
print("Sentence A vs C:", similarities[0][2])
print("Sentence B vs C:", similarities[1][2])
