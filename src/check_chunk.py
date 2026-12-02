import json
from pathlib import Path
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[1]

# Load generated chunks
input_path = ROOT / "data/processed/chunks.json"

with open(input_path, "r", encoding="utf-8") as file:
    chunks = json.load(file)

# Load embedding model and tokenizer
model = SentenceTransformer("all-MiniLM-L6-v2")
tokenizer = model.tokenizer
token_limit = model.max_seq_length

token_counts = []
oversized_chunks = []

# Count tokens in every chunk without truncation
for chunk in chunks:

    tokens = tokenizer(
        chunk["text"],
        truncation=False,
        add_special_tokens=True
    )["input_ids"]

    count = len(tokens)
    token_counts.append(count)

    if count > token_limit:
        oversized_chunks.append({
            "chunk_id": chunk["chunk_id"],
            "document": chunk["document"],
            "page": chunk["page"],
            "tokens": count
        })

# Display results
print("Total chunks:", len(chunks))
print("Model token limit:", token_limit)
print("Minimum tokens:", min(token_counts))
print("Maximum tokens:", max(token_counts))
print("Average tokens:", round(
    sum(token_counts) / len(token_counts), 2
))

print("Chunks exceeding token limit:",
      len(oversized_chunks))

print("\nOversized chunks:")

for chunk in oversized_chunks:
    print(chunk)
