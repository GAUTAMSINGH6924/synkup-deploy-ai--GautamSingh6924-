
import re
import json
from pathlib import Path
from collections import Counter
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = ROOT / "data/processed/extracted_documents.json"
OUTPUT_FILE = ROOT / "data/processed/chunks.json"

CHUNK_SIZE = 240
CHUNK_OVERLAP = 40

model = SentenceTransformer("all-MiniLM-L6-v2")
tokenizer = model.tokenizer

chunks = []
skipped_pages = 0

with open(INPUT_FILE, "r", encoding="utf-8") as file:
    documents = json.load(file)

for document in documents:

    text = document["text"].strip()

    # Normalize whitespace
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = text.strip()

    if not text:
        skipped_pages += 1
        continue

    # Tokenize without losing original character positions
    encoded = tokenizer(
        text,
        add_special_tokens=False,
        truncation=False,
        return_offsets_mapping=True,
        verbose=False
    )

    offsets = encoded["offset_mapping"]

    if not offsets:
        skipped_pages += 1
        continue

    start = 0
    chunk_number = 1

    while start < len(offsets):

        end = min(start + CHUNK_SIZE, len(offsets))

        # Recover original text using character offsets
        char_start = offsets[start][0]
        char_end = offsets[end - 1][1]

        chunk_text = text[char_start:char_end]

        # Check actual token count including special tokens
        actual_tokens = len(tokenizer(
            chunk_text,
            add_special_tokens=True,
            truncation=False
        )["input_ids"])

        if actual_tokens > model.max_seq_length:
            raise ValueError(
                f"Chunk exceeds model limit: {actual_tokens}"
            )

        chunks.append({
            "chunk_id": f"CHUNK-{len(chunks) + 1:04d}",
            "document": document["document"],
            "page": document["page"],
            "chunk_number": chunk_number,
            "character_count": len(chunk_text),
            "token_count": actual_tokens,
            "token_start": start,
            "token_end": end,
            "text": chunk_text
        })

        chunk_number += 1

        if end == len(offsets):
            break

        start = end - CHUNK_OVERLAP

with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
    json.dump(
        chunks,
        file,
        indent=4,
        ensure_ascii=False
    )

counts = Counter(chunk["document"] for chunk in chunks)
lengths = [chunk["token_count"] for chunk in chunks]

print("=" * 60)
print("TOKEN-BASED CHUNKING COMPLETED")
print("=" * 60)

print("Model token limit:", model.max_seq_length)
print("Chunk size:", CHUNK_SIZE)
print("Token overlap:", CHUNK_OVERLAP)
print("Total page records:", len(documents))
print("Pages skipped:", skipped_pages)
print("Total chunks:", len(chunks))

if lengths:
    print("Minimum tokens:", min(lengths))
    print("Maximum tokens:", max(lengths))
    print("Average tokens:", round(
        sum(lengths) / len(lengths), 2
    ))

print("\nChunks per document:")

for document, count in counts.items():
    print(f"{document}: {count}")

print("\nOutput saved to:", OUTPUT_FILE)
