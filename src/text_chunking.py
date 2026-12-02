
import re
import json
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = ROOT / "data" / "processed" / "extracted_documents.json"
OUTPUT_FILE = ROOT / "data" / "processed" / "chunks.json"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

chunks = []
skipped_pages = 0
skipped_chunks = 0


def split_text(text, chunk_size, overlap):

    if not 0 <= overlap < chunk_size:
        raise ValueError("Invalid chunk overlap")

    result = []
    start = 0

    while start < len(text):

        end = min(start + chunk_size, len(text))

        chunk_text = text[start:end]

        result.append(chunk_text)

        if end == len(text):
            break

        start = end - overlap

    return result


with open(INPUT_FILE, "r", encoding="utf-8") as file:
    documents = json.load(file)


for document in documents:

    text = document["text"].strip()

    # Normalize excessive horizontal whitespace
    text = re.sub(r"[ \t]+", " ", text)

    # Normalize excessive blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Remove leading and trailing whitespace
    text = text.strip()

    if not text:
        skipped_pages += 1
        continue

    page_chunks = split_text(
        text,
        CHUNK_SIZE,
        CHUNK_OVERLAP
    )

    for index, chunk_text in enumerate(page_chunks, start=1):

        # Skip whitespace-only chunks
        if not chunk_text.strip():
            skipped_chunks += 1
            continue

        chunks.append({
            "chunk_id": f"CHUNK-{len(chunks) + 1:04d}",
            "document": document["document"],
            "page": document["page"],
            "chunk_number": index,
            "character_count": len(chunk_text),
            "text": chunk_text
        })


with open(OUTPUT_FILE, "w", encoding="utf-8") as file:

    json.dump(
        chunks,
        file,
        indent=4,
        ensure_ascii=False
    )


document_counts = Counter(
    chunk["document"] for chunk in chunks
)

print("=" * 60)
print("TEXT CHUNKING COMPLETED")
print("=" * 60)

print("Chunk size:", CHUNK_SIZE)
print("Chunk overlap:", CHUNK_OVERLAP)
print("Total page records:", len(documents))
print("Pages skipped:", skipped_pages)
print("Whitespace chunks skipped:", skipped_chunks)
print("Total chunks generated:", len(chunks))

if chunks:

    lengths = [
        chunk["character_count"]
        for chunk in chunks
    ]

    print("Minimum chunk length:", min(lengths))
    print("Maximum chunk length:", max(lengths))
    print("Average chunk length:", round(
        sum(lengths) / len(lengths), 2
    ))

print("\nChunks per document:")

for document, count in document_counts.items():
    print(f"{document}: {count}")

print("\nOutput saved to:", OUTPUT_FILE)