import json
from pathlib import Path
from collections import defaultdict
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = ROOT / "data/processed/chunks.json"

TOKEN_OVERLAP = 40

with open(INPUT_FILE, "r", encoding="utf-8") as file:
    chunks = json.load(file)

model = SentenceTransformer("all-MiniLM-L6-v2")
tokenizer = model.tokenizer

chunk_ids = set()
groups = defaultdict(list)
errors = []

for chunk in chunks:

    chunk_id = chunk["chunk_id"]

    # Check unique IDs
    if chunk_id in chunk_ids:
        errors.append(f"Duplicate ID: {chunk_id}")

    chunk_ids.add(chunk_id)

    # Check meaningful text
    if not chunk["text"].strip():
        errors.append(f"Empty text: {chunk_id}")

    # Check character count
    if len(chunk["text"]) != chunk["character_count"]:
        errors.append(f"Character mismatch: {chunk_id}")

    # Independently calculate token count
    actual_tokens = len(tokenizer(
        chunk["text"],
        add_special_tokens=True,
        truncation=False
    )["input_ids"])

    if actual_tokens <= 2:
        errors.append(f"No content tokens: {chunk_id}")

    if actual_tokens > model.max_seq_length:
        errors.append(f"Oversized chunk: {chunk_id}")

    if actual_tokens != chunk["token_count"]:
        errors.append(f"Token count mismatch: {chunk_id}")

    # Check source metadata
    if not chunk["document"] or chunk["page"] < 1:
        errors.append(f"Invalid metadata: {chunk_id}")

    key = (chunk["document"], chunk["page"])
    groups[key].append(chunk)

# Verify token-position overlap
overlap_checks = 0
overlap_failures = 0

for key, page_chunks in groups.items():

    page_chunks.sort(key=lambda c: c["chunk_number"])

    for first, second in zip(
        page_chunks, page_chunks[1:]
    ):

        overlap_checks += 1

        actual_overlap = (
            first["token_end"] - second["token_start"]
        )

        if actual_overlap != TOKEN_OVERLAP:
            overlap_failures += 1
            errors.append(
                f"Invalid overlap: {first['chunk_id']} "
                f"and {second['chunk_id']}"
            )

# Check important keywords
keywords = [
    "94,215",
    "29,820",
    "9.30 a.m.",
    "04 to 06 weeks",
    "Advance JAVA"
]

print("=" * 60)
print("TOKEN CHUNK VERIFICATION")
print("=" * 60)

print("Total chunks:", len(chunks))
print("Unique chunk IDs:", len(chunk_ids))
print("Overlap checks:", overlap_checks)
print("Overlap failures:", overlap_failures)
print("Total errors:", len(errors))

for error in errors:
    print(error)

print("\nKEYWORD VERIFICATION")

for keyword in keywords:

    matches = [
        chunk for chunk in chunks
        if keyword.lower() in chunk["text"].lower()
    ]

    print(f"\nKeyword: {keyword}")
    print("Matching chunks:", len(matches))

    for chunk in matches[:3]:
        print(
            chunk["chunk_id"],
            "|", chunk["document"],
            "| Page:", chunk["page"]
        )

if errors:
    raise SystemExit("VERIFICATION FAILED")

print("\nVERIFICATION PASSED")
