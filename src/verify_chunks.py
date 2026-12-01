
import json
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parent.parent

FILE = ROOT / "data" / "processed" / "chunks.json"

with open(FILE, "r", encoding="utf-8") as file:
    chunks = json.load(file)

print("=" * 60)
print("CHUNK VERIFICATION")
print("=" * 60)

chunk_ids = [chunk["chunk_id"] for chunk in chunks]

unique_ids = len(chunk_ids) == len(set(chunk_ids))

valid_lengths = all(
    0 < len(chunk["text"]) <= 1000
    and chunk["character_count"] == len(chunk["text"])
    for chunk in chunks
)

valid_metadata = all(
    chunk["document"]
    and chunk["page"] >= 1
    for chunk in chunks
)

print("Total chunks:", len(chunks))
print("Unique chunk IDs:", unique_ids)
print("Valid chunk lengths:", valid_lengths)
print("Valid source metadata:", valid_metadata)

# Group chunks by document and page

groups = defaultdict(list)

for chunk in chunks:
    key = (chunk["document"], chunk["page"])
    groups[key].append(chunk)

overlap_checks = 0
overlap_failures = 0

for page_chunks in groups.values():

    page_chunks.sort(key=lambda x: x["chunk_number"])

    for first, second in zip(page_chunks, page_chunks[1:]):

        overlap_checks += 1

        if first["text"][-200:] != second["text"][:200]:
            overlap_failures += 1

print("Overlap checks:", overlap_checks)
print("Overlap failures:", overlap_failures)

# Verify important information

keywords = [
    "94,215",
    "29,820",
    "9.30 a.m.",
    "04 to 06 weeks",
    "Advance JAVA"
]

for keyword in keywords:

    print("\n" + "=" * 60)
    print("Searching for:", keyword)

    matches = [
        chunk for chunk in chunks
        if keyword.lower() in chunk["text"].lower()
    ]

    print("Matching chunks:", len(matches))

    for chunk in matches[:3]:

        print("\nChunk ID:", chunk["chunk_id"])
        print("Document:", chunk["document"])
        print("Page:", chunk["page"])
        print("Text:")
        print(chunk["text"])

    if not matches:
        print("Keyword not found.")

print("\n" + "=" * 60)
print("VERIFICATION COMPLETED")
