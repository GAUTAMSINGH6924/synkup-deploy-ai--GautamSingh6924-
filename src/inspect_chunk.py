
import json
from pathlib import Path
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[1]

with open(
    ROOT / "data/processed/chunks.json",
    "r",
    encoding="utf-8"
) as file:
    chunks = json.load(file)

model = SentenceTransformer("all-MiniLM-L6-v2")
tokenizer = model.tokenizer

for chunk in chunks:

    tokens = tokenizer(
        chunk["text"],
        truncation=False,
        add_special_tokens=True
    )["input_ids"]

    count = len(tokens)

    if count <= 2 or count > model.max_seq_length:

        print("\n" + "=" * 60)
        print("Chunk ID:", chunk["chunk_id"])
        print("Document:", chunk["document"])
        print("Page:", chunk["page"])
        print("Characters:", len(chunk["text"]))
        print("Tokens:", count)

        print("\nRaw text:")
        print(repr(chunk["text"]))

        print("\nDecoded tokens:")
        print(tokenizer.convert_ids_to_tokens(tokens))
