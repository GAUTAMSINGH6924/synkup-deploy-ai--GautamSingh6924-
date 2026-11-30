
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

FILE = ROOT / "data" / "processed" / "extracted_documents.json"

with open(FILE, "r", encoding="utf-8") as file:
    documents = json.load(file)

for document in documents:

    if document["document"] == "20261109101738-mca1352026pdf.pdf":

        print("\n" + "=" * 60)
        print("Document:", document["document"])
        print("Page:", document["page"])
        print("=" * 60)

        print(document["text"])
