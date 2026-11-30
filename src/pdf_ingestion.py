
import pymupdf
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

PDF_FOLDER = ROOT / "data" / "private"
OUTPUT_FOLDER = ROOT / "data" / "processed"

OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_FOLDER / "extracted_documents.json"

documents = []

pdf_files = sorted(PDF_FOLDER.glob("*.pdf"))

total_pages = 0
empty_pages = 0

if not pdf_files:
    print("No PDF files found.")
    raise SystemExit(1)

for pdf_file in pdf_files:

    print("\n" + "=" * 60)
    print("Processing:", pdf_file.name)

    try:
        with pymupdf.open(pdf_file) as pdf:

            print("Total pages:", len(pdf))

            for page_number, page in enumerate(pdf, start=1):

                text = page.get_text(sort=True).strip()

                total_pages += 1

                if not text:
                    empty_pages += 1
                    print(f"Page {page_number}: No text found")

                else:
                    print(
                        f"Page {page_number}: "
                        f"{len(text)} characters extracted"
                    )

                documents.append({
                    "document": pdf_file.name,
                    "page": page_number,
                    "text": text,
                    "status": "extracted" if text else "no_text"
                })

    except Exception as error:
        print("Error processing PDF:", error)

with open(OUTPUT_FILE, "w", encoding="utf-8") as file:

    json.dump(
        documents,
        file,
        indent=4,
        ensure_ascii=False
    )

print("\n" + "=" * 60)
print("PDF INGESTION COMPLETED")
print("PDF files found:", len(pdf_files))
print("Total pages processed:", total_pages)
print("Pages with text:", total_pages - empty_pages)
print("Pages without text:", empty_pages)
print("Output saved to:", OUTPUT_FILE)
