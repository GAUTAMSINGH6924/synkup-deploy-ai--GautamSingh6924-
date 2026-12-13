import csv
import tempfile
from pathlib import Path

import pymupdf
from sentence_transformers import SentenceTransformer
from uploaded_document_index import UploadedDocumentIndex

from uploaded_pdf import UploadedPDFProcessor


ROOT = Path(__file__).resolve().parent.parent
OUTPUT_FILE = ROOT / "experiments" / "day16_ocr_results.csv"


def create_scanned_pdf(path):
    document = pymupdf.open()
    text_page = document.new_page(width=595, height=842)
    text_page.insert_text(
        (72, 120),
        "Mixed Document\nThis text page is directly extractable.",
        fontsize=16
    )

    source = pymupdf.open()
    scanned_source = source.new_page(width=595, height=842)
    scanned_source.insert_text(
        (72, 120),
        "OCR Test Policy\n"
        "The maximum remote-work period is four consecutive weeks.\n"
        "Requests require two working days notice.",
        fontsize=16
    )
    pixmap = scanned_source.get_pixmap(dpi=150)
    scanned_page = document.new_page(width=595, height=842)
    scanned_page.insert_image(
        scanned_page.rect,
        pixmap=pixmap,
        keep_proportion=True
    )
    document.save(path)
    document.close()
    source.close()


def main():
    processor = UploadedPDFProcessor()
    rows = []

    with tempfile.TemporaryDirectory() as temp_dir:
        pdf_path = Path(temp_dir) / "scanned_policy.pdf"
        create_scanned_pdf(pdf_path)

        result = processor.extract(pdf_path.read_bytes(), pdf_path.name)
        for page in result["pages"]:
            text = page["text"]
            rows.append({
                "document": pdf_path.name,
                "page": page["page"],
                "extraction_status": page["status"],
                "meaningful_text": bool(text and any(c.isalnum() for c in text)),
                "policy_text_found": (
                    "four consecutive weeks" in text.lower()
                    and "two working days" in text.lower()
                ),
                "ocr_attempted": result["ocr_attempted"],
                "ocr_succeeded": result["ocr_succeeded"],
            })

        model = SentenceTransformer("all-MiniLM-L6-v2")
        index = UploadedDocumentIndex(model=model)
        index.build(pdf_path.read_bytes(), pdf_path.name)
        search = index.search(
            "What is the maximum remote-work period?",
            top_k=3,
            retrieval_mode="hybrid"
        )
        rows[0]["indexed_chunks"] = index.document_info["total_chunks"]
        rows[0]["retrieved_page"] = (
            search["results"][0]["page"] if search["results"] else ""
        )

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with open(OUTPUT_FILE, "w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print("=" * 60)
    print("OCR SUPPORT TEST")
    print("=" * 60)
    print("Pages:", len(rows))
    print("OCR attempted:", result["ocr_attempted"])
    print("OCR succeeded:", result["ocr_succeeded"])
    print("Policy text found:",
          any(row["policy_text_found"] for row in rows))
    print("Mixed PDF page statuses:",
          ",".join(row["extraction_status"] for row in rows))
    print("OCR page limit:", 20)
    print("OCR time limit:", 45)
    assert len(result["pages"]) == 2
    assert result["pages"][0]["status"] == "extracted"
    assert result["pages"][1]["status"] == "ocr"
    print("Results:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
