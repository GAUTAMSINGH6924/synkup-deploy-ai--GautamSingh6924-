from pathlib import Path
from uploaded_pdf import UploadedPDFProcessor


ROOT = Path(__file__).resolve().parent.parent

PDF_FILE = (
    ROOT
    / "data"
    / "private"
    / "Ongoing Fee Notice 2026-27.pdf"
)


def main():

    if not PDF_FILE.exists():
        raise FileNotFoundError(PDF_FILE)

    processor = UploadedPDFProcessor()

    file_bytes = PDF_FILE.read_bytes()

    result = processor.extract(
        file_bytes=file_bytes,
        filename=PDF_FILE.name
    )

    print("=" * 60)
    print("UPLOADED PDF EXTRACTION TEST")
    print("=" * 60)

    print("Document:", result["document"])
    print("File size:", result["file_size_bytes"], "bytes")
    print("Total pages:", result["total_pages"])
    print("Extracted pages:", result["extracted_pages"])
    print("Skipped pages:", result["skipped_pages"])
    print("Extraction coverage:",
          result["extraction_coverage"], "%")

    print("\nPAGE DETAILS")
    print("-" * 60)

    for page in result["pages"]:

        print("\nPage:", page["page"])
        print("Status:", page["status"])
        print("Characters:", len(page["text"]))
        print("Preview:", page["text"][:300])

    print("\nKEYWORD VERIFICATION")
    print("-" * 60)

    combined_text = "\n".join(
        page["text"] for page in result["pages"]
    )

    keywords = ["94,215", "29,820"]

    for keyword in keywords:

        found = keyword in combined_text

        print(
            keyword,
            "FOUND" if found else "NOT FOUND"
        )

        assert found, f"Missing keyword: {keyword}"

    assert result["total_pages"] == 3
    assert result["extracted_pages"] == 3

    print("\nPDF EXTRACTION TEST PASSED")


if __name__ == "__main__":
    main()