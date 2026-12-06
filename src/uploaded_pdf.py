import pymupdf
from pathlib import Path


MAX_FILE_SIZE = 20 * 1024 * 1024
MAX_PAGES = 300


class UploadedPDFProcessor:

    def extract(self, file_bytes, filename):

        filename = Path(filename).name

        if not filename.lower().endswith(".pdf"):
            raise ValueError("Only PDF files are supported.")

        if not file_bytes:
            raise ValueError("The uploaded PDF is empty.")

        if len(file_bytes) > MAX_FILE_SIZE:
            raise ValueError("PDF exceeds the 20 MB file size limit.")

        try:
            document = pymupdf.open(
                stream=file_bytes,
                filetype="pdf"
            )

        except Exception as error:
            raise ValueError(
                "The uploaded file is not a readable PDF."
            ) from error

        pages = []

        with document:

            if document.needs_pass:
                raise ValueError(
                    "Password-protected PDFs are not supported."
                )

            total_pages = len(document)

            if total_pages == 0:
                raise ValueError("The PDF contains no pages.")

            if total_pages > MAX_PAGES:
                raise ValueError(
                    f"PDF exceeds the {MAX_PAGES}-page limit."
                )

            for page_index, page in enumerate(document):

                text = page.get_text(sort=True).strip()

                pages.append({
                    "document": filename,
                    "page": page_index + 1,
                    "text": text,
                    "status": "extracted" if text else "no_text"
                })

        extracted_pages = sum(
            1 for page in pages
            if page["status"] == "extracted"
        )

        skipped_pages = total_pages - extracted_pages

        if extracted_pages == 0:
            raise ValueError(
                "No searchable text was found. "
                "The PDF may require OCR."
            )

        return {
            "document": filename,
            "file_size_bytes": len(file_bytes),
            "total_pages": total_pages,
            "extracted_pages": extracted_pages,
            "skipped_pages": skipped_pages,
            "extraction_coverage": round(
                extracted_pages / total_pages * 100, 2
            ),
            "pages": pages
        }