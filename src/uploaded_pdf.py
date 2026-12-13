import pymupdf
from pathlib import Path
import time


MAX_FILE_SIZE = 20 * 1024 * 1024
MAX_PAGES = 300
OCR_MIN_MEANINGFUL_CHARS = 30
OCR_MAX_PAGES = 20
OCR_MAX_SECONDS = 45
OCR_DPI = 150
OCR_LANGUAGE = "eng"


class UploadedPDFProcessor:

    def _meaningful_text(self, text):
        meaningful = sum(character.isalnum() for character in (text or ""))
        return meaningful

    def _ocr_page(self, page):
        text_page = page.get_textpage_ocr(
            language=OCR_LANGUAGE,
            dpi=OCR_DPI,
            full=False
        )
        return page.get_text("text", textpage=text_page).strip()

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

            ocr_attempted = 0
            ocr_succeeded = 0
            ocr_start = time.perf_counter()
            ocr_time_limit_reached = False

            for page_index, page in enumerate(document):

                text = page.get_text(sort=True).strip()
                extraction_status = "extracted"

                if (
                    self._meaningful_text(text)
                    < OCR_MIN_MEANINGFUL_CHARS
                    and ocr_attempted < OCR_MAX_PAGES
                ):
                    elapsed_seconds = time.perf_counter() - ocr_start
                    if elapsed_seconds >= OCR_MAX_SECONDS:
                        ocr_time_limit_reached = True
                        pages.append({
                            "document": filename,
                            "page": page_index + 1,
                            "text": "",
                            "status": "ocr_timeout"
                        })
                        continue
                    ocr_attempted += 1
                    try:
                        ocr_text = self._ocr_page(page)
                        if self._meaningful_text(ocr_text) >= 5:
                            text = ocr_text
                            ocr_succeeded += 1
                            extraction_status = "ocr"
                        else:
                            extraction_status = "ocr_failed"
                    except Exception:
                        extraction_status = "ocr_failed"

                if not text or not any(
                    character.isalnum() for character in text
                ):
                    extraction_status = "no_text"

                pages.append({
                    "document": filename,
                    "page": page_index + 1,
                    "text": text,
                    "status": extraction_status
                })

        extracted_pages = sum(
            1 for page in pages
            if page["status"] in {"extracted", "ocr"}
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
            "ocr_attempted": ocr_attempted,
            "ocr_succeeded": ocr_succeeded,
            "ocr_elapsed_seconds": round(
                time.perf_counter() - ocr_start,
                4
            ),
            "ocr_time_limit_seconds": OCR_MAX_SECONDS,
            "ocr_time_limit_reached": ocr_time_limit_reached,
            "extraction_coverage": round(
                extracted_pages / total_pages * 100, 2
            ),
            "pages": pages
        }