import csv
import tempfile
from pathlib import Path

import pymupdf

from sentence_transformers import SentenceTransformer
from uploaded_document_index import UploadedDocumentIndex


ROOT = Path(__file__).resolve().parent.parent
OUTPUT_FILE = ROOT / "experiments" / "day15_cross_domain_results.csv"

DOCUMENTS = {
    "Programming.pdf": (
        "Python Recap\n"
        "A list comprehension creates a list by applying an expression to each item in an iterable.\n"
        "Example: squares = [x * x for x in range(5)].\n"
        "The result is [0, 1, 4, 9, 16]."
    ),
    "GeneralScience.pdf": (
        "Plant Biology\n"
        "Photosynthesis converts light energy into chemical energy in chloroplasts.\n"
        "It uses carbon dioxide and water and produces glucose and oxygen.\n"
        "The process mainly occurs in green leaves."
    ),
    "CompanyPolicy.pdf": (
        "Remote Work Policy\n"
        "Employees may work remotely on Tuesdays and Thursdays.\n"
        "Requests must be submitted at least two working days before the remote day.\n"
        "The maximum remote-work period without manager approval is four consecutive weeks."
    )
}

QUESTIONS = [
    ("Programming.pdf", "What does a list comprehension do?", "creates a list", "direct"),
    ("Programming.pdf", "Explain the result of the square example.", "[0, 1, 4, 9, 16]", "explanation"),
    ("Programming.pdf", "What is the remote-work approval period?", "", "unsupported"),
    ("GeneralScience.pdf", "Which structures perform photosynthesis?", "chloroplasts", "direct"),
    ("GeneralScience.pdf", "Explain the inputs and outputs of photosynthesis.", "carbon dioxide and water", "explanation"),
    ("CompanyPolicy.pdf", "Which remote days are allowed?", "Tuesdays and Thursdays", "direct"),
    ("CompanyPolicy.pdf", "How much advance notice is required?", "two working days", "direct"),
]


def create_pdf(path, text):
    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((72, 72), text, fontsize=11)
    document.save(path)
    document.close()


def contains_answer(text, answer):
    if not answer:
        return False
    normalized = " ".join(text.lower().replace("[" , "").replace("]", "").split())
    return " ".join(answer.lower().replace("[", "").replace("]", "").split()) in normalized


def main():
    model = SentenceTransformer("all-MiniLM-L6-v2")
    rows = []

    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir)
        indices = {}
        for filename, text in DOCUMENTS.items():
            pdf_path = temp_path / filename
            create_pdf(pdf_path, text)
            index = UploadedDocumentIndex(model=model)
            index.build(pdf_path.read_bytes(), filename)
            indices[filename] = index

        for active_document, question, answer, question_type in QUESTIONS:
            active_index = indices[active_document]

            for retrieval_mode in ("dense", "hybrid"):
                response = active_index.search(
                    question,
                    top_k=3,
                    retrieval_mode=retrieval_mode
                )
                combined = " ".join(
                    result["text"] for result in response["results"]
                )
                evidence_correct = contains_answer(combined, answer)
                isolated = all(
                    result["document"] == active_document
                    for result in response["results"]
                )
                if question_type == "unsupported":
                    status = "abstention_context_verified" if not evidence_correct else "leakage_or_wrong_evidence"
                else:
                    status = "answer_evidence_present" if evidence_correct else "evidence_missing"

                top = response["results"][0]
                rows.append({
                    "document": active_document,
                    "question": question,
                    "question_type": question_type,
                    "expected_answer_fragment": answer,
                    "retrieval_mode": retrieval_mode,
                    "status": status,
                    "top_chunk_id": top["chunk_id"],
                    "top_page": top["page"],
                    "top_similarity": round(top["similarity"], 6),
                    "document_isolated": isolated,
                    "retrieval_latency_ms": round(response["retrieval_latency_ms"], 4),
                })

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with open(OUTPUT_FILE, "w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print("=" * 60)
    print("CROSS-DOMAIN PDF TEST")
    print("=" * 60)
    print("Documents:", len(DOCUMENTS))
    print("Questions:", len(QUESTIONS))
    print("Configurations: dense, hybrid")
    print("Isolation failures:", sum(not row["document_isolated"] for row in rows))
    print("Unsupported contexts with no evidence:", sum(
        row["status"] == "abstention_context_verified"
        for row in rows
    ))
    print("Results:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
