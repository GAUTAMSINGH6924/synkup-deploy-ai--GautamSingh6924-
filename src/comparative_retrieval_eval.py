import csv
import tempfile
from pathlib import Path

import pymupdf
from sentence_transformers import SentenceTransformer

from vector_search import VectorSearch
from uploaded_document_index import UploadedDocumentIndex


ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "experiments" / "day19_evaluation_dataset.csv"
OUTPUT_DIR = ROOT / "experiments"

SYNTHETIC_DOCS = {
    "Programming.pdf": "Python Recap\nA list comprehension creates a list by applying an expression to each item in an iterable.\nExample: squares = [x * x for x in range(5)]. The result is [0, 1, 4, 9, 16].",
    "GeneralScience.pdf": "Plant Biology\nPhotosynthesis converts light energy into chemical energy in chloroplasts.\nIt uses carbon dioxide and water and produces glucose and oxygen.\nThe process mainly occurs in green leaves.",
    "CompanyPolicy.pdf": "Remote Work Policy\nEmployees may work remotely on Tuesdays and Thursdays.\nRequests must be submitted at least two working days before the remote day.\nThe maximum remote-work period without manager approval is four consecutive weeks.",
}


def create_text_pdf(path, text):
    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((72, 72), text, fontsize=11)
    document.save(path)
    document.close()


def create_scanned_pdf(path):
    source = pymupdf.open()
    page = source.new_page(width=595, height=842)
    page.insert_text(
        (72, 120),
        "OCR Test Policy\nThe maximum remote-work period is four consecutive weeks.\n"
        "Requests require two working days notice.",
        fontsize=16
    )
    pixmap = page.get_pixmap(dpi=150)
    document = pymupdf.open()
    scanned = document.new_page(width=595, height=842)
    scanned.insert_image(scanned.rect, pixmap=pixmap, keep_proportion=True)
    document.save(path)
    document.close()
    source.close()


def reciprocal_rank(row, rank):
    return 1.0 / rank if rank else 0.0


def evaluate():
    university = VectorSearch()
    model = university.model
    rows = []

    with tempfile.TemporaryDirectory() as temp_dir:
        temp = Path(temp_dir)
        uploaded = {}
        for filename, text in SYNTHETIC_DOCS.items():
            path = temp / filename
            create_text_pdf(path, text)
            index = UploadedDocumentIndex(model=model)
            index.build(path.read_bytes(), filename)
            uploaded[filename] = index

        scanned_path = temp / "scanned_policy.pdf"
        create_scanned_pdf(scanned_path)
        scanned_index = UploadedDocumentIndex(model=model)
        scanned_index.build(scanned_path.read_bytes(), scanned_path.name)
        uploaded["scanned_policy.pdf"] = scanned_index

        with open(DATASET, "r", encoding="utf-8-sig", newline="") as file:
            import csv
            examples = list(csv.DictReader(file))

        for example in examples:
            document_collection = example["document_collection"]
            source_document = example["source_document"]
            if source_document in uploaded:
                engine = uploaded[source_document]
                applicable = True
            elif document_collection == "university":
                engine = university
                applicable = True
            else:
                continue

            if not applicable:
                continue

            expected_page = int(example["page_number"]) if str(example["page_number"]).isdigit() else None
            passage = " ".join(example["supporting_passage"].lower().split())

            for mode in ("dense", "hybrid"):
                response = engine.search(
                    example["question"],
                    top_k=min(10, len(engine.metadata)),
                    retrieval_mode=mode
                )
                rank = None
                for result in response["results"]:
                    result_text = " ".join(result["text"].lower().split())
                    document_match = result["document"] == source_document
                    page_match = expected_page is None or result["page"] == expected_page
                    evidence_match = (
                        document_match
                        and page_match
                        and (
                            any(term in result_text for term in passage.split(" ") if len(term) >= 5)
                            or passage[:30].lower() in result_text
                        )
                    )
                    if evidence_match:
                        rank = result["rank"]
                        break

                rows.append({
                    "question_id": example["question_id"],
                    "question": example["question"],
                    "document_collection": document_collection,
                    "source_document": source_document,
                    "expected_page": expected_page or "",
                    "retrieval_mode": mode,
                    "evidence_rank": rank or "",
                    "hit_at_1": int(rank == 1) if rank else 0,
                    "hit_at_3": int(rank is not None and rank <= 3),
                    "hit_at_5": int(rank is not None and rank <= 5),
                    "hit_at_10": int(rank is not None and rank <= 10),
                    "reciprocal_rank": reciprocal_rank(rank, rank) if rank else 0.0,
                    "retrieval_latency_ms": round(response["retrieval_latency_ms"], 4),
                    "validation_status": "pending_manual_semantic_review",
                })

    OUTPUT_FILE = OUTPUT_DIR / "day20_dense_vs_hybrid_retrieval.csv"
    fieldnames = list(rows[0].keys())
    with open(OUTPUT_FILE, "w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print("=" * 60)
    print("RETRIEVAL-ONLY COMPARATIVE EVALUATION")
    print("=" * 60)
    print("Rows:", len(rows))
    for mode in ("dense", "hybrid"):
        selected = [row for row in rows if row["retrieval_mode"] == mode]
        eligible = [row for row in selected if row["validation_status"] == "pending_manual_semantic_review"]
        total = len(eligible)
        if not total:
            continue
        print(mode)
        for k in (1, 3, 5, 10):
            hits = sum(row[f"hit_at_{k}"] for row in eligible)
            print(f"Hit@{k}: {hits}/{total} ({hits / total * 100:.2f}%)")
        print("MRR:", round(sum(row["reciprocal_rank"] for row in eligible) / total, 4))
        print("Mean latency ms:", round(
            sum(row["retrieval_latency_ms"] for row in eligible) / total, 4
        ))
    print("Results:", OUTPUT_FILE)
    print("Groq API calls: 0")


if __name__ == "__main__":
    evaluate()
