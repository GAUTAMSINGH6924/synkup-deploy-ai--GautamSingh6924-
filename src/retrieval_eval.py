
import csv
import re
import statistics
from pathlib import Path

from vector_search import VectorSearch


ROOT = Path(__file__).resolve().parent.parent

INPUT_FILES = [
    ROOT / "examples.csv",
    ROOT / "experiments/day05_examples.csv"
]

OUTPUT_FILE = (
    ROOT / "experiments/day20_dense_original_retrieval_results.csv"
)

# Evidence requirements for each evaluation question
EVIDENCE_RULES = {

    "EX-01": {
        "available": True,
        "pages": [1],
        "patterns": [
            r"3rd\s*,?\s*semester",
            r"december\s+2026",
            r"8th\s*,?\s*tuesday",
            r"advance\s+java\s+for\s+web\s+and\s+enterprise\s+applications",
            r"9\.30\s*a\.m\.",
            r"12\.30\s*p\.m\."
        ]
    },

    "EX-02": {
        "available": True,
        "pages": None,
        "patterns": [
            r"0?4\s+to\s+0?6\s+weeks",
            r"summer\s+training",
            r"end\s+of\s+second\s+semester"
        ]
    },

    "EX-03": {
        "available": True,
        "pages": [1],
        "patterns": [
            r"3rd\s+sem",
            r"morning\s*\)\s*29,?820",
            r"1st\s+installment"
        ]
    },

    "EX-04": {
        "available": False,
        "pages": [9],
        "patterns": [
            r"one\s+week",
            r"2,?850"
        ]
    },

    "EX-05": {
        "available": True,
        "pages": [1],
        "patterns": [
            r"without\s+late\s+fee",
            r"17th\s+august,?\s+2026",
            r"mca\s+3rd\s+semester",
            r"1st\s+installment"
        ]
    },

    "EX-06": {
        "available": True,
        "pages": [1],
        "patterns": [
            r"3rd\s*,?\s*semester",
            r"9\.30\s*a\.m\.",
            r"december\s+2026",
            r"8th\s*,?\s*tuesday"
        ]
    },

    "EX-07": {
        "available": True,
        "pages": [1],
        "patterns": [
            r"3rd\s+sem",
            r"evening\s*\)\s*94,?215",
            r"1st\s+installment"
        ]
    }
}


def load_examples():

    examples = []

    for file_path in INPUT_FILES:

        with open(
            file_path,
            "r",
            encoding="utf-8-sig",
            newline=""
        ) as file:

            reader = csv.DictReader(file)

            examples.extend(reader)

    return examples


def normalize_text(text):

    # Convert text to lowercase
    text = text.lower()

    # Normalize whitespace
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def matches_evidence(result, example):

    rule = EVIDENCE_RULES[example["example_id"]]

    # Check source document
    if result["document"] != example["source_document"]:
        return False

    # Check allowed pages
    allowed_pages = rule["pages"]

    if allowed_pages is not None:

        if result["page"] not in allowed_pages:
            return False

    # Normalize retrieved text
    text = normalize_text(result["text"])

    # Check all required evidence patterns
    return all(
        re.search(pattern, text) is not None
        for pattern in rule["patterns"]
    )


def evaluate():

    examples = load_examples()

    ids = [example["example_id"] for example in examples]

    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate evaluation IDs")

    if set(ids) != set(EVIDENCE_RULES):
        raise ValueError("Evaluation rules do not match examples")

    engine = VectorSearch()

    evaluation_results = []

    print("\n" + "=" * 65)
    print("DAY 10 - AUTOMATED RETRIEVAL EVALUATION")
    print("=" * 65)

    print("Total examples:", len(examples))

    for example in examples:

        example_id = example["example_id"]
        question = example["question"]
        rule = EVIDENCE_RULES[example_id]

        print("\n" + "-" * 65)

        print("Example ID:", example_id)
        print("Question:", question)
        print("Expected answer:", example["expected_answer"])

        # Rank the complete searchable corpus
        response = engine.search(
            question,
            top_k=len(engine.metadata)
        )

        results = response["results"]

        # Find all chunks containing the required evidence
        matching_results = [
            result
            for result in results
            if matches_evidence(result, example)
        ]

        # Find first correct evidence rank
        best_match = (
            matching_results[0]
            if matching_results
            else None
        )

        evidence_rank = (
            best_match["rank"]
            if best_match
            else None
        )

        # Check evidence availability
        if rule["available"] and not matching_results:

            status = "evidence_rule_check_required"

        elif not rule["available"] and matching_results:

            status = "coverage_label_check_required"

        elif not rule["available"]:

            status = "ingestion_blocked"

        elif evidence_rank <= 3:

            status = "retrieval_success"

        else:

            status = "retrieval_failure"

        # Metrics for available evidence
        if rule["available"]:

            hit_1 = int(evidence_rank == 1)

            hit_3 = int(
                evidence_rank is not None
                and evidence_rank <= 3
            )

            hit_5 = int(
                evidence_rank is not None
                and evidence_rank <= 5
            )

            hit_10 = int(
                evidence_rank is not None
                and evidence_rank <= 10
            )

            rr_3 = (
                1 / evidence_rank
                if hit_3
                else 0
            )

        else:

            hit_1 = ""
            hit_3 = ""
            hit_5 = ""
            hit_10 = ""
            rr_3 = ""

        top_result = results[0]

        row = {

            "example_id": example_id,

            "question": question,

            "expected_answer": example["expected_answer"],

            "source_document": example["source_document"],

            "expected_page": example["page_number"],

            "owner_validation": example["owner_validation"],

            "evidence_available": rule["available"],

            "matching_chunks": len(matching_results),

            "evidence_rank": (
                evidence_rank
                if evidence_rank is not None
                else ""
            ),

            "evidence_chunk_id": (
                best_match["chunk_id"]
                if best_match
                else ""
            ),

            "evidence_page": (
                best_match["page"]
                if best_match
                else ""
            ),

            "evidence_similarity": (
                round(best_match["similarity"], 6)
                if best_match
                else ""
            ),

            "top_1_chunk_id": top_result["chunk_id"],

            "top_1_similarity": round(
                top_result["similarity"], 6
            ),

            "top_3_chunk_ids": " | ".join(
                result["chunk_id"]
                for result in results[:3]
            ),

            "hit_at_1": hit_1,

            "hit_at_3": hit_3,

            "hit_at_5": hit_5,

            "hit_at_10": hit_10,

            "reciprocal_rank_at_3": rr_3,

            "retrieval_latency_ms": round(
                response["retrieval_latency_ms"], 4
            ),

            "status": status
        }

        evaluation_results.append(row)

        print("Top-1 chunk:", top_result["chunk_id"])
        print("Matching evidence chunks:", len(matching_results))
        print("Correct evidence rank:", evidence_rank)
        print("Hit@1:", hit_1)
        print("Hit@3:", hit_3)
        print("Status:", status)

        print(
            "Retrieval latency:",
            row["retrieval_latency_ms"],
            "ms"
        )

    # Save results
    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(evaluation_results[0].keys())
        )

        writer.writeheader()
        writer.writerows(evaluation_results)

    # Select questions with expected searchable evidence
    eligible = [
        row
        for row in evaluation_results
        if row["evidence_available"]
    ]

    total = len(evaluation_results)
    available = len(eligible)

    print("\n" + "=" * 65)
    print("EVALUATION SUMMARY")
    print("=" * 65)

    print("Total questions:", total)
    print("Expected searchable questions:", available)
    print("Expected ingestion-blocked questions:", total - available)

    print(
        "Expected evidence coverage:",
        round(available / total * 100, 2),
        "%"
    )

    review_required = [
        row["example_id"]
        for row in evaluation_results
        if row["status"].endswith("check_required")
    ]

    if review_required:

        print("\nWARNING: Evidence labels or rules need review:")
        print(", ".join(review_required))
        print("Metrics are provisional until reviewed.")

    for k in [1, 3, 5, 10]:

        hits = sum(
            row[f"hit_at_{k}"]
            for row in eligible
        )

        print(
            f"Hit@{k}:",
            f"{hits}/{available}",
            f"({hits / available * 100:.2f}%)"
        )

    mrr_3 = statistics.mean(
        row["reciprocal_rank_at_3"]
        for row in eligible
    )

    mean_latency = statistics.mean(
        row["retrieval_latency_ms"]
        for row in evaluation_results
    )

    print("MRR@3:", round(mrr_3, 4))

    print(
        "Average full-ranking latency:",
        round(mean_latency, 4),
        "ms"
    )

    print("\nResults saved to:", OUTPUT_FILE)

    print("\nRETRIEVAL EVALUATION COMPLETED")


if __name__ == "__main__":
    evaluate()
