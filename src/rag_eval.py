
import csv
import json
from pathlib import Path

from groq import APIError
from rag_pipeline import RAGPipeline


ROOT = Path(__file__).resolve().parent.parent

EXAMPLE_FILES = [
    ROOT / "examples.csv",
    ROOT / "experiments/day05_examples.csv"
]

OUTPUT_FILE = (
    ROOT / "experiments/day20_rag_api_results.csv"
)


def load_examples():

    examples = []

    for path in EXAMPLE_FILES:

        with open(
            path,
            "r",
            encoding="utf-8-sig",
            newline=""
        ) as file:

            reader = csv.DictReader(file)

            examples.extend(list(reader))

    return examples


def main():

    examples = load_examples()

    print("Evaluation questions:", len(examples))

    assert len(examples) == 7

    assert len({
        example["example_id"]
        for example in examples
    }) == 7

    pipeline = RAGPipeline()

    results = []

    print("\n" + "=" * 60)
    print("DAY 11 END-TO-END RAG EVALUATION")
    print("=" * 60)

    for example in examples:

        example_id = example["example_id"]

        question = example["question"]

        print("\n" + "-" * 60)

        print("Example:", example_id)

        print("Question:", question)

        print(
            "Expected answer:",
            example["expected_answer"]
        )

        row = {
            "example_id": example_id,
            "question": question,
            "expected_answer": example["expected_answer"],
            "expected_document": example["source_document"],
            "expected_page": example["page_number"],
            "owner_validation": example["owner_validation"],
            "top_k": 3,
            "answer_correctness": "pending_review",
            "citation_correctness": "pending_review",
            "evidence_retrieved": "pending_review",
            "unsupported_claim": "pending_review",
            "review_note": ""
        }

        try:

            result = pipeline.ask(
                question,
                top_k=3
            )

        except (APIError, ValueError) as error:

            row.update({
                "status": "error",
                "review_note": type(error).__name__
            })

            results.append(row)

            print("Evaluation error:", type(error).__name__)

            continue

        retrieved_sources = [
            {
                "source_id": source["source_id"],
                "chunk_id": source["chunk_id"],
                "document": source["document"],
                "page": source["page"],
                "similarity": source["similarity"]
            }
            for source in result["sources"]
        ]

        cited_sources = [
            {
                "source_id": source["source_id"],
                "chunk_id": source["chunk_id"],
                "document": source["document"],
                "page": source["page"]
            }
            for source in result["cited_sources"]
        ]

        row.update({
            "model": result["model"],
            "raw_answer": result["raw_answer"],
            "generated_answer": result["answer"],
            "status": result["status"],
            "validation_passed": result["validation_passed"],
            "validation_reason": result["validation_reason"],
            "citation_count": result["citation_count"],
            "retrieved_sources": json.dumps(
                retrieved_sources,
                ensure_ascii=False
            ),
            "cited_sources": json.dumps(
                cited_sources,
                ensure_ascii=False
            ),
            "unresolved_citations": json.dumps(
                result["unresolved_citations"]
            ),
            "prompt_tokens": result["prompt_tokens"],
            "completion_tokens": result["completion_tokens"],
            "total_tokens": result["total_tokens"],
            "retrieval_latency_ms": round(
                result["retrieval_latency_ms"], 4
            ),
            "generation_latency_ms": round(
                result["generation_latency_ms"], 4
            ),
            "validation_latency_ms": round(
                result["validation_latency_ms"], 4
            ),
            "total_latency_ms": round(
                result["total_latency_ms"], 4
            ),
            "finish_reason": result["finish_reason"]
        })

        results.append(row)

        print("\nGenerated answer:")

        print(result["answer"])

        print("Status:", result["status"])

        print(
            "Validation passed:",
            result["validation_passed"]
        )

        print("Total tokens:", result["total_tokens"])

        print(
            "Total latency:",
            round(result["total_latency_ms"], 4),
            "ms"
        )

        print("\nRetrieved sources:")

        for source in retrieved_sources:

            print(
                f'{source["source_id"]} | '
                f'{source["chunk_id"]} | '
                f'{source["document"]} | '
                f'Page {source["page"]} | '
                f'{source["similarity"]:.6f}'
            )

        print("\nCited sources:")

        if not cited_sources:

            print("None")

        for source in cited_sources:

            print(
                f'{source["source_id"]} | '
                f'{source["document"]} | '
                f'Page {source["page"]}'
            )

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    fieldnames = list(
        dict.fromkeys(
            key
            for row in results
            for key in row
        )
    )

    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()

        writer.writerows(results)

    completed = [
        row for row in results
        if row["status"] != "error"
    ]

    print("\n" + "=" * 60)

    print("EVALUATION SUMMARY")

    print("=" * 60)

    print("Total questions:", len(results))

    print("Completed:", len(completed))

    print("Errors:", len(results) - len(completed))

    for status in [
        "answered",
        "abstained",
        "clarification_required",
        "rejected"
    ]:

        count = sum(
            row["status"] == status
            for row in completed
        )

        print(f"{status}: {count}")

    print(
        "Recorded total tokens:",
        sum(
            row["total_tokens"] or 0
            for row in completed
        )
    )

    if completed:

        average_latency = sum(
            row["total_latency_ms"]
            for row in completed
        ) / len(completed)

        print(
            "Average pipeline latency:",
            round(average_latency, 4),
            "ms"
        )

    print("\nResults saved to:", OUTPUT_FILE)

    print("Answer correctness: PENDING MANUAL REVIEW")

    print("Citation correctness: PENDING MANUAL REVIEW")

    print("\nRAG EVALUATION COMPLETED")


if __name__ == "__main__":

    main()
