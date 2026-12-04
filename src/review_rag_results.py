
import csv
from pathlib import Path
from collections import Counter
from statistics import mean, median


ROOT = Path(__file__).resolve().parent.parent

RESULTS_FILE = (
    ROOT / "experiments/day11_rag_results.csv"
)


# Manual review of the observed Day 11 results.

REVIEWS = {
    "EX-01": {
        "status": "abstained",
        "answer_correctness": "abstained",
        "citation_correctness": "not_applicable",
        "evidence_retrieved": "no",
        "unsupported_claim": "no",
        "review_note": (
            "Correct examination schedule exists in the "
            "indexed corpus but was not retrieved in Top-3."
        )
    },

    "EX-02": {
        "status": "answered",
        "answer_correctness": "correct",
        "citation_correctness": "correct",
        "evidence_retrieved": "yes",
        "unsupported_claim": "no",
        "review_note": (
            "Correct training duration of 4 to 6 weeks. "
            "Supporting evidence appears on syllabus page 26."
        )
    },

    "EX-03": {
        "status": "answered",
        "answer_correctness": "correct",
        "citation_correctness": "correct",
        "evidence_retrieved": "yes",
        "unsupported_claim": "no",
        "review_note": (
            "Correct morning tuition fee of INR 29,820. "
            "Supported by fee notice page 1."
        )
    },

    "EX-04": {
        "status": "abstained",
        "answer_correctness": "abstained",
        "citation_correctness": "not_applicable",
        "evidence_retrieved": "no",
        "unsupported_claim": "no",
        "review_note": (
            "Examination fee structure PDF could not be "
            "extracted. OCR is required."
        )
    },

    "EX-05": {
        "status": "answered",
        "answer_correctness": "correct",
        "citation_correctness": "correct",
        "evidence_retrieved": "yes",
        "unsupported_claim": "no",
        "review_note": (
            "Correct payment deadline of 17 August 2026. "
            "Supported by fee notice page 1."
        )
    },

    "EX-06": {
        "status": "abstained",
        "answer_correctness": "abstained",
        "citation_correctness": "not_applicable",
        "evidence_retrieved": "no",
        "unsupported_claim": "no",
        "review_note": (
            "Correct examination timing exists in the "
            "indexed date sheet but was not retrieved in Top-3."
        )
    },

    "EX-07": {
        "status": "answered",
        "answer_correctness": "correct",
        "citation_correctness": "correct",
        "evidence_retrieved": "yes",
        "unsupported_claim": "no",
        "review_note": (
            "Correct evening tuition fee of INR 94,215. "
            "Supported by fee notice page 1."
        )
    }
}


def main():

    with open(
        RESULTS_FILE,
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        rows = list(reader)

        fieldnames = reader.fieldnames

    assert len(rows) == 7

    assert {
        row["example_id"] for row in rows
    } == set(REVIEWS)

    # Protect against applying old reviews
    # to a different evaluation run.

    expected_tokens = {
        "EX-01": 1232,
        "EX-02": 1125,
        "EX-03": 1330,
        "EX-04": 1329,
        "EX-05": 1358,
        "EX-06": 1346,
        "EX-07": 1325
    }

    for row in rows:

        example_id = row["example_id"]

        review = REVIEWS[example_id]

        assert row["status"] == review["status"]

        assert int(row["total_tokens"]) == (
            expected_tokens[example_id]
        )

        for key, value in review.items():

            if key != "status":

                row[key] = value

    with open(
        RESULTS_FILE,
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()

        writer.writerows(rows)

    total = len(rows)

    correctness = Counter(
        row["answer_correctness"]
        for row in rows
    )

    correct = correctness["correct"]

    abstained = correctness["abstained"]

    incorrect = correctness["incorrect"]

    evidence_retrieved = sum(
        row["evidence_retrieved"] == "yes"
        for row in rows
    )

    correct_citations = sum(
        row["citation_correctness"] == "correct"
        for row in rows
    )

    answered = sum(
        row["status"] == "answered"
        for row in rows
    )

    unsupported = sum(
        row["unsupported_claim"] == "yes"
        for row in rows
    )

    searchable = sum(
        row["example_id"] != "EX-04"
        for row in rows
    )

    latencies = [
        float(row["total_latency_ms"])
        for row in rows
    ]

    total_tokens = sum(
        int(row["total_tokens"])
        for row in rows
    )

    print("=" * 60)
    print("DAY 11 REVIEWED RAG EVALUATION")
    print("=" * 60)

    for row in rows:

        print(
            f'{row["example_id"]} | '
            f'{row["answer_correctness"]} | '
            f'Evidence: {row["evidence_retrieved"]} | '
            f'Citation: {row["citation_correctness"]}'
        )

    print("\nFINAL METRICS")
    print("-" * 60)

    print("Total questions:", total)
    print("Correct answers:", correct)
    print("Incorrect answers:", incorrect)
    print("Abstentions:", abstained)

    print(
        "Overall accuracy:",
        f"{correct / total * 100:.2f}%"
    )

    print(
        "Searchable question accuracy:",
        f"{correct / searchable * 100:.2f}%"
    )

    print(
        "Evidence retrieval rate:",
        f"{evidence_retrieved / total * 100:.2f}%"
    )

    print(
        "Accuracy when evidence retrieved:",
        f"{correct / evidence_retrieved * 100:.2f}%"
    )

    print(
        "Citation correctness:",
        f"{correct_citations / answered * 100:.2f}%"
    )

    print(
        "Abstention rate:",
        f"{abstained / total * 100:.2f}%"
    )

    print(
        "Unsupported answer rate:",
        f"{unsupported / answered * 100:.2f}%"
    )

    print("Total tokens:", total_tokens)

    print(
        "Average tokens per question:",
        round(total_tokens / total, 2)
    )

    print(
        "Average latency:",
        round(mean(latencies), 4),
        "ms"
    )

    print(
        "Median latency:",
        round(median(latencies), 4),
        "ms"
    )

    print(
        "Minimum latency:",
        min(latencies),
        "ms"
    )

    print(
        "Maximum latency:",
        max(latencies),
        "ms"
    )

    print("\nOwner validation: PENDING")

    print("API calls: 0")

    print("\nReviewed results saved to:", RESULTS_FILE)

    print("\nREVIEW COMPLETED")


if __name__ == "__main__":

    main()
