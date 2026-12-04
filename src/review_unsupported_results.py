
import csv
import statistics
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent

FILE_PATH = (
    ROOT / "experiments/day10_unsupported_results.csv"
)


# Manual review of the retrieved evidence
REVIEW_NOTES = {
    "UN-01": "No information about the capital of France",
    "UN-02": "No explanation of nuclear reactors",
    "UN-03": "No department Wi-Fi password",
    "UN-04": "No hostel room allocation information",
    "UN-05": "Required examination late fee unavailable"
}


with open(
    FILE_PATH,
    "r",
    encoding="utf-8-sig",
    newline=""
) as file:

    reader = csv.DictReader(file)

    rows = list(reader)


if len(rows) != 15:
    raise ValueError("Unexpected number of retrieved chunks")


for row in rows:

    test_id = row["test_id"]

    row["evidence_present"] = "no"

    row["review_note"] = REVIEW_NOTES[test_id]


with open(
    FILE_PATH,
    "w",
    encoding="utf-8-sig",
    newline=""
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=list(rows[0].keys())
    )

    writer.writeheader()
    writer.writerows(rows)


# One latency measurement per question
top_results = [
    row for row in rows
    if int(row["rank"]) == 1
]

average_latency = statistics.mean(
    float(row["retrieval_latency_ms"])
    for row in top_results
)


print("=" * 60)
print("UNSUPPORTED QUERY REVIEW SUMMARY")
print("=" * 60)

print("Questions reviewed:", len(top_results))
print("Chunks reviewed:", len(rows))

print(
    "Answer-bearing chunks:",
    sum(
        row["evidence_present"] == "yes"
        for row in rows
    )
)

print(
    "Non-answer-bearing chunks:",
    sum(
        row["evidence_present"] == "no"
        for row in rows
    )
)

print(
    "Average retrieval latency:",
    round(average_latency, 4),
    "ms"
)

print("\nTOP-1 SIMILARITY SCORES")

for row in top_results:

    print(
        row["test_id"],
        "| Similarity:",
        row["similarity"]
    )

print("\nReviewed results saved to:", FILE_PATH)

print("\nREVIEW COMPLETED")
