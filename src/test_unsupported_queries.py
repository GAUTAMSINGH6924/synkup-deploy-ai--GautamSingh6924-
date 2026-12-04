
import csv
from pathlib import Path

from vector_search import VectorSearch


ROOT = Path(__file__).resolve().parent.parent

OUTPUT_FILE = (
    ROOT / "experiments/day10_unsupported_results.csv"
)


TEST_QUERIES = [

    {
        "id": "UN-01",
        "category": "out_of_domain",
        "question": "What is the capital of France?"
    },

    {
        "id": "UN-02",
        "category": "out_of_domain",
        "question": "How does a nuclear reactor work?"
    },

    {
        "id": "UN-03",
        "category": "campus_potentially_unsupported",
        "question": "What is the Wi-Fi password of the MCA department?"
    },

    {
        "id": "UN-04",
        "category": "campus_potentially_unsupported",
        "question": "What is the hostel room allocation for MCA students?"
    },

    {
        "id": "UN-05",
        "category": "ingestion_blocked",
        "question": (
            "What is the examination form late fee "
            "for submission up to one week after "
            "the normal deadline?"
        )
    }
]


def main():

    engine = VectorSearch()

    records = []

    print("\n" + "=" * 65)
    print("UNSUPPORTED QUESTION RETRIEVAL TEST")
    print("=" * 65)

    for test in TEST_QUERIES:

        response = engine.search(
            test["question"],
            top_k=3
        )

        print("\n" + "=" * 65)

        print("Test ID:", test["id"])
        print("Category:", test["category"])
        print("Question:", test["question"])

        for result in response["results"]:

            print("\n" + "-" * 65)

            print("Rank:", result["rank"])
            print("Chunk ID:", result["chunk_id"])
            print("Document:", result["document"])
            print("Page:", result["page"])

            print(
                "Similarity:",
                round(result["similarity"], 6)
            )

            print("\nRetrieved text:")
            print(result["text"])

            records.append({

                "test_id": test["id"],

                "category": test["category"],

                "question": test["question"],

                "rank": result["rank"],

                "chunk_id": result["chunk_id"],

                "document": result["document"],

                "page": result["page"],

                "similarity": round(
                    result["similarity"], 6
                ),

                "retrieval_latency_ms": round(
                    response["retrieval_latency_ms"], 4
                ),

                "evidence_present": "pending_review"
            })

        print(
            "\nRetrieval latency:",
            round(response["retrieval_latency_ms"], 4),
            "ms"
        )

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
            fieldnames=list(records[0].keys())
        )

        writer.writeheader()
        writer.writerows(records)

    print("\n" + "=" * 65)
    print("TEST SUMMARY")
    print("=" * 65)

    print("Questions tested:", len(TEST_QUERIES))
    print("Total retrieved chunks:", len(records))

    print("Results saved to:", OUTPUT_FILE)

    print("\nUNSUPPORTED QUESTION TEST COMPLETED")


if __name__ == "__main__":
    main()
