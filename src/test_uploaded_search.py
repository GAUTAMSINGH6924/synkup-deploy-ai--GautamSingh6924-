
from pathlib import Path
from sentence_transformers import SentenceTransformer

from uploaded_document_index import UploadedDocumentIndex


ROOT = Path(__file__).resolve().parent.parent

PDF_FILE = (
    ROOT
    / "data"
    / "private"
    / "Ongoing Fee Notice 2026-27.pdf"
)

MODEL_NAME = "all-MiniLM-L6-v2"


def main():

    print("Loading embedding model...")

    model = SentenceTransformer(MODEL_NAME)

    index = UploadedDocumentIndex(model)

    index.build(
        file_bytes=PDF_FILE.read_bytes(),
        filename=PDF_FILE.name
    )

    test_cases = [
        {
            "question": (
                "What is the MCA third semester "
                "evening tuition fee?"
            ),
            "expected": "94,215"
        },
        {
            "question": (
                "What is the MCA third semester "
                "morning tuition fee?"
            ),
            "expected": "29,820"
        },
        {
            "question": (
                "What is the last date to deposit "
                "the MCA tuition fee?"
            ),
            "expected": "17"
        }
    ]

    passed = 0
    latencies = []

    print("\n" + "=" * 60)
    print("UPLOADED DOCUMENT SEARCH TEST")
    print("=" * 60)

    for test in test_cases:

        response = index.search(
            query=test["question"],
            top_k=3
        )

        results = response["results"]

        latencies.append(
            response["retrieval_latency_ms"]
        )

        print("\nQuestion:", test["question"])

        print(
            "Retrieval latency:",
            round(response["retrieval_latency_ms"], 4),
            "ms"
        )

        for result in results:

            print(
                "Rank:", result["rank"],
                "| Chunk:", result["chunk_id"],
                "| Page:", result["page"],
                "| Similarity:",
                round(result["similarity"], 6)
            )

        top_result = results[0]

        print("\nTOP RESULT TEXT")
        print("-" * 60)
        print(top_result["text"])

        found = any(
            test["expected"] in result["text"]
            for result in results
        )

        print(
            "\nExpected keyword:",
            test["expected"]
        )

        print(
            "Retrieval:",
            "PASSED" if found else "FAILED"
        )

        if found:
            passed += 1

        assert all(
            result["document"] == PDF_FILE.name
            for result in results
        )

        assert all(
            results[i]["similarity"]
            >= results[i + 1]["similarity"]
            for i in range(len(results) - 1)
        )

    print("\n" + "=" * 60)
    print("EDGE CASE TESTS")
    print("=" * 60)

    response = index.search(
        "What is the tuition fee?",
        top_k=10
    )

    assert len(response["results"]) == 3
    assert response["top_k"] == 3

    print("Top-K larger than index: PASSED")

    try:

        index.search("")

    except ValueError:

        print("Empty query rejection: PASSED")

    else:

        raise AssertionError(
            "Empty query was not rejected."
        )

    try:

        index.search("Tuition fee", top_k=0)

    except ValueError:

        print("Invalid Top-K rejection: PASSED")

    else:

        raise AssertionError(
            "Invalid Top-K was not rejected."
        )

    print("\n" + "=" * 60)
    print("FINAL SUMMARY")
    print("=" * 60)

    print("Questions tested:", len(test_cases))
    print("Keyword retrieval passed:", passed)

    print(
        "Keyword retrieval rate:",
        round(passed / len(test_cases) * 100, 2),
        "%"
    )

    print(
        "Average retrieval latency:",
        round(sum(latencies) / len(latencies), 4),
        "ms"
    )

    print("API calls: 0")

    assert passed == len(test_cases)

    print("\nUPLOADED DOCUMENT SEARCH TEST PASSED")


if __name__ == "__main__":
    main()
