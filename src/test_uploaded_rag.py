
from pathlib import Path

from rag_pipeline import RAGPipeline


ROOT = Path(__file__).resolve().parent.parent

PDF_FILE = (
    ROOT
    / "data"
    / "private"
    / "Ongoing Fee Notice 2026-27.pdf"
)


def display_result(result):

    print("\n" + "=" * 60)

    print("Question:", result["question"])
    print("Document mode:", result["document_mode"])
    print("\nAnswer:", result["answer"])

    print("\nStatus:", result["status"])
    print("Validation passed:", result["validation_passed"])
    print("Requested Top-K:", result["requested_top_k"])
    print("Effective Top-K:", result["top_k"])
    print("Citation count:", result["citation_count"])

    print("\nCITED SOURCES")

    for source in result["cited_sources"]:

        print(
            source["source_id"],
            "| Document:", source["document"],
            "| Page:", source["page"],
            "| Chunk:", source["chunk_id"]
        )

    print("\nPERFORMANCE")

    print(
        "Retrieval latency:",
        round(result["retrieval_latency_ms"], 4),
        "ms"
    )

    print(
        "Generation latency:",
        round(result["generation_latency_ms"], 4),
        "ms"
    )

    print(
        "Total latency:",
        round(result["total_latency_ms"], 4),
        "ms"
    )

    print("Total tokens:", result["total_tokens"])


def main():

    pipeline = RAGPipeline()

    original_chunk_count = len(
        pipeline.search_engine.metadata
    )

    uploaded_index = pipeline.create_uploaded_index(
        file_bytes=PDF_FILE.read_bytes(),
        filename=PDF_FILE.name
    )

    print("\nUPLOADED INDEX CREATED")

    print(
        "Uploaded chunks:",
        len(uploaded_index.metadata)
    )

    print(
        "University chunks:",
        original_chunk_count
    )

    test_cases = [
        {
            "question": (
                "What is the MCA third semester "
                "evening tuition fee?"
            ),
            "expected": "94215",
            "top_k": 3
        },
        {
            "question": (
                "What is the MCA third semester "
                "morning tuition fee?"
            ),
            "expected": "29820",
            "top_k": 5
        }
    ]

    for test in test_cases:

        result = pipeline.ask(
            question=test["question"],
            top_k=test["top_k"],
            uploaded_index=uploaded_index
        )

        display_result(result)

        normalized_answer = (
            result["answer"]
            .replace(",", "")
            .replace(" ", "")
        )

        assert test["expected"] in normalized_answer

        assert result["validation_passed"]

        assert result["citation_count"] > 0

        assert result["document_mode"] == "uploaded_pdf"

        assert all(
            source["document"] == PDF_FILE.name
            for source in result["sources"]
        )

        assert all(
            source["chunk_id"].startswith("UPLOAD-")
            for source in result["sources"]
        )

        assert all(
            source["page"] == 1
            for source in result["cited_sources"]
        )

        print("\nANSWER AND CITATION TEST PASSED")

    # Test information outside the uploaded document

    unsupported_result = pipeline.ask(
        question=(
            "What is the duration of MCA summer training "
            "after the second semester?"
        ),
        top_k=3,
        uploaded_index=uploaded_index
    )

    display_result(unsupported_result)

    assert unsupported_result["status"] == "abstained"

    assert unsupported_result["citation_count"] == 0

    print("\nUPLOADED DOCUMENT ABSTENTION TEST PASSED")

    # Test the original university document collection

    university_result = pipeline.ask(
        question=(
            "What is the duration of MCA summer training "
            "after the second semester?"
        ),
        top_k=3
    )

    display_result(university_result)

    assert (
        university_result["document_mode"]
        == "university_documents"
    )

    assert university_result["validation_passed"]

    assert university_result["citation_count"] > 0

    assert "4" in university_result["answer"]
    assert "6" in university_result["answer"]

    assert all(
        not source["chunk_id"].startswith("UPLOAD-")
        for source in university_result["sources"]
    )

    assert len(
        pipeline.search_engine.metadata
    ) == original_chunk_count

    print("\nUNIVERSITY INDEX REGRESSION TEST PASSED")

    print("\n" + "=" * 60)
    print("FINAL SUMMARY")
    print("=" * 60)

    print("Uploaded PDF answer tests: 2 PASSED")
    print("Uploaded PDF abstention test: PASSED")
    print("University regression test: PASSED")
    print("Document collection isolation: PASSED")
    print("Original university index: UNCHANGED")
    print("Groq API calls: 4")

    print("\nUPLOADED RAG INTEGRATION TEST PASSED")


if __name__ == "__main__":
    main()
