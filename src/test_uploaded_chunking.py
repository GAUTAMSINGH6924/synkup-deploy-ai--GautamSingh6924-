
from pathlib import Path
from sentence_transformers import SentenceTransformer

from uploaded_pdf import UploadedPDFProcessor
from uploaded_chunking import UploadedDocumentChunker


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

    processor = UploadedPDFProcessor()

    extraction = processor.extract(
        file_bytes=PDF_FILE.read_bytes(),
        filename=PDF_FILE.name
    )

    chunker = UploadedDocumentChunker(
        tokenizer=model.tokenizer,
        chunk_size=240,
        overlap=40,
        max_tokens=model.max_seq_length
    )

    result = chunker.chunk(extraction)

    chunks = result["chunks"]

    token_counts = [
        chunk["token_count"]
        for chunk in chunks
    ]

    print("\n" + "=" * 60)
    print("UPLOADED DOCUMENT CHUNKING TEST")
    print("=" * 60)

    print("Document:", result["document"])
    print("Total chunks:", result["total_chunks"])
    print("Skipped pages:", result["skipped_pages"])
    print("Discarded chunks:", result["discarded_chunks"])
    print("Chunk size:", result["chunk_size"])
    print("Overlap:", result["overlap"])

    print("\nTOKEN STATISTICS")
    print("-" * 60)

    print("Minimum tokens:", min(token_counts))
    print("Maximum tokens:", max(token_counts))
    print(
        "Average tokens:",
        round(sum(token_counts) / len(token_counts), 2)
    )

    print("\nCHUNK DETAILS")
    print("-" * 60)

    for chunk in chunks:

        print(
            chunk["chunk_id"],
            "| Page:", chunk["page"],
            "| Tokens:", chunk["token_count"],
            "| Characters:", chunk["character_count"]
        )

    print("\nVALIDATION")
    print("-" * 60)

    assert len({
        chunk["chunk_id"]
        for chunk in chunks
    }) == len(chunks)

    print("Unique chunk IDs: PASSED")

    assert all(
        chunk["token_count"] <= model.max_seq_length
        for chunk in chunks
    )

    print("Token limits: PASSED")

    assert all(
        any(char.isalnum() for char in chunk["text"])
        for chunk in chunks
    )

    print("Punctuation-only chunk rejection: PASSED")

    assert all(
        1 <= chunk["page"] <= extraction["total_pages"]
        for chunk in chunks
    )

    print("Page metadata: PASSED")

    combined_text = "\n".join(
        chunk["text"] for chunk in chunks
    )

    for keyword in ["94,215", "29,820"]:

        assert keyword in combined_text

        print(f"Keyword {keyword}: FOUND")

    print("\nAPI calls: 0")
    print("UPLOADED DOCUMENT CHUNKING TEST PASSED")


if __name__ == "__main__":
    main()
