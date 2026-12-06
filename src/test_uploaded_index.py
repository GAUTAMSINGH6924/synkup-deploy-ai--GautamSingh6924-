
from pathlib import Path

import numpy as np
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

    result = index.build(
        file_bytes=PDF_FILE.read_bytes(),
        filename=PDF_FILE.name
    )

    print("\n" + "=" * 60)
    print("UPLOADED DOCUMENT INDEX TEST")
    print("=" * 60)

    for key, value in result.items():
        print(f"{key}: {value}")

    print("\nEMBEDDING VALIDATION")
    print("-" * 60)

    print("Shape:", index.embeddings.shape)
    print("Data type:", index.embeddings.dtype)
    print("Metadata records:", len(index.metadata))

    norms = np.linalg.norm(
        index.embeddings,
        axis=1
    )

    print("Minimum norm:", norms.min())
    print("Maximum norm:", norms.max())

    assert index.embeddings.shape == (3, 384)

    print("Embedding shape: PASSED")

    assert index.embeddings.dtype == np.float32

    print("Data type: PASSED")

    assert np.isfinite(index.embeddings).all()

    print("Finite values: PASSED")

    assert np.allclose(
        norms,
        1.0,
        atol=1e-5,
        rtol=0
    )

    print("Normalization: PASSED")

    assert len(index.metadata) == 3

    print("Metadata alignment: PASSED")

    print("\nVECTOR METADATA")
    print("-" * 60)

    for record in index.metadata:

        print(
            "Index:", record["vector_index"],
            "| Chunk:", record["chunk_id"],
            "| Page:", record["page"],
            "| Tokens:", record["token_count"]
        )

    print("\nAPI calls: 0")
    print("UPLOADED DOCUMENT INDEX TEST PASSED")


if __name__ == "__main__":
    main()
