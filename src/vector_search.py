
import json
import time
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer
from hybrid_retrieval import BM25Index, reciprocal_rank_fusion


ROOT = Path(__file__).resolve().parent.parent

LOCAL_INDEX = ROOT / "data" / "processed"
DEPLOYMENT_INDEX = ROOT / "data" / "deployment"

if all(
    (LOCAL_INDEX / filename).is_file()
    for filename in [
        "embeddings.npy",
        "embedding_metadata.json"
    ]
):
    INDEX_DIR = LOCAL_INDEX
else:
    INDEX_DIR = DEPLOYMENT_INDEX

EMBEDDINGS_FILE = INDEX_DIR / "embeddings.npy"
METADATA_FILE = INDEX_DIR / "embedding_metadata.json"
MODEL_NAME = "all-MiniLM-L6-v2"


class VectorSearch:

    def __init__(self):

        print("Loading document embeddings...")

        self.embeddings = np.load(
            EMBEDDINGS_FILE,
            allow_pickle=False
        )

        print("Loading document metadata...")

        with open(
            METADATA_FILE,
            "r",
            encoding="utf-8"
        ) as file:

            self.metadata = json.load(file)

        print("Loading embedding model...")

        self.model = SentenceTransformer(MODEL_NAME)

        self.validate_data()
        self.bm25 = BM25Index(self.metadata)

        print(
            f"Vector search ready: "
            f"{len(self.metadata)} chunks"
        )


    def validate_data(self):

        if not self.metadata:
            raise ValueError("No document chunks available")

        expected_shape = (
            len(self.metadata),
            self.model.get_embedding_dimension()
        )

        if self.embeddings.shape != expected_shape:
            raise ValueError("Embedding shape mismatch")

        if not np.isfinite(self.embeddings).all():
            raise ValueError("Invalid embedding values")

        norms = np.linalg.norm(
            self.embeddings,
            axis=1
        )

        if not np.allclose(
            norms,
            1.0,
            atol=1e-5,
            rtol=0
        ):
            raise ValueError("Embeddings are not normalized")

        chunk_ids = set()

        for index, record in enumerate(self.metadata):

            if record["vector_index"] != index:
                raise ValueError("Metadata alignment error")

            if record["chunk_id"] in chunk_ids:
                raise ValueError("Duplicate chunk ID")

            chunk_ids.add(record["chunk_id"])

            if not record["text"].strip():
                raise ValueError("Empty chunk text")

            if not record["document"].strip():
                raise ValueError("Missing document name")

            if record["page"] < 1:
                raise ValueError("Invalid page number")


    def search(self, query, top_k=3, retrieval_mode="dense"):

        query = query.strip()

        if not query:
            raise ValueError("Query cannot be empty")

        if not isinstance(top_k, int):
            raise ValueError("Top-K must be an integer")

        if not 1 <= top_k <= len(self.metadata):
            raise ValueError("Invalid Top-K value")
        if retrieval_mode not in {"dense", "hybrid"}:
            raise ValueError("Retrieval mode must be dense or hybrid")

        # Validate query token count
        token_count = len(
            self.model.tokenizer(
                query,
                add_special_tokens=True,
                truncation=False
            )["input_ids"]
        )

        if token_count > self.model.max_seq_length:
            raise ValueError(
                "Query exceeds embedding model token limit"
            )

        start_time = time.perf_counter()

        # Generate normalized query embedding
        query_embedding = self.model.encode(
            query,
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        # Calculate cosine similarity
        similarities = self.embeddings @ query_embedding

        if not np.isfinite(similarities).all():
            raise ValueError("Invalid similarity scores")

        # Rank and select top K results
        dense_indices = np.argsort(-similarities, kind="stable")
        if retrieval_mode == "hybrid":
            lexical = self.bm25.search(query, top_k=len(self.metadata))
            lexical_indices = [index for index, _ in lexical]
            top_indices, fusion_scores = reciprocal_rank_fusion(
                dense_indices[:len(self.metadata)],
                lexical_indices,
                top_k
            )
        else:
            top_indices = dense_indices[:top_k]
            fusion_scores = {}

        results = []
        candidate_indices = []
        for index in top_indices:
            index = int(index)
            record = self.metadata[index]
            text = record["text"]
            alphanumeric = sum(
                character.isalnum()
                for character in text
            )
            if alphanumeric < 5:
                continue
            candidate_indices.append(index)

        for rank, index in enumerate(
            candidate_indices,
            start=1
        ):

            index = int(index)
            record = self.metadata[index]

            results.append({
                "rank": rank,
                "vector_index": index,
                "chunk_id": record["chunk_id"],
                "document": record["document"],
                "page": record["page"],
                "similarity": float(similarities[index]),
                "retrieval_mode": retrieval_mode,
                "rrf_score": (
                    float(fusion_scores[index])
                    if index in fusion_scores else None
                ),
                "token_count": record["token_count"],
                "text": record["text"]
            })

        latency_ms = (
            time.perf_counter() - start_time
        ) * 1000

        return {
            "query": query,
            "top_k": top_k,
            "query_token_count": token_count,
            "retrieval_latency_ms": latency_ms,
            "results": results
        }


if __name__ == "__main__":

    search_engine = VectorSearch()

    query = (
        "What is the MCA third semester "
        "evening tuition fee?"
    )

    response = search_engine.search(
        query,
        top_k=3
    )

    print("\n" + "=" * 60)
    print("REUSABLE VECTOR SEARCH TEST")
    print("=" * 60)

    print("Query:", response["query"])
    print("Top-K:", response["top_k"])

    for result in response["results"]:

        print("\nRank:", result["rank"])
        print("Chunk ID:", result["chunk_id"])
        print("Document:", result["document"])
        print("Page:", result["page"])
        print(
            "Similarity:",
            round(result["similarity"], 6)
        )

    print(
        "\nRetrieval latency:",
        round(response["retrieval_latency_ms"], 4),
        "ms"
    )

    print("\nREUSABLE VECTOR SEARCH COMPLETED")
