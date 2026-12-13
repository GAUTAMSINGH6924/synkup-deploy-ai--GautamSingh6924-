
import time
import numpy as np
from hybrid_retrieval import BM25Index, reciprocal_rank_fusion

from uploaded_pdf import UploadedPDFProcessor
from uploaded_chunking import UploadedDocumentChunker


class UploadedDocumentIndex:

    def __init__(self, model):

        self.model = model
        self.embeddings = None
        self.metadata = []
        self.document_info = None

        self.processor = UploadedPDFProcessor()

        self.chunker = UploadedDocumentChunker(
            tokenizer=model.tokenizer,
            chunk_size=240,
            overlap=40,
            max_tokens=model.max_seq_length
        )


    def build(self, file_bytes, filename):

        start_time = time.perf_counter()

        extraction = self.processor.extract(
            file_bytes=file_bytes,
            filename=filename
        )

        chunk_result = self.chunker.chunk(extraction)

        chunks = chunk_result["chunks"]

        texts = [
            chunk["text"]
            for chunk in chunks
        ]

        embedding_start = time.perf_counter()

        embeddings = self.model.encode(
            texts,
            batch_size=16,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        embedding_latency_ms = (
            time.perf_counter() - embedding_start
        ) * 1000

        embeddings = np.asarray(
            embeddings,
            dtype=np.float32
        )

        metadata = []

        for index, chunk in enumerate(chunks):

            metadata.append({
                "vector_index": index,
                "chunk_id": chunk["chunk_id"],
                "document": chunk["document"],
                "page": chunk["page"],
                "chunk_number": chunk["chunk_number"],
                "token_count": chunk["token_count"],
                "text": chunk["text"]
            })

        self.validate_index(embeddings, metadata)
        self.bm25 = BM25Index(metadata)

        self.embeddings = embeddings
        self.metadata = metadata

        total_latency_ms = (
            time.perf_counter() - start_time
        ) * 1000

        self.document_info = {
            "document": extraction["document"],
            "file_size_bytes": extraction["file_size_bytes"],
            "total_pages": extraction["total_pages"],
            "extracted_pages": extraction["extracted_pages"],
            "skipped_pages": chunk_result["skipped_pages"],
            "ocr_attempted": extraction["ocr_attempted"],
            "ocr_succeeded": extraction["ocr_succeeded"],
            "ocr_elapsed_seconds": extraction["ocr_elapsed_seconds"],
            "ocr_time_limit_seconds": extraction["ocr_time_limit_seconds"],
            "ocr_time_limit_reached": extraction["ocr_time_limit_reached"],
            "discarded_chunks": chunk_result["discarded_chunks"],
            "total_chunks": len(metadata),
            "embedding_dimension": embeddings.shape[1],
            "embedding_shape": embeddings.shape,
            "embedding_memory_bytes": embeddings.nbytes,
            "embedding_latency_ms": embedding_latency_ms,
            "total_indexing_latency_ms": total_latency_ms
        }

        return self.document_info


    def validate_index(self, embeddings, metadata):

        if not metadata:
            raise ValueError("No document chunks available.")

        expected_shape = (
            len(metadata),
            self.model.get_embedding_dimension()
        )

        if embeddings.shape != expected_shape:
            raise ValueError("Embedding shape mismatch.")

        if not np.isfinite(embeddings).all():
            raise ValueError("Invalid embedding values.")

        norms = np.linalg.norm(
            embeddings,
            axis=1
        )

        if not np.allclose(
            norms,
            1.0,
            atol=1e-5,
            rtol=0
        ):
            raise ValueError("Embeddings are not normalized.")

        chunk_ids = set()

        for index, record in enumerate(metadata):

            if record["vector_index"] != index:
                raise ValueError("Metadata alignment error.")

            if record["chunk_id"] in chunk_ids:
                raise ValueError("Duplicate chunk ID.")

            if not record["text"].strip():
                raise ValueError("Empty chunk text.")

            if record["page"] < 1:
                raise ValueError("Invalid page number.")

            if record["token_count"] > self.model.max_seq_length:
                raise ValueError("Chunk exceeds token limit.")

            chunk_ids.add(record["chunk_id"])
        
    def search(self, query, top_k=3, retrieval_mode="dense"):

        if self.embeddings is None or not self.metadata:
            raise ValueError(
                "Upload and process a PDF before searching."
            )

        query = query.strip()

        if not query:
            raise ValueError("Query cannot be empty.")

        if not isinstance(top_k, int) or top_k < 1:
            raise ValueError("Invalid Top-K value.")
        if retrieval_mode not in {"dense", "hybrid"}:
            raise ValueError("Retrieval mode must be dense or hybrid.")

        token_count = len(
            self.model.tokenizer(
                query,
                add_special_tokens=True,
                truncation=False,
                verbose=False
            )["input_ids"]
        )

        if token_count > self.model.max_seq_length:
            raise ValueError(
                "Query exceeds the embedding model token limit."
            )

        effective_top_k = min(
            top_k,
            len(self.metadata)
        )

        start_time = time.perf_counter()

        query_embedding = self.model.encode(
            query,
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        similarities = self.embeddings @ query_embedding

        if not np.isfinite(similarities).all():
            raise ValueError("Invalid similarity scores.")

        dense_indices = np.argsort(-similarities, kind="stable")
        if retrieval_mode == "hybrid":
            lexical = self.bm25.search(query, top_k=len(self.metadata))
            lexical_indices = [index for index, _ in lexical]
            top_indices, fusion_scores = reciprocal_rank_fusion(
                dense_indices[:len(self.metadata)],
                lexical_indices,
                effective_top_k
            )
        else:
            top_indices = dense_indices[:effective_top_k]
            fusion_scores = {}

        results = []

        for rank, index in enumerate(
            top_indices,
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
            "top_k": effective_top_k,
            "requested_top_k": top_k,
            "query_token_count": token_count,
            "retrieval_latency_ms": latency_ms,
            "results": results
        }
