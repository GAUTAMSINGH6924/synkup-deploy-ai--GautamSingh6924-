import time
import uuid

from vector_search import VectorSearch
from context_builder import ContextBuilder
from prompt_builder import PromptBuilder
from groq_client import GroqClient
from citation_validator import CitationValidator
from uploaded_document_index import UploadedDocumentIndex


class RAGPipeline:

    def __init__(self):

        print("Initializing RAG pipeline...")

        self.search_engine = VectorSearch()
        self.context_builder = ContextBuilder()
        self.prompt_builder = PromptBuilder()
        self.llm = GroqClient()
        self.validator = CitationValidator()

        print("Citation validator initialized")
        print("RAG pipeline ready")


    def create_uploaded_index(self, file_bytes, filename):

        uploaded_index = UploadedDocumentIndex(
            model=self.search_engine.model
        )

        uploaded_index.build(
            file_bytes=file_bytes,
            filename=filename
        )

        return uploaded_index


    def ask(self, question, top_k=3, uploaded_index=None, retrieval_mode="dense"):

        question = question.strip()

        if not question:
            raise ValueError("Question cannot be empty.")

        start_time = time.perf_counter()

        # Select the document collection

        if uploaded_index is not None:

            if not isinstance(
                uploaded_index,
                UploadedDocumentIndex
            ):
                raise ValueError("Invalid uploaded document index.")

            search_engine = uploaded_index
            document_mode = "uploaded_pdf"

        else:

            search_engine = self.search_engine
            document_mode = "university_documents"

        # Retrieve relevant chunks

        retrieval_response = search_engine.search(
            question,
            top_k=top_k,
            retrieval_mode=retrieval_mode
        )

        # Build document context

        context_response = self.context_builder.build(
            retrieval_response
        )

        # Build LLM prompt

        prompt_response = self.prompt_builder.build(
            context_response
        )

        # Generate answer

        llm_response = self.llm.generate(
            prompt_response["messages"],
            temperature=0
        )

        # Validate citations

        validation_start = time.perf_counter()

        validation = self.validator.validate(
            answer=llm_response["answer"],
            sources=context_response["sources"],
            finish_reason=llm_response["finish_reason"]
        )

        validation_latency_ms = (
            time.perf_counter() - validation_start
        ) * 1000

        total_latency_ms = (
            time.perf_counter() - start_time
        ) * 1000

        return {
            "response_id": uuid.uuid4().hex[:12],
            "question": question,
            "answer": validation["answer"],
            "raw_answer": validation["raw_answer"],

            "status": validation["status"],
            "validation_passed": validation["validation_passed"],
            "validation_reason": validation["validation_reason"],

            "citation_ids": validation["citation_ids"],
            "citation_count": validation["citation_count"],
            "cited_sources": validation["cited_sources"],
            "unresolved_citations": validation["unresolved_citations"],

            "document_mode": document_mode,
            "model": llm_response["model"],

            "top_k": retrieval_response["top_k"],
            "requested_top_k": top_k,
            "retrieval_mode": retrieval_mode,

            "sources": context_response["sources"],
            "source_count": context_response["source_count"],

            "context_characters": context_response["context_characters"],
            "retrieved_chunk_tokens": context_response["retrieved_chunk_tokens"],

            "prompt_characters": prompt_response["total_prompt_characters"],

            "prompt_tokens": llm_response["prompt_tokens"],
            "completion_tokens": llm_response["completion_tokens"],
            "total_tokens": llm_response["total_tokens"],

            "retrieval_latency_ms": retrieval_response["retrieval_latency_ms"],
            "generation_latency_ms": llm_response["latency_ms"],
            "validation_latency_ms": validation_latency_ms,
            "total_latency_ms": total_latency_ms,

            "finish_reason": llm_response["finish_reason"]
        }