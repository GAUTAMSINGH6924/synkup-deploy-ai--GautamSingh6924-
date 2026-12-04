
import time

from vector_search import VectorSearch
from context_builder import ContextBuilder
from prompt_builder import PromptBuilder
from groq_client import GroqClient
from citation_validator import CitationValidator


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


    def ask(self, question, top_k=3):

        question = question.strip()

        if not question:
            raise ValueError("Question cannot be empty")

        start_time = time.perf_counter()

        # Step 1: Retrieve document chunks.

        retrieval_response = self.search_engine.search(
            question,
            top_k=top_k
        )

        # Step 2: Construct document context.

        context_response = self.context_builder.build(
            retrieval_response
        )

        # Step 3: Construct LLM messages.

        prompt_response = self.prompt_builder.build(
            context_response
        )

        # Step 4: Generate raw LLM response.

        llm_response = self.llm.generate(
            prompt_response["messages"],
            temperature=0
        )

        # Step 5: Validate generated response.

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

        # Step 6: Return structured results.

        return {
            "question": question,

            "answer": validation["answer"],

            "raw_answer": validation["raw_answer"],

            "status": validation["status"],

            "validation_passed": (
                validation["validation_passed"]
            ),

            "validation_reason": (
                validation["validation_reason"]
            ),

            "citation_ids": validation["citation_ids"],

            "citation_count": validation["citation_count"],

            "cited_sources": validation["cited_sources"],

            "unresolved_citations": (
                validation["unresolved_citations"]
            ),

            "model": llm_response["model"],

            "top_k": top_k,

            "sources": context_response["sources"],

            "source_count": (
                context_response["source_count"]
            ),

            "context_characters": (
                context_response["context_characters"]
            ),

            "retrieved_chunk_tokens": (
                context_response["retrieved_chunk_tokens"]
            ),

            "prompt_characters": (
                prompt_response["total_prompt_characters"]
            ),

            "prompt_tokens": llm_response["prompt_tokens"],

            "completion_tokens": (
                llm_response["completion_tokens"]
            ),

            "total_tokens": llm_response["total_tokens"],

            "retrieval_latency_ms": (
                retrieval_response["retrieval_latency_ms"]
            ),

            "generation_latency_ms": (
                llm_response["latency_ms"]
            ),

            "validation_latency_ms": validation_latency_ms,

            "total_latency_ms": total_latency_ms,

            "finish_reason": llm_response["finish_reason"]
        }


if __name__ == "__main__":

    pipeline = RAGPipeline()

    question = (
        "What is the MCA third semester evening tuition fee?"
    )

    result = pipeline.ask(
        question,
        top_k=3
    )

    print("\n" + "=" * 60)
    print("VALIDATED RAG PIPELINE TEST")
    print("=" * 60)

    print("\nQuestion:")
    print(result["question"])

    print("\nRaw LLM Answer:")
    print(result["raw_answer"])

    print("\nFinal Displayed Answer:")
    print(result["answer"])

    print("\nVALIDATION SUMMARY")
    print("-" * 60)

    print("Response status:", result["status"])

    print(
        "Validation passed:",
        result["validation_passed"]
    )

    print(
        "Validation reason:",
        result["validation_reason"]
    )

    print("Citation IDs:", result["citation_ids"])

    print("Citation count:", result["citation_count"])

    print(
        "Unresolved citations:",
        result["unresolved_citations"]
    )

    print("\nCITED SOURCES")
    print("-" * 60)

    if not result["cited_sources"]:

        print("No cited sources")

    for source in result["cited_sources"]:

        print("\nSource ID:", source["source_id"])
        print("Chunk ID:", source["chunk_id"])
        print("Document:", source["document"])
        print("Page:", source["page"])

        print(
            "Similarity:",
            round(source["similarity"], 6)
        )

    print("\n" + "=" * 60)
    print("PERFORMANCE SUMMARY")
    print("=" * 60)

    print("Model:", result["model"])

    print("Top-K:", result["top_k"])

    print("Retrieved sources:", result["source_count"])

    print("Cited sources:", len(result["cited_sources"]))

    print("Context characters:", result["context_characters"])

    print(
        "Retrieved chunk tokens:",
        result["retrieved_chunk_tokens"]
    )

    print("Prompt characters:", result["prompt_characters"])

    print("Prompt tokens:", result["prompt_tokens"])

    print("Completion tokens:", result["completion_tokens"])

    print("Total tokens:", result["total_tokens"])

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
        "Validation latency:",
        round(result["validation_latency_ms"], 4),
        "ms"
    )

    print(
        "Total pipeline latency:",
        round(result["total_latency_ms"], 4),
        "ms"
    )

    print("Finish reason:", result["finish_reason"])

    print("\nVALIDATED RAG PIPELINE TEST COMPLETED")
