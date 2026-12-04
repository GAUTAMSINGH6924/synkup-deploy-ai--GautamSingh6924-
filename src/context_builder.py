
import json

from vector_search import VectorSearch


class ContextBuilder:

    def build(self, retrieval_response):

        results = retrieval_response["results"]

        context_blocks = []

        sources = []

        for index, result in enumerate(results, start=1):

            source_id = f"S{index}"

            text = result["text"].strip()

            if not text:
                continue

            source = {
                "source_id": source_id,
                "chunk_id": result["chunk_id"],
                "document": result["document"],
                "page": result["page"],
                "similarity": result["similarity"],
                "token_count": result["token_count"]
            }

            sources.append(source)

            context_block = {
                "source_id": source_id,
                "document": result["document"],
                "page": result["page"],
                "content": text
            }

            context_blocks.append(context_block)

        context = json.dumps(
            context_blocks,
            ensure_ascii=False,
            indent=2
        )

        return {
            "question": retrieval_response["query"],
            "context": context,
            "sources": sources,
            "source_count": len(sources),
            "context_characters": len(context),
            "retrieved_chunk_tokens": sum(
                source["token_count"]
                for source in sources
            )
        }


if __name__ == "__main__":

    engine = VectorSearch()

    builder = ContextBuilder()

    question = (
        "What is the MCA third semester evening tuition fee?"
    )

    retrieval_response = engine.search(
        question,
        top_k=3
    )

    result = builder.build(retrieval_response)

    print("\n" + "=" * 60)
    print("CONTEXT CONSTRUCTION TEST")
    print("=" * 60)

    print("\nQuestion:")
    print(result["question"])

    print("\nFORMATTED CONTEXT")
    print("-" * 60)

    print(result["context"])

    print("\nSOURCE MAPPING")
    print("-" * 60)

    for source in result["sources"]:

        print("\nSource ID:", source["source_id"])
        print("Chunk ID:", source["chunk_id"])
        print("Document:", source["document"])
        print("Page:", source["page"])

        print(
            "Similarity:",
            round(source["similarity"], 6)
        )

    print("\n" + "=" * 60)
    print("CONTEXT SUMMARY")
    print("=" * 60)

    print("Total sources:", result["source_count"])

    print(
        "Context characters:",
        result["context_characters"]
    )

    print(
        "Retrieved chunk tokens:",
        result["retrieved_chunk_tokens"]
    )

    print("\nCONTEXT CONSTRUCTION COMPLETED")
