
import json

from vector_search import VectorSearch
from context_builder import ContextBuilder
from prompt_builder import PromptBuilder


def main():

    engine = VectorSearch()

    context_builder = ContextBuilder()

    prompt_builder = PromptBuilder()

    question = (
        "What is the MCA third semester evening tuition fee?"
    )

    # Step 1: Retrieve relevant chunks
    retrieval_response = engine.search(
        question,
        top_k=3
    )

    # Step 2: Construct document context
    context_response = context_builder.build(
        retrieval_response
    )

    # Step 3: Construct LLM messages
    prompt_response = prompt_builder.build(
        context_response
    )

    messages = prompt_response["messages"]

    print("\n" + "=" * 60)
    print("COMPLETE PROMPT CONSTRUCTION TEST")
    print("=" * 60)

    for index, message in enumerate(messages, start=1):

        print("\n" + "-" * 60)

        print("Message number:", index)

        print("Role:", message["role"])

        print("Characters:", len(message["content"]))

        print("\nContent:")

        print(message["content"])

    # Step 4: Verify message structure
    assert len(messages) == 2

    assert messages[0]["role"] == "system"

    assert messages[1]["role"] == "user"

    # Convert user message back into a dictionary
    payload = json.loads(messages[1]["content"])

    assert payload["question"] == question

    context = payload["document_context"]

    assert len(context) == 3

    assert len(context) == len(
        context_response["sources"]
    )

    # Verify source mapping and text preservation
    for block, source, retrieved in zip(
        context,
        context_response["sources"],
        retrieval_response["results"]
    ):

        assert block["source_id"] == source["source_id"]

        assert block["document"] == source["document"]

        assert block["page"] == source["page"]

        assert source["chunk_id"] == retrieved["chunk_id"]

        assert block["content"] == retrieved["text"].strip()

    # Verify expected evidence for this test question
    assert any(
        "94,215" in block["content"]
        for block in context
    )

    source_ids = [
        block["source_id"]
        for block in context
    ]

    assert len(source_ids) == len(set(source_ids))

    print("\n" + "=" * 60)
    print("PROMPT VERIFICATION SUMMARY")
    print("=" * 60)

    print("Total messages:", len(messages))

    print("System role verified: True")

    print("User role verified: True")

    print("Question preserved: True")

    print("Source mapping verified: True")

    print("Document text preserved: True")

    print("Unique source identifiers: True")

    print("Expected fee evidence present: True")

    print("Source identifiers:", source_ids)

    print("Total sources:", len(context))

    print(
        "System prompt characters:",
        prompt_response["system_prompt_characters"]
    )

    print(
        "User prompt characters:",
        prompt_response["user_prompt_characters"]
    )

    print(
        "Total prompt characters:",
        prompt_response["total_prompt_characters"]
    )

    print("LLM API calls: 0")

    print("\nPROMPT VERIFICATION PASSED")


if __name__ == "__main__":
    main()
