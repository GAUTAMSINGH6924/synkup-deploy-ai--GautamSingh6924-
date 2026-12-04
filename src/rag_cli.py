
from groq import APIError

from rag_pipeline import RAGPipeline


def show_help():

    print("\nAVAILABLE COMMANDS")
    print("-" * 50)

    print("help     : Show available commands")
    print("exit     : Close the application")
    print("k N      : Change the number of retrieved chunks")
    print("debug    : Toggle detailed performance information")

    print("\nEnter any campus-related question to begin.")


def display_result(result, debug=False):

    print("\nAssistant:")
    print(result["answer"])

    print("\nResponse status:", result["status"])

    if result["cited_sources"]:

        print("\nSources:")
        print("-" * 50)

        for source in result["cited_sources"]:

            print(
                f'[{source["source_id"]}] '
                f'{source["document"]} '
                f'| Page {source["page"]}'
            )

    print(
        "\nResponse time:",
        round(result["total_latency_ms"] / 1000, 3),
        "seconds"
    )

    if debug:

        print("\nDEBUG INFORMATION")
        print("-" * 50)

        print("Model:", result["model"])

        print("Top-K:", result["top_k"])

        print(
            "Validation passed:",
            result["validation_passed"]
        )

        print(
            "Validation reason:",
            result["validation_reason"]
        )

        print(
            "Retrieved sources:",
            result["source_count"]
        )

        print(
            "Cited sources:",
            len(result["cited_sources"])
        )

        print("Prompt tokens:", result["prompt_tokens"])

        print(
            "Completion tokens:",
            result["completion_tokens"]
        )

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

        print("\nRetrieved chunks:")

        for source in result["sources"]:

            print(
                f'{source["source_id"]} | '
                f'{source["chunk_id"]} | '
                f'{source["document"]} | '
                f'Page {source["page"]} | '
                f'Similarity: {source["similarity"]:.6f}'
            )


def main():

    pipeline = RAGPipeline()

    top_k = 3

    debug = False

    question_count = 0

    total_tokens = 0

    total_latency = 0

    status_counts = {
        "answered": 0,
        "abstained": 0,
        "clarification_required": 0,
        "rejected": 0
    }

    print("\n" + "=" * 60)
    print("CAMPUS AI DOCUMENT ASSISTANT")
    print("Panjab University")
    print("=" * 60)

    print("\nAsk questions about available university documents.")

    print("Answers are generated using retrieved document context.")

    print("Type 'help' for commands or 'exit' to quit.")

    print("Default Top-K:", top_k)

    while True:

        try:

            question = input("\nYou: ").strip()

            if not question:

                print("Please enter a question.")
                continue

            if question.lower() in {"exit", "quit"}:

                break

            if question.lower() == "help":

                show_help()
                continue

            if question.lower() == "debug":

                debug = not debug

                print(
                    "Debug mode:",
                    "ON" if debug else "OFF"
                )

                continue

            if question.lower().startswith("k "):

                try:

                    new_k = int(question.split()[1])

                    max_k = len(
                        pipeline.search_engine.metadata
                    )

                    if not 1 <= new_k <= max_k:

                        print(
                            f"Top-K must be between 1 and {max_k}."
                        )

                        continue

                    top_k = new_k

                    print("Top-K updated to:", top_k)

                except (ValueError, IndexError):

                    print("Invalid command. Example: k 5")

                continue

            result = pipeline.ask(
                question,
                top_k=top_k
            )

            question_count += 1

            total_tokens += result["total_tokens"] or 0

            total_latency += result["total_latency_ms"]

            status_counts[result["status"]] += 1

            display_result(result, debug)

        except (KeyboardInterrupt, EOFError):

            break

        except ValueError as error:

            print("\nInput error:", error)

        except APIError as error:

            print("\nThe AI service could not complete the request.")

            print("Error type:", type(error).__name__)

            print("Please try again later.")

    print("\n" + "=" * 60)
    print("SESSION SUMMARY")
    print("=" * 60)

    print("Completed questions:", question_count)

    print("Answered:", status_counts["answered"])

    print("Abstained:", status_counts["abstained"])

    print(
        "Clarifications:",
        status_counts["clarification_required"]
    )

    print("Rejected:", status_counts["rejected"])

    print("Recorded total tokens:", total_tokens)

    if question_count:

        average_latency = total_latency / question_count

        print(
            "Average response time:",
            round(average_latency / 1000, 3),
            "seconds"
        )

    print("\nThank you for using Campus AI Document Assistant.")


if __name__ == "__main__":

    main()
