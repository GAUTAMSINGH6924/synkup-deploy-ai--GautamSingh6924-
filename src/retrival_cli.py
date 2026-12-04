
from vector_search import VectorSearch


def main():

    print("=" * 65)
    print("CAMPUS AI DOCUMENT ASSISTANT")
    print("Semantic Document Retrieval")
    print("=" * 65)

    # Initialize the retrieval engine once
    engine = VectorSearch()

    top_k = 3

    print("\nSearch engine initialized successfully.")
    print("Available chunks:", len(engine.metadata))
    print("Default Top-K:", top_k)

    print("\nAvailable commands:")
    print("  exit   - Close the application")
    print("  help   - Display available commands")
    print("  k 5    - Change Top-K to 5")

    while True:

        try:

            query = input(
                "\nEnter your question: "
            ).strip()

            # Handle empty input
            if not query:
                print("Please enter a question.")
                continue

            # Exit command
            if query.lower() == "exit":
                print("Closing document assistant.")
                break

            # Help command
            if query.lower() == "help":

                print("\nAvailable commands:")
                print("exit - Close application")
                print("help - Display commands")
                print("k 5  - Change Top-K to 5")

                continue

            # Change Top-K
            if query.lower().startswith("k "):

                try:

                    new_k = int(query.split()[1])

                    if not 1 <= new_k <= len(engine.metadata):

                        print("Invalid Top-K value.")
                        continue

                    top_k = new_k

                    print("Top-K updated to:", top_k)

                except ValueError:

                    print("Please enter a valid integer.")

                continue

            # Perform semantic retrieval
            response = engine.search(
                query,
                top_k=top_k
            )

            print("\n" + "=" * 65)
            print("RETRIEVAL RESULTS")
            print("=" * 65)

            print("Question:", response["query"])
            print("Query tokens:", response["query_token_count"])
            print("Retrieved chunks:", len(response["results"]))

            for result in response["results"]:

                print("\n" + "-" * 65)

                print("Rank:", result["rank"])
                print("Chunk ID:", result["chunk_id"])
                print("Document:", result["document"])
                print("Page:", result["page"])

                print(
                    "Similarity:",
                    round(result["similarity"], 6)
                )

                print("\nRetrieved text:")
                print(result["text"])

            print("\n" + "=" * 65)

            print(
                "Retrieval latency:",
                round(response["retrieval_latency_ms"], 4),
                "ms"
            )

        except ValueError as error:

            print("Input error:", error)

        except (KeyboardInterrupt, EOFError):

            print("\nClosing document assistant.")
            break


if __name__ == "__main__":
    main()
