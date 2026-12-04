
from vector_search import VectorSearch

engine = VectorSearch()

query = (
    "At what time does the MCA third semester "
    "examination start on 8 December 2026?"
)

# Retrieve every available chunk
response = engine.search(
    query,
    top_k=len(engine.metadata)
)

target_document = "20261109101738-mca1352026pdf.pdf"

print("\n" + "=" * 60)
print("RETRIEVAL FAILURE INVESTIGATION")
print("=" * 60)

print("Query:", query)

print("\nTOP 10 RESULTS")

for result in response["results"][:10]:

    print(
        "Rank:", result["rank"],
        "| Chunk:", result["chunk_id"],
        "| Score:", round(result["similarity"], 6)
    )

print("\nEXAMINATION DATE SHEET CHUNKS")

for result in response["results"]:

    if result["document"] == target_document:

        print("\n" + "-" * 60)

        print("Rank:", result["rank"])
        print("Chunk ID:", result["chunk_id"])
        print("Page:", result["page"])
        print(
            "Similarity:",
            round(result["similarity"], 6)
        )

        print("\nText:")
        print(result["text"])

print("\nINVESTIGATION COMPLETED")
