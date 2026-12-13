
import re
from console_utf8 import configure_utf8_console


class CitationHandler:

    def normalize(self, answer):

        # Convert Unicode citation brackets
        # into standard square brackets.

        answer = re.sub(
            r"【\s*(S\d+)\s*】",
            r"[\1]",
            answer,
            flags=re.IGNORECASE
        )

        # Normalize citation identifiers.

        answer = re.sub(
            r"\[\s*(S\d+)\s*\]",
            lambda match: (
                f"[{match.group(1).upper()}]"
            ),
            answer,
            flags=re.IGNORECASE
        )

        return answer


    def extract(self, answer):

        normalized_answer = self.normalize(answer)

        citation_ids = re.findall(
            r"\[(S\d+)\]",
            normalized_answer
        )

        # Remove duplicates while preserving order.

        unique_ids = list(
            dict.fromkeys(citation_ids)
        )

        return unique_ids


    def resolve(self, answer, sources):

        normalized_answer = self.normalize(answer)

        citation_ids = self.extract(
            normalized_answer
        )

        source_mapping = {
            source["source_id"]: source
            for source in sources
        }

        cited_sources = []

        unresolved_citations = []

        for citation_id in citation_ids:

            if citation_id in source_mapping:

                cited_sources.append(
                    source_mapping[citation_id]
                )

            else:

                unresolved_citations.append(
                    citation_id
                )

        return {
            "normalized_answer": normalized_answer,

            "citation_ids": citation_ids,

            "cited_sources": cited_sources,

            "citation_count": len(citation_ids),

            "resolved_count": len(cited_sources),

            "unresolved_citations": (
                unresolved_citations
            )
        }


if __name__ == "__main__":
    configure_utf8_console()

    handler = CitationHandler()

    sources = [
        {
            "source_id": "S1",
            "chunk_id": "CHUNK-0085",
            "document": "Ongoing Fee Notice 2026-27.pdf",
            "page": 1
        },
        {
            "source_id": "S2",
            "chunk_id": "CHUNK-0086",
            "document": "Ongoing Fee Notice 2026-27.pdf",
            "page": 1
        },
        {
            "source_id": "S3",
            "chunk_id": "CHUNK-0001",
            "document": "20260706155618-mca.pdf",
            "page": 1
        }
    ]

    test_cases = [
        {
            "name": "Actual Groq citation format",
            "answer": "The tuition fee is ₹94,215.【S1】",
            "expected": ["S1"]
        },
        {
            "name": "Standard citation format",
            "answer": "The tuition fee is ₹94,215. [S1]",
            "expected": ["S1"]
        },
        {
            "name": "Multiple citations",
            "answer": "Fee details [S1] and payment [S2].",
            "expected": ["S1", "S2"]
        },
        {
            "name": "Duplicate citations",
            "answer": "Fee [S1]. Deadline [S1].",
            "expected": ["S1"]
        },
        {
            "name": "Unknown citation",
            "answer": "The tuition fee is ₹94,215. [S9]",
            "expected": ["S9"]
        },
        {
            "name": "Missing citation",
            "answer": "The tuition fee is ₹94,215.",
            "expected": []
        },
        {
            "name": "Lowercase and whitespace",
            "answer": "The tuition fee is ₹94,215. 【 s1 】",
            "expected": ["S1"]
        }
    ]

    passed = 0

    print("=" * 60)
    print("CITATION HANDLER TEST")
    print("=" * 60)

    for test in test_cases:

        result = handler.resolve(
            test["answer"],
            sources
        )

        assert result["citation_ids"] == test["expected"]

        expected_unresolved = [
            citation_id
            for citation_id in test["expected"]
            if citation_id not in {"S1", "S2", "S3"}
        ]

        assert (
            result["unresolved_citations"]
            == expected_unresolved
        )

        assert result["resolved_count"] == (
            len(test["expected"])
            - len(expected_unresolved)
        )

        passed += 1

        print("\nTest:", test["name"])

        print("Original:", test["answer"])

        print(
            "Normalized:",
            result["normalized_answer"]
        )

        print("Citation IDs:", result["citation_ids"])

        print("Resolved:", result["resolved_count"])

        print(
            "Unresolved:",
            result["unresolved_citations"]
        )

        print("Status: PASSED")

    print("\n" + "=" * 60)

    print("Total tests:", len(test_cases))

    print("Passed:", passed)

    print("Failed:", len(test_cases) - passed)

    print("API calls: 0")

    print("\nCITATION HANDLER TEST COMPLETED")
