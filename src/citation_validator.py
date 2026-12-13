
from citation_handler import CitationHandler
from response_handler import ResponseHandler
from console_utf8 import configure_utf8_console


FALLBACK_MESSAGE = (
    "I could not produce a sufficiently verified answer "
    "from the available document context."
)


class CitationValidator:

    def __init__(self):

        self.citation_handler = CitationHandler()

        self.response_handler = ResponseHandler()


    def validate(self, answer, sources, finish_reason="stop"):

        classification = self.response_handler.classify(
            answer,
            finish_reason
        )

        response_status = classification["status"]

        citation_result = self.citation_handler.resolve(
            answer or "",
            sources
        )

        result = {
            "raw_answer": answer,
            "answer": FALLBACK_MESSAGE,
            "status": "rejected",
            "validation_passed": False,
            "validation_reason": "",
            "citation_ids": citation_result["citation_ids"],
            "citation_count": citation_result["citation_count"],
            "cited_sources": [],
            "unresolved_citations": (
                citation_result["unresolved_citations"]
            )
        }

        # Rule 1: Reject invalid responses.

        if response_status == "invalid_response":

            result["validation_reason"] = (
                classification["reason"]
            )

            return result

        # Rule 2: Reject unknown source identifiers.

        if citation_result["unresolved_citations"]:

            result["validation_reason"] = (
                "Response contains unknown citation identifiers"
            )

            return result

        # Rule 3: Accept standardized abstention.

        if response_status == "abstained":

            result["answer"] = classification["answer"]

            result["status"] = "abstained"

            result["validation_passed"] = True

            result["validation_reason"] = (
                "Standard abstention response"
            )

            return result

        # Rule 4: Handle clarification requests safely.
        # Use a fixed clarification message rather than
        # displaying potentially unsupported factual claims.

        if response_status == "clarification_required":

            result["answer"] = (
                "Could you provide more details about your "
                "question, such as the course, semester, "
                "student category or academic year?"
            )

            result["status"] = "clarification_required"

            result["validation_passed"] = True

            result["validation_reason"] = (
                "Clarification required"
            )

            return result

        # Rule 5: Reject factual answers without citations.

        if citation_result["citation_count"] == 0:

            result["validation_reason"] = (
                "Factual answer contains no citations"
            )

            return result

        # Rule 6: Accept structurally valid citations.

        result["answer"] = (
            citation_result["normalized_answer"]
        )

        result["status"] = "answered"

        result["validation_passed"] = True

        result["validation_reason"] = (
            "All detected citations resolve to retrieved sources"
        )

        result["cited_sources"] = (
            citation_result["cited_sources"]
        )

        return result


if __name__ == "__main__":
    configure_utf8_console()

    validator = CitationValidator()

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
        }
    ]

    tests = [
        (
            "Valid citation",
            "The fee is ₹94,215. [S1]",
            "stop",
            "answered"
        ),
        (
            "Unicode citation",
            "The fee is ₹94,215.【S1】",
            "stop",
            "answered"
        ),
        (
            "Multiple valid citations",
            "Fee [S1] and payment instructions [S2].",
            "stop",
            "answered"
        ),
        (
            "Missing citation",
            "The fee is ₹94,215.",
            "stop",
            "rejected"
        ),
        (
            "Unknown citation",
            "The fee is ₹94,215. [S9]",
            "stop",
            "rejected"
        ),
        (
            "Mixed valid and invalid citations",
            "The fee is ₹94,215. [S1] [S9]",
            "stop",
            "rejected"
        ),
        (
            "Abstention",
            "I could not find sufficient information "
            "in the available document context.",
            "stop",
            "abstained"
        ),
        (
            "Clarification",
            "Do you mean morning or evening students?",
            "stop",
            "clarification_required"
        ),
        (
            "Empty response",
            "",
            "stop",
            "rejected"
        ),
        (
            "Incomplete response",
            "The fee is ₹94,215. [S1]",
            "length",
            "rejected"
        ),
        (
            "Missing response",
            None,
            "stop",
            "rejected"
        ),
        (
            "Incorrect claim with existing citation",
            "The fee is ₹1. [S1]",
            "stop",
            "answered"
        )
    ]

    passed = 0

    print("=" * 60)
    print("CITATION VALIDATOR TEST")
    print("=" * 60)

    for name, answer, finish_reason, expected in tests:

        result = validator.validate(
            answer,
            sources,
            finish_reason
        )

        assert result["status"] == expected

        assert result["validation_passed"] == (
            expected != "rejected"
        )

        if expected == "rejected":

            assert result["answer"] == FALLBACK_MESSAGE

            assert result["cited_sources"] == []

        passed += 1

        print("\nTest:", name)
        print("Expected:", expected)
        print("Actual:", result["status"])
        print("Reason:", result["validation_reason"])
        print("Displayed answer:", result["answer"])
        print("Status: PASSED")

    print("\n" + "=" * 60)
    print("Total tests:", len(tests))
    print("Passed:", passed)
    print("Failed:", len(tests) - passed)
    print("API calls: 0")

    print("\nCITATION VALIDATOR TEST COMPLETED")
