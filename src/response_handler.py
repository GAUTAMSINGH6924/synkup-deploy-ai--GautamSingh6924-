
import re
from console_utf8 import configure_utf8_console


ABSTENTION_MESSAGE = (
    "I could not find sufficient information "
    "in the available document context."
)


class ResponseHandler:

    def normalize_text(self, text):

        return re.sub(
            r"\s+",
            " ",
            text
        ).strip().casefold()


    def classify(self, answer, finish_reason="stop"):

        # Detect empty responses.

        if not answer or not answer.strip():

            return {
                "status": "invalid_response",
                "answer": "",
                "reason": "Empty LLM response"
            }

        answer = answer.strip()

        # Detect incomplete generation.

        if finish_reason != "stop":

            return {
                "status": "invalid_response",
                "answer": "",
                "reason": (
                    f"Unexpected finish reason: "
                    f"{finish_reason}"
                )
            }

        normalized = self.normalize_text(answer)

        expected_abstention = self.normalize_text(
            ABSTENTION_MESSAGE
        )

        # Detect the standardized abstention message.

        if normalized == expected_abstention:

            return {
                "status": "abstained",
                "answer": ABSTENTION_MESSAGE,
                "reason": "Model reported insufficient evidence"
            }

        # Detect common clarification requests.

        clarification_patterns = [
            r"^could you clarify\b",
            r"^can you clarify\b",
            r"^please clarify\b",
            r"^do you mean\b",
            r"^could you specify\b",
            r"^please specify\b",
            r"^which semester\b",
            r"^which academic year\b"
        ]

        if any(
            re.search(pattern, normalized)
            for pattern in clarification_patterns
        ):

            return {
                "status": "clarification_required",
                "answer": answer,
                "reason": "Model requested additional details"
            }

        # Remaining responses are candidate answers.
        # Citation validation is performed separately.

        return {
            "status": "candidate_answer",
            "answer": answer,
            "reason": "Answer requires citation validation"
        }


if __name__ == "__main__":
    configure_utf8_console()

    handler = ResponseHandler()

    test_cases = [
        {
            "name": "Supported answer",
            "answer": "The tuition fee is ₹94,215. [S1]",
            "finish_reason": "stop",
            "expected": "candidate_answer"
        },
        {
            "name": "Standard abstention",
            "answer": ABSTENTION_MESSAGE,
            "finish_reason": "stop",
            "expected": "abstained"
        },
        {
            "name": "Abstention with extra whitespace",
            "answer": (
                "I could not find sufficient information\n"
                "in the available document context."
            ),
            "finish_reason": "stop",
            "expected": "abstained"
        },
        {
            "name": "Clarification request",
            "answer": (
                "Do you mean morning or evening students?"
            ),
            "finish_reason": "stop",
            "expected": "clarification_required"
        },
        {
            "name": "Empty response",
            "answer": "",
            "finish_reason": "stop",
            "expected": "invalid_response"
        },
        {
            "name": "Whitespace-only response",
            "answer": "   ",
            "finish_reason": "stop",
            "expected": "invalid_response"
        },
        {
            "name": "Incomplete generation",
            "answer": "The tuition fee is",
            "finish_reason": "length",
            "expected": "invalid_response"
        },
        {
            "name": "Uncited factual answer",
            "answer": "The tuition fee is ₹94,215.",
            "finish_reason": "stop",
            "expected": "candidate_answer"
        }
    ]

    passed = 0

    print("=" * 60)
    print("RESPONSE HANDLER TEST")
    print("=" * 60)

    for test in test_cases:

        result = handler.classify(
            test["answer"],
            test["finish_reason"]
        )

        assert result["status"] == test["expected"]

        passed += 1

        print("\nTest:", test["name"])
        print("Expected:", test["expected"])
        print("Actual:", result["status"])
        print("Reason:", result["reason"])
        print("Status: PASSED")

    print("\n" + "=" * 60)

    print("Total tests:", len(test_cases))
    print("Passed:", passed)
    print("Failed:", len(test_cases) - passed)
    print("API calls: 0")

    print("\nRESPONSE HANDLER TEST COMPLETED")
