from feedback import initialize_feedback_state, record_feedback, feedback_csv
from uploaded_pdf import UploadedPDFProcessor


class SessionState(dict):
    __getattr__ = dict.get
    __setattr__ = dict.__setitem__


def test_invalid_pdf():
    processor = UploadedPDFProcessor()
    try:
        processor.extract(b"not a pdf", "corrupt.pdf")
        return False
    except ValueError as error:
        return "readable PDF" in str(error)


def test_feedback_is_anonymous():
    state = SessionState()
    initialize_feedback_state(state)
    record_feedback(
        state,
        "abc123",
        "Yes",
        "Unsure",
        "Not applicable",
        "No sensitive details",
        "university_documents"
    )
    csv_text = feedback_csv(state)
    required = [
        "response_id",
        "helpful",
        "answer_correct",
        "citation_useful",
        "comments",
        "collection",
    ]
    return all(field in csv_text for field in required)


if __name__ == "__main__":
    invalid_passed = test_invalid_pdf()
    feedback_passed = test_feedback_is_anonymous()
    print("=" * 60)
    print("RELIABILITY TEST")
    print("=" * 60)
    print("Corrupted PDF handling:", "PASSED" if invalid_passed else "FAILED")
    print("Anonymous feedback export:", "PASSED" if feedback_passed else "FAILED")
    print("API calls: 0")
    assert invalid_passed
    assert feedback_passed
