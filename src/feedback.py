import csv
import io
import uuid


FEEDBACK_FIELDS = [
    "response_id",
    "helpful",
    "answer_correct",
    "citation_useful",
    "comments",
    "collection",
]


def new_response_id():
    return uuid.uuid4().hex[:12]


def initialize_feedback_state(session_state):
    if "anonymous_feedback" not in session_state:
        session_state.anonymous_feedback = []


def record_feedback(session_state, response_id, helpful, answer_correct,
                    citation_useful, comments, collection):
    initialize_feedback_state(session_state)
    row = {
        "response_id": response_id,
        "helpful": helpful,
        "answer_correct": answer_correct,
        "citation_useful": citation_useful,
        "comments": comments.strip()[:500] if comments else "",
        "collection": collection,
    }
    existing = [
        index for index, item in enumerate(session_state.anonymous_feedback)
        if item["response_id"] == response_id
    ]
    if existing:
        session_state.anonymous_feedback[existing[0]] = row
    else:
        session_state.anonymous_feedback.append(row)
    return row


def feedback_csv(session_state):
    initialize_feedback_state(session_state)
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=FEEDBACK_FIELDS)
    writer.writeheader()
    for row in session_state.anonymous_feedback:
        writer.writerow(row)
    return stream.getvalue()
