import sys
import time
from pathlib import Path

import streamlit as st

from groq import (
    APIConnectionError,
    APITimeoutError,
    RateLimitError,
    AuthenticationError,
    APIError
)

# ============================================================
# PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


# Import existing RAG backend

from rag_pipeline import RAGPipeline
from upload_ui import render_upload_panel, clear_uploaded_document
from feedback import initialize_feedback_state, record_feedback, feedback_csv


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Campus AI Document Assistant",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# CACHED RAG PIPELINE
# ============================================================

@st.cache_resource(show_spinner=False)
def load_pipeline():

    print("CACHE MISS: Initializing RAG pipeline")

    return RAGPipeline()


# Initialize or reuse cached pipeline

try:

    with st.spinner("Loading document assistant..."):

        pipeline = load_pipeline()

except Exception as error:

    st.error(
        "The RAG pipeline could not be initialized."
    )

    st.caption(
        "Please check the document index "
        "and AI service configuration."
    )

    print(
        f"INITIALIZATION ERROR: {type(error).__name__}"
    )

    st.stop()


# ============================================================
# DOCUMENT STATISTICS
# ============================================================

metadata = pipeline.search_engine.metadata

document_count = len({
    record["document"]
    for record in metadata
})

chunk_count = len(metadata)

if chunk_count == 0:

    st.error("No searchable document chunks are available.")

    st.stop()


# ============================================================
# SESSION STATE
# ============================================================

if "university_messages" not in st.session_state:
    st.session_state.university_messages = []
if "upload_messages" not in st.session_state:
    st.session_state.upload_messages = []
if "chat_upload_identity" not in st.session_state:
    st.session_state.chat_upload_identity = None
if "anonymous_query_count" not in st.session_state:
    st.session_state.anonymous_query_count = 0
if "last_query_timestamp" not in st.session_state:
    st.session_state.last_query_timestamp = 0.0
initialize_feedback_state(st.session_state)


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.header("About")

    st.write(
        "Ask questions about university notices, "
        "examination schedules, fee structures "
        "and academic guidelines."
    )

    st.divider()

    st.header("Document Collection")
    collection = st.radio(
        "Choose document collection",
        ["University documents", "Uploaded PDF"]
    )
    uploaded_index = None
    if collection == "Uploaded PDF":
        uploaded_index = render_upload_panel(pipeline)
        identity = st.session_state.get("uploaded_file_identity")
        if identity != st.session_state.chat_upload_identity or uploaded_index is None:
            st.session_state.upload_messages = []
            st.session_state.chat_upload_identity = identity
        messages = st.session_state.upload_messages
        document_count = 1 if uploaded_index is not None else 0
        chunk_count = len(uploaded_index.metadata) if uploaded_index is not None else 0
    else:
        # Drop uploaded content when leaving upload mode.
        clear_uploaded_document()
        st.session_state.upload_messages = []
        st.session_state.chat_upload_identity = None
        messages = st.session_state.university_messages

    ready = collection == "University documents" or uploaded_index is not None
    st.divider()
    st.header("System Configuration")

    st.write(
        "Embedding model: all-MiniLM-L6-v2"
    )

    st.write(
        f"Generation model: {pipeline.llm.model}"
    )

    if chunk_count > 1:

        top_k = st.slider(
            "Retrieval Top-K",
            min_value=1,
            max_value=min(10, chunk_count),
            value=min(3, chunk_count),
            step=1,
            help=(
                "Number of document chunks retrieved "
                "for each new question."
            )
        )

    else:

        top_k = 1

        st.caption("Retrieval Top-K: 1" if ready else "Process a PDF to enable retrieval.")

    retrieval_mode = st.radio(
        "Retrieval method",
        ["dense", "hybrid"],
        index=0,
        help="Dense uses embeddings only. Hybrid combines embeddings with BM25 lexical ranking."
    )

    debug_mode = st.checkbox(
        "Enable debug mode",
        value=False
    )

    st.divider()

    st.header("Document Collection")

    st.metric(
        "Indexed Documents",
        document_count
    )

    st.metric(
        "Searchable Chunks",
        chunk_count
    )

    st.divider()

    st.header("Conversation")

    if st.button(
        "Clear conversation",
        use_container_width=True
    ):

        messages.clear()
        st.session_state.anonymous_query_count = 0
        st.session_state.last_query_timestamp = 0.0

        st.rerun()

    if st.session_state.anonymous_feedback:
        st.download_button(
            "Export anonymous feedback",
            data=feedback_csv(st.session_state),
            file_name="anonymous_feedback_session.csv",
            mime="text/csv",
            use_container_width=True
        )

    st.divider()

    st.success("RAG backend connected")

    st.info("Version: Development MVP")


# ============================================================
# INPUT VALIDATION
# ============================================================

def validate_question(question):

    question = question.strip()

    if not question:

        raise ValueError(
            "Please enter a valid question."
        )

    tokenizer = pipeline.search_engine.model.tokenizer

    token_count = len(
        tokenizer(
            question,
            add_special_tokens=True,
            truncation=False
        )["input_ids"]
    )

    max_tokens = (
        pipeline.search_engine.model.max_seq_length
    )

    if token_count > max_tokens:

        raise ValueError(
            f"Your question is too long. "
            f"It contains {token_count} tokens, "
            f"but the maximum allowed is {max_tokens}. "
            f"Please shorten it and try again."
        )

    return question


# ============================================================
# ERROR HANDLING
# ============================================================

def get_error_message(error):

    if isinstance(error, ValueError):

        return (
            "Invalid input or configuration. "
            "Please check your question and try again."
        )

    if isinstance(error, AuthenticationError):

        return (
            "The AI service configuration is invalid. "
            "Please contact the administrator."
        )

    if isinstance(error, RateLimitError):

        return (
            "The AI service is currently busy. "
            "Please try again shortly."
        )

    if isinstance(error, APITimeoutError):

        return (
            "The AI service took too long to respond. "
            "Please try again."
        )

    if isinstance(error, APIConnectionError):

        return (
            "Unable to connect to the AI service. "
            "Please check your internet connection."
        )

    if isinstance(error, APIError):

        return (
            "The AI service encountered an error. "
            "Please try again later."
        )

    return (
        "An unexpected error occurred. "
        "Please try again."
    )


# ============================================================
# DISPLAY ASSISTANT RESPONSE
# ============================================================

def display_assistant_response(result):

    # Generated answer

    st.markdown(result["answer"])
    st.caption("Collection: " + result.get("document_mode", "university_documents").replace("_", " "))

    total_latency = result["total_latency_ms"]

    st.caption(
        f"Response status: {result['status']} | "
        f"Response time: {total_latency / 1000:.3f} seconds"
    )


    # --------------------------------------------------------
    # SUPPORTING SOURCES
    # --------------------------------------------------------

    cited_sources = result.get("cited_sources", [])

    if cited_sources:

        with st.expander(
            f"Supporting sources ({len(cited_sources)})",
            expanded=False
        ):

            for source in cited_sources:

                st.markdown(
                    f"**[{source['source_id']}] "
                    f"{source['document']}**"
                )

                st.write(
                    f"Page: {source['page']}"
                )

                st.caption(
                    f"Chunk ID: {source['chunk_id']}"
                )

                similarity = source.get("similarity")

                if similarity is not None:

                    st.caption(
                        f"Retrieval similarity: "
                        f"{similarity:.4f}"
                    )

                st.divider()

    elif result["status"] == "abstained":

        st.caption(
            "No supporting evidence was cited "
            "for this question."
        )

    # --------------------------------------------------------
    # ANONYMOUS SESSION FEEDBACK
    # --------------------------------------------------------

    response_id = result.get("response_id")
    if response_id:
        existing = next(
            (
                item for item in st.session_state.anonymous_feedback
                if item["response_id"] == response_id
            ),
            None
        )
        with st.expander("Feedback", expanded=False):
            st.caption(
                "Session-only and anonymous. Do not include personal or sensitive details."
            )
            with st.form(key=f"feedback_{response_id}", clear_on_submit=False):
                helpful = st.radio(
                    "Helpful",
                    ["Yes", "No"],
                    horizontal=True,
                    index=0 if not existing or existing["helpful"] == "Yes" else 1
                )
                answer_correct = st.radio(
                    "Does the answer appear correct?",
                    ["Yes", "No", "Unsure"],
                    horizontal=True,
                    index=(
                        ["Yes", "No", "Unsure"].index(existing["answer_correct"])
                        if existing else 2
                    )
                )
                citation_useful = st.radio(
                    "Was the citation useful?",
                    ["Yes", "No", "Not applicable"],
                    horizontal=True,
                    index=(
                        ["Yes", "No", "Not applicable"].index(existing["citation_useful"])
                        if existing else 2
                    )
                )
                comments = st.text_area(
                    "Optional comments",
                    value=existing["comments"] if existing else "",
                    max_chars=500
                )
                submitted = st.form_submit_button("Save feedback")
                if submitted:
                    record_feedback(
                        st.session_state,
                        response_id,
                        helpful,
                        answer_correct,
                        citation_useful,
                        comments,
                        result.get("document_mode", "university_documents")
                    )
                    st.success("Saved for this session only.")


    # --------------------------------------------------------
    # PERFORMANCE DETAILS
    # --------------------------------------------------------

    with st.expander(
        "Performance details",
        expanded=False
    ):

        col1, col2, col3 = st.columns(3)

        with col1:

            st.metric(
                "Response Time",
                f"{total_latency / 1000:.3f} s"
            )

        with col2:

            st.metric(
                "Total Tokens",
                result["total_tokens"]
                if result["total_tokens"] is not None
                else "N/A"
            )

        with col3:

            st.metric(
                "Retrieved Chunks",
                result["source_count"]
            )

        st.divider()

        st.markdown("**Latency Breakdown**")

        latency_data = {
            "Retrieval": result["retrieval_latency_ms"],
            "Generation": result["generation_latency_ms"],
            "Validation": result["validation_latency_ms"]
        }

        for stage, latency in latency_data.items():

            st.caption(
                f"{stage}: {latency:.4f} ms"
            )

            fraction = (
                latency / total_latency
                if total_latency > 0
                else 0.0
            )

            st.progress(
                min(max(fraction, 0.0), 1.0)
            )

        st.divider()

        st.markdown("**Token Usage**")

        token_col1, token_col2 = st.columns(2)

        with token_col1:

            st.metric(
                "Prompt Tokens",
                result["prompt_tokens"]
                if result["prompt_tokens"] is not None
                else "N/A"
            )

        with token_col2:

            st.metric(
                "Completion Tokens",
                result["completion_tokens"]
                if result["completion_tokens"] is not None
                else "N/A"
            )

        st.divider()

        st.markdown("**Validation Details**")

        if result["validation_passed"]:

            st.success(
                "Structural validation passed"
            )

        else:

            st.warning(
                "Structural validation failed"
            )

        st.caption(
            result["validation_reason"]
        )

        st.caption(
            f"Generation model: {result['model']}"
        )

        st.caption(
            f"Top-K: {result['top_k']}"
        )
        st.caption(
            f"Retrieval mode: {result.get('retrieval_mode', 'dense')}"
        )

        st.caption(
            f"Finish reason: {result['finish_reason']}"
        )


    # --------------------------------------------------------
    # DEBUG INFORMATION
    # --------------------------------------------------------

    if debug_mode:

        with st.expander(
            "Retrieved chunks — Debug",
            expanded=False
        ):

            st.caption(
                f"Top-K used: {result['top_k']}"
            )

            st.caption(
                f"Context characters: "
                f"{result['context_characters']}"
            )

            st.caption(
                f"Retrieved chunk tokens: "
                f"{result['retrieved_chunk_tokens']}"
            )

            for source in result["sources"]:

                st.markdown(
                    f"**[{source['source_id']}] "
                    f"{source['document']}**"
                )

                st.write(
                    f"Page: {source['page']}"
                )

                st.caption(
                    f"Chunk ID: {source['chunk_id']}"
                )

                st.caption(
                    f"Similarity: "
                    f"{source['similarity']:.4f}"
                )

                st.divider()


# ============================================================
# MAIN INTERFACE
# ============================================================

st.title("🎓 Campus AI Document Assistant")

st.subheader("Panjab University")

st.caption(
    "Ask questions supported by the selected document collection."
)
if collection == "Uploaded PDF":
    if uploaded_index is not None:
        st.info(f"Active PDF: {uploaded_index.document_info['document']}")
    else:
        st.info("Upload, consent and process a PDF to enable questions.")
else:
    st.info("Active collection: University documents")

st.divider()


# ============================================================
# WELCOME MESSAGE
# ============================================================

with st.chat_message("assistant"):
    if collection == "Uploaded PDF":
        st.markdown("Ask questions about the uploaded PDF only.")
        st.caption("Retrieved excerpts and your question are sent to Groq when you ask a question. Some pages may require OCR.")
    else:
        st.markdown("Hello! I am your Campus AI Document Assistant.")
        st.markdown("You can ask me about examination schedules, tuition fees, academic guidelines, course syllabus and summer training.")
        st.caption("Some documents may not be searchable yet. Verify important information against the original university notice.")


# ============================================================
# DISPLAY CHAT HISTORY
# ============================================================

for message in messages:

    with st.chat_message(message["role"]):

        if message["role"] == "user":

            st.markdown(message["content"])

        elif message.get("result") is not None:

            display_assistant_response(
                message["result"]
            )

        else:

            st.error(message["content"])

            st.caption(
                f"Response status: {message['status']}"
            )

            if debug_mode and message.get("error_type"):

                st.caption(
                    f"Error type: {message['error_type']}"
                )


# ============================================================
# CHAT INPUT
# ============================================================

question = st.chat_input(
    "Ask a question about the selected documents...",
    disabled=not ready,
    key="collection_chat_input"
)


# ============================================================
# PROCESS NEW QUESTION
# ============================================================

if question is not None and ready:

    # --------------------------------------------------------
    # VALIDATE BEFORE STORING OR PROCESSING
    # --------------------------------------------------------

    if st.session_state.anonymous_query_count >= 20:
        st.warning(
            "This session has reached 20 questions. "
            "Clear the conversation to start another session."
        )
        st.stop()

    elapsed = time.time() - st.session_state.last_query_timestamp
    if elapsed < 2.0:
        st.warning("Please wait a moment before sending another question.")
        st.stop()

    try:

        question = validate_question(question)

    except ValueError as error:

        st.warning(str(error))

        print("INPUT REJECTED: Invalid question")

        st.stop()

    except Exception as error:

        st.error(
            "Unable to validate your question. "
            "Please try again."
        )

        print(
            f"VALIDATION ERROR: {type(error).__name__}"
        )

        st.stop()


    # --------------------------------------------------------
    # STORE VALID USER MESSAGE
    # --------------------------------------------------------

    messages.append({
        "role": "user",
        "content": question
    })


    # Display user message

    with st.chat_message("user"):

        st.markdown(question)


    # --------------------------------------------------------
    # EXECUTE RAG PIPELINE
    # --------------------------------------------------------

    with st.chat_message("assistant"):

        try:

            with st.spinner(
                "Searching documents and generating answer..."
            ):
                st.session_state.anonymous_query_count += 1
                st.session_state.last_query_timestamp = time.time()

                result = pipeline.ask(
                    question,
                    top_k=top_k,
                    uploaded_index=uploaded_index,
                    retrieval_mode=retrieval_mode
                )

        except Exception as error:

            error_message = get_error_message(error)

            st.error(error_message)

            print(
                f"RAG ERROR: {type(error).__name__}"
            )

            if debug_mode:

                st.caption(
                    f"Error type: {type(error).__name__}"
                )

            messages.append({
                "role": "assistant",
                "content": error_message,
                "status": "error",
                "result": None,
                "error_type": type(error).__name__
            })

        else:

            # Display answer, citations and metrics

            display_assistant_response(result)

            # Store successful response

            messages.append({
                "role": "assistant",
                "content": result["answer"],
                "status": result["status"],
                "result": result
            })
