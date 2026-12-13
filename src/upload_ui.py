
import hashlib
import streamlit as st


def initialize_upload_state():

    defaults = {
        "uploaded_index": None,
        "uploaded_document_info": None,
        "uploaded_file_hash": None,
        "uploaded_file_identity": None,
        "upload_widget_version": 0
    }

    for key, value in defaults.items():

        if key not in st.session_state:
            st.session_state[key] = value


def clear_uploaded_document():

    st.session_state.uploaded_index = None
    st.session_state.uploaded_document_info = None
    st.session_state.uploaded_file_hash = None
    st.session_state.uploaded_file_identity = None


def render_upload_panel(pipeline):

    initialize_upload_state()

    st.subheader("Upload your PDF")

    st.caption(
        "Upload a PDF and ask questions directly "
        "from its contents."
    )

    uploaded_file = st.file_uploader(
        "Choose a PDF document",
        type=["pdf"],
        accept_multiple_files=False,
        key=(
            f"pdf_upload_"
            f"{st.session_state.upload_widget_version}"
        ),
        help="Maximum supported file size: 20 MB"
    )

    if uploaded_file is None:

        clear_uploaded_document()

        st.info("Upload a PDF to get started.")

        return None

    if uploaded_file.size > 20 * 1024 * 1024:

        clear_uploaded_document()

        st.error("PDF exceeds the 20 MB limit.")

        return None

    file_bytes = uploaded_file.getvalue()

    file_hash = hashlib.sha256(
        file_bytes
    ).hexdigest()

    file_identity = (
        uploaded_file.name,
        file_hash
    )

    # Remove the previous index when the file changes

    if (
        st.session_state.uploaded_file_identity
        != file_identity
    ):

        clear_uploaded_document()

    st.caption(
        f"File: {uploaded_file.name} | "
        f"{uploaded_file.size / 1024:.2f} KB"
    )

    st.warning(
        "PDF indexing runs locally. When you ask "
        "a question, your question and retrieved "
        "document excerpts will be sent to Groq "
        "for answer generation. Do not upload "
        "confidential or sensitive documents."
    )

    consent = st.checkbox(
        "I agree to send retrieved PDF excerpts "
        "to Groq when asking questions.",
        key=f"upload_consent_{file_hash}"
    )

    if not consent:

        clear_uploaded_document()

        return None

    already_processed = (
        st.session_state.uploaded_index is not None
        and st.session_state.uploaded_file_identity
        == file_identity
    )

    if not already_processed:

        if st.button(
            "Process PDF",
            type="primary",
            use_container_width=True
        ):

            try:

                with st.spinner(
                    "Extracting text, applying OCR where needed, and generating embeddings..."
                ):

                    index = pipeline.create_uploaded_index(
                        file_bytes=file_bytes,
                        filename=uploaded_file.name
                    )

                    st.session_state.uploaded_index = index

                    st.session_state.uploaded_document_info = (
                        index.document_info
                    )

                    st.session_state.uploaded_file_hash = (
                        file_hash
                    )

                    st.session_state.uploaded_file_identity = (
                        file_identity
                    )

                st.success("PDF processed successfully.")

            except ValueError as error:

                clear_uploaded_document()

                st.error(str(error))

            except Exception:

                clear_uploaded_document()

                st.error(
                    "Unable to process this PDF. "
                    "Please try another document."
                )

    if st.session_state.uploaded_index is not None:

        info = st.session_state.uploaded_document_info

        st.success("Document ready for questions.")

        col1, col2 = st.columns(2)

        col1.metric(
            "Total pages",
            info["total_pages"]
        )

        col2.metric(
            "Indexed chunks",
            info["total_chunks"]
        )

        st.caption(
            f"Indexing time: "
            f"{info['total_indexing_latency_ms'] / 1000:.3f} s"
        )

        if info["skipped_pages"] > 0:

            st.warning(
                f"{info['skipped_pages']} page(s) "
                "contained no usable text after OCR."
            )

        if info.get("ocr_attempted", 0) > 0:
            st.caption(
                f"OCR attempted on {info['ocr_attempted']} page(s); "
                f"{info['ocr_succeeded']} succeeded."
            )

        if info.get("ocr_time_limit_reached"):
            st.warning(
                f"OCR stopped after the {info['ocr_time_limit_seconds']}-second "
                "processing limit; remaining pages were preserved as unextracted."
            )

        if st.button(
            "Remove uploaded PDF",
            use_container_width=True
        ):

            clear_uploaded_document()

            st.session_state.upload_widget_version += 1

            st.rerun()

    return st.session_state.uploaded_index