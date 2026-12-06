# Week 2 Progress Report — synKup AI Engineering Internship

**Candidate:** Gautam Singh  
**Track:** RETRIEVE — Retrieval-Augmented Generation  
**Project:** Campus AI Document Assistant  
**Duration:** 1–7 December 2026  
**Reporting date:** 6 December 2026

## 1. Project Links

- GitHub: https://github.com/GAUTAMSINGH6924/synkup-deploy-ai--GautamSingh6924-
- Live application: https://synkup-campus-ai.streamlit.app

## 2. Weekly Objective

Convert the initial document ingestion and baseline evaluation system into a functional, deployed RAG application capable of answering questions using university documents and dynamically uploaded PDFs with supporting citations.

## 3. Daily Progress

| Day | Work completed |
|---|---|
| Day 8 | Implemented document chunking, overlap verification and metadata preservation. |
| Day 9 | Implemented token-based chunking, embedding generation and vector integrity verification. |
| Day 10 | Developed semantic vector search, Top-K retrieval and retrieval evaluation. |
| Day 11 | Integrated Groq with retrieved document context, citation validation and abstention handling. |
| Day 12 | Developed a Streamlit chatbot with citations, conversation history and performance metrics. |
| Day 13 | Implemented dynamic PDF upload, document-specific retrieval, privacy consent and session isolation. |
| Day 14 | Prepared production dependencies, deployment indexes, secure credentials and deployed the application on Streamlit Community Cloud. |

## 4. Technical Architecture

PDF → Text Extraction → Token-Based Chunking → Embeddings → Vector Search → Context Construction → Groq LLM → Citation Validation → Streamlit Interface

### Technology Stack

- Python 3.11
- PyMuPDF
- Sentence Transformers
- all-MiniLM-L6-v2
- NumPy
- PyTorch
- Groq — openai/gpt-oss-120b
- Streamlit
- GitHub
- Streamlit Community Cloud

## 5. Document Processing Metrics

| Metric | Result |
|---|---:|
| Documents processed | 5 |
| Total PDF pages | 59 |
| Pages containing extracted text | 45 |
| Pages without extracted text | 14 |
| Text extraction coverage | 76.27% |
| Searchable university documents | 3 |
| Indexed chunks | 88 |
| Embedding dimensions | 384 |
| Embedding generation time | 2.8 seconds |
| Oversized token chunks | 0 |

## 6. Retrieval Evaluation

Seven evaluation questions were used, of which six were searchable using the current document collection.

| Metric | Result |
|---|---:|
| Total evaluation questions | 7 |
| Searchable questions | 6 |
| Ingestion-blocked questions | 1 |
| Hit@1 | 66.67% |
| Hit@3 | 66.67% |
| Hit@5 | 66.67% |
| Hit@10 | 83.33% |
| MRR@3 | 0.6667 |
| Mean retrieval evaluation latency | 27.10 ms |

Examination schedule questions demonstrated retrieval ranking limitations. One examination fee question could not be answered because the source document requires OCR.

## 7. Baseline vs RAG Evaluation

| Metric | Baseline | RAG |
|---|---:|---:|
| Evaluation questions | 7 | 7 |
| Correct answers | 0 | 4 |
| Incorrect answers | 1 | 0 |
| Abstentions | 6 | 3 |
| Overall accuracy | 0% | 57.14% |
| Total API tokens | 4,269 | 9,045 |
| Correct supporting citations | 0 | 4 |

Additional RAG results:

- Accuracy when supporting evidence was retrieved: 100% (4/4).
- Citation correctness for answered evaluation questions: 100% (4/4).
- Mean end-to-end response latency: 925.23 ms.
- Unsupported answers observed in this evaluation: 0.

These results are based on a small manually reviewed evaluation dataset. Independent owner validation remains pending.

## 8. Application Features

- Pre-indexed university document collection.
- Dynamic PDF upload and processing.
- Document-specific semantic search.
- Source and page citations.
- Unsupported-question abstention.
- Configurable retrieval Top-K.
- Conversation history.
- Response latency and token usage metrics.
- Debug mode.
- Uploaded document removal.
- Session-level document isolation.
- Privacy consent before processing uploaded documents.
- Maximum PDF upload size of 20 MB.
- Maximum PDF length of 300 pages.

## 9. Deployment

The application was deployed successfully on Streamlit Community Cloud.

Deployment preparation included:

- Reduced production dependency list.
- CPU-only PyTorch configuration.
- Dedicated deployment document index.
- Local and cloud index fallback.
- Streamlit configuration.
- Secure API credentials through Streamlit secrets.
- Git exclusions for private documents and credentials.

An initial cloud initialization error occurred during deployment. The application was subsequently made operational, and live functionality was tested by the developer.

## 10. Problems and Limitations

- Scanned PDF documents cannot currently be processed without OCR.
- Dense semantic retrieval occasionally ranks irrelevant chunks above relevant examination schedules.
- Citation validation verifies citation structure and source references but does not independently guarantee semantic correctness.
- RAG generation consumes more API tokens than the baseline.
- Cross-domain PDF testing remains pending.
- External user feedback and project owner validation remain pending.
- Public application usage is subject to hosting resources and Groq API limits.

## 11. GitHub Commit Evidence

- Day 8: `188b770` — Document chunking implementation and verification.
- Day 9: `877818b` — Token-based chunking and document embeddings.
- Day 11: `a99bb01` — End-to-end RAG pipeline and evaluation.
- Day 12: `e0d728c` — Streamlit RAG chatbot with citations and performance metrics.
- Day 13: `0f6e022` — Dynamic PDF upload and document-specific RAG with session isolation.
- Day 14: `27073ed` — Cloud deployment preparation.

## 12. Week 3 Objectives

- Demonstrate the deployed application to real users.
- Collect structured user feedback.
- Test PDFs from domains outside university documents.
- Improve retrieval accuracy through hybrid search or reranking.
- Investigate OCR support for scanned documents.
- Expand the evaluation dataset.
- Improve application reliability and usability.

## 13. Conclusion

Week 2 successfully transformed the initial baseline system into a deployed RAG application with semantic retrieval, document-grounded generation, supporting citations and dynamic PDF processing.

The application is now accessible through a public URL and ready for external user testing. The next phase will focus on retrieval quality, document coverage and real-world user validation.