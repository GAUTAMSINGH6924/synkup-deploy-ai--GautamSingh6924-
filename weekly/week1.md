# Week 1 — Internship Progress Report

**Internship:** synKup 30-Day AI Engineer Internship
**Track:** RETRIEVE (RAG)
**Project:** Campus AI Document Assistant
**Reporting Period:** 24–30 November 2026

## 1. Problem Statement

University students frequently need information regarding examination schedules, tuition fees, academic regulations and notices. Finding this information manually across multiple PDF documents can be time-consuming.

The proposed application aims to provide accurate answers using official university documents, supported by document and page-level citations.

## 2. Project Owner

The class representative was identified as the project owner and potential end user. Additional question validation and feedback remain pending.

## 3. Work Completed

### Day 1 — Project Setup

- Created a public GitHub repository.
- Defined the problem statement and project scope.
- Identified the project owner.
- Established privacy and credential protection rules.

### Day 2 — Dataset Preparation

- Collected five university PDF documents.
- Prepared five initial evaluation questions.
- Recorded expected answers and source references.

### Day 3 — API Integration

- Tested Gemini API integration.
- Encountered API availability and model-related errors.
- Successfully integrated the Groq API.
- Selected openai/gpt-oss-120b as the baseline model.

### Day 4 — Baseline Evaluation

- Developed an automated evaluation script.
- Tested five questions without document retrieval.
- Recorded responses, token consumption and latency.

### Day 5 — Additional Evaluation

- Prepared two additional university-specific questions with AI assistance.
- Successfully executed both API calls.
- Expanded the project scope to include user-uploaded PDFs.

### Day 6 — PDF Ingestion

- Implemented PDF text extraction using PyMuPDF.
- Processed five documents containing 59 pages.
- Extracted text from 45 pages.
- Preserved document names and page numbers.
- Stored extracted content in structured JSON format.
- Verified selected expected answers using extracted document content.

## 4. Baseline Evaluation Results

| Metric | Result |
|---|---:|
| Questions tested | 7 |
| Successful API calls | 7 |
| Correct answers | 0 |
| Abstained answers | 6 |
| Incorrect answers | 1 |
| Baseline accuracy | 0% |
| Total tokens consumed | 4,269 |
| Answers with document citations | 0 |

The standalone LLM could not reliably answer university-specific questions without access to the relevant documents. These results establish an initial baseline for future RAG evaluation.

## 5. PDF Ingestion Results

| Metric | Result |
|---|---:|
| Documents processed | 5 |
| Total pages | 59 |
| Pages with extracted text | 45 |
| Pages without extracted text | 14 |
| Text extraction coverage | 76.27% |

Selected extracted information was verified, including examination timing, tuition fees and summer training duration.

## 6. Challenges and Learnings

- Standalone LLMs have limitations when answering institution-specific questions.
- Some PDF documents contain no directly extractable text.
- OCR may be required for scanned documents.
- Exact keyword matching is sensitive to differences in number and time formatting.
- Page-level metadata is essential for reliable citations.
- Private documents and API credentials must not be committed to public repositories.

## 7. Planned Application Features

- University document knowledge base.
- User-uploaded PDF support.
- Semantic document retrieval.
- Document and page-level citations.
- Abstention when supporting information is unavailable.
- Interactive user interface.
- OCR support for scanned documents.

## 8. Week 2 Plan

- Implement document chunking.
- Generate text embeddings.
- Build a vector index.
- Implement relevant document retrieval.
- Integrate retrieval with the Groq LLM.
- Compare RAG results against the baseline.
- Develop an initial PDF upload interface.
- Prepare a working prototype demonstration.

## 9. Outstanding Items

- Project owner feedback and validation.
- OCR implementation for 14 pages without extractable text.
- Further validation of extracted tables.
- Larger evaluation dataset.
- End-to-end RAG implementation.

## 10. AI Assistance Disclosure

ChatGPT was used for technical guidance, code development, debugging, documentation and evaluation assistance. Python scripts were executed locally, and the reported experimental metrics are based on actual execution results.

## 11. Conclusion

Week 1 established the project foundation, initial evaluation baseline and PDF ingestion pipeline. Week 2 will focus on implementing document retrieval and building a functional RAG-based question-answering system.