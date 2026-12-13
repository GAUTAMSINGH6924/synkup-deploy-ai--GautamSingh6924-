# Technical Interview Preparation

## Architecture

The application uses a selected-document RAG pipeline: load embeddings and metadata, embed the question, retrieve chunks, construct grounded context, call Groq, and structurally validate citations. Uploads are isolated into a temporary session index.

## Embeddings and cosine similarity

Documents and questions use `all-MiniLM-L6-v2`, producing 384-dimensional normalized embeddings. Retrieval computes the dot product of normalized vectors, equivalent to cosine similarity.

## Chunking

Uploaded PDFs are chunked with token-aware windows, overlap and model token-limit checks. Punctuation-only text and normalized duplicate chunks are excluded. University metadata is filtered for low-alphanumeric chunks at retrieval time.

## Dense and hybrid retrieval

Dense retrieval ranks by cosine similarity. BM25 provides lexical term-frequency ranking. Reciprocal Rank Fusion combines dense and lexical ranks with `1/(60+rank)` contributions, preserving document/page/chunk metadata.

## RAG and abstention

The prompt requires evidence-only answers, source identifiers and the exact abstention response when evidence is insufficient. Ambiguous questions may trigger clarification.

## Citations

Structural validation checks normalized citations, source resolution and finish reason. It does not prove semantic factual correctness; manual review is separate.

## OCR

PyMuPDF detects low-text pages and can use Tesseract OCR. OCR is limited to 20 pages, uses a 150 DPI level, preserves original page numbers and fails gracefully when executable/data is unavailable.

## Evaluation

Retrieval metrics include Hit@1/3/5/10 and MRR. Answer evaluation requires separate manual/API review. Historical results are preserved separately from new pending metrics.

## Deployment

The app uses a local processed index when available and a deployment index otherwise. Streamlit Community Cloud needs `GROQ_API_KEY`, `GROQ_MODEL`, `packages.txt`, and the deployment index. Uploaded PDFs and feedback are not written to permanent storage.
