# Campus AI Document Assistant

Campus AI Document Assistant is a Streamlit RAG application for Panjab University documents and user-uploaded PDFs.

## Features

- Dense cosine-similarity retrieval with `all-MiniLM-L6-v2`
- Dense retrieval is the default; optional BM25 lexical retrieval is combined by reciprocal rank fusion
- University-document and uploaded-PDF collection isolation
- Page and chunk citations with structural citation validation
- OCR fallback for scanned and mixed-content PDFs
- Session-only anonymous feedback and CSV export
- Session query limits and no permanent upload storage
- Local deployment index fallback and deployment index fallback

## Run locally

```powershell
Set-Location C:\Synkup
.\.venv\Scripts\Activate.ps1
python -m streamlit run app.py
```

Set `GROQ_API_KEY` and `GROQ_MODEL` in `.env` or Streamlit secrets. Never commit secrets.

## Streamlit Community Cloud deployment

1. Push the repository and open Streamlit Community Cloud.
2. Set the main file to `app.py`.
3. Add `GROQ_API_KEY` and `GROQ_MODEL` as secrets.
4. Keep `data/deployment/` in the repository; it is the fallback index.
5. `packages.txt` requests Tesseract OCR and English language data.
6. Do not upload private documents or secrets.
7. The live application must be manually smoke-tested after deployment.

## Evaluation

- `experiments/day15_cross_domain_results.csv`: cross-domain retrieval tests
- `experiments/day16_ocr_results.csv`: OCR test evidence
- `experiments/day19_evaluation_dataset.csv`: 30-row expanded evaluation dataset
- `experiments/day20_dense_vs_hybrid_retrieval.csv`: retrieval-only dense/hybrid comparison
- `experiments/day20_original7_dense.csv`: original seven-question dense retrieval verification
- `experiments/day20_original7_hybrid.csv`: original seven-question hybrid retrieval verification
- `experiments/historical_backup/`: protected copies of historical CSV results

Groq answer evaluation and external user feedback remain pending approval/availability.