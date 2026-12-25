# FinBase AI Customer Support Assistant (Hybrid RAG)

An AI-powered FinTech Customer Support Assistant built for the **ARTH Python Full Stack Developer Assignment**. It implements a **Two-Stage Hybrid Retrieval Pipeline** combining exact NumPy cosine similarity, BM25 keyword search, Reciprocal Rank Fusion (RRF), Cross-Encoder reranking, a two-layer abstention defense, and backend-bound source citations.

## Architecture
1. **Dual-Engine Ingestion (`PyMuPDF` + `pdfplumber`)**: Extracts narrative text and converts financial tables into structured Markdown across all 6 FinBase PDFs (`sample_1.pdf`?`sample_6.pdf`).
2. **Section-Aware Chunking**: Preserves active section headings, page numbers, product category, and effective dates (`2026-10-01`).
3. **Hybrid Retrieval + RRF**: Fuses dense semantic embeddings (`all-MiniLM-L6-v2`) with sparse BM25 (`BM25Okapi`) via Reciprocal Rank Fusion.
4. **Cross-Encoder Reranker & Two-Layer Abstention**: Re-scores candidates using `cross-encoder/ms-marco-MiniLM-L-6-v2`. Queries below `RELEVANCE_THRESHOLD` (`0.85`) short-circuit without calling the LLM; Gemini (`gemini-3.5-flash-lite`) catches near-miss queries via strict grounding.
5. **Verified Citations**: Constructed strictly from retrieved chunk metadata.

## Evaluation Benchmark (`backend/app/evaluation/evaluate.py`)
- **Dataset**: 10 queries (8 answerable across all 6 PDFs + 2 unanswerable out-of-scope queries)
- **Retrieval Quality (`HYBRID + Rerank`)**: `Hit@3: 100.00%` | `Precision@3: 1.00` | `MRR: 1.000`
- **Abstention Calibration**: Initial threshold (`0.15`) yielded `0.00%` Layer-1 abstention; calibrated threshold (`0.85`) blocks out-of-scope car loan queries (`0.6561`) while Layer-2 grounding handles near-miss home loan queries (`0.9725`).

## Setup Instructions
- **Backend**: `cd backend`, activate `venv`, `pip install -r requirements.txt`, set `GEMINI_API_KEY` & `RELEVANCE_THRESHOLD=0.85` in `.env`, build indexes, and run `uvicorn app.main:app --reload`.
- **Frontend**: `cd frontend`, `npm install`, `npm run dev`.

## API Endpoints
- `GET /` ? Health check & indexed chunk count
- `POST /api/chat` ? Ask a question (`{"question": "...", "conversation_id": "..."}`)
- `DELETE /api/chat/{conversation_id}` ? Reset conversation memory
