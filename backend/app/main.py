from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.routes.chat import router as chat_router
from app.services.vector_store import get_chroma_collection

app = FastAPI(
    title="FinBase Hybrid RAG Customer Support API",
    description="AI-powered FinTech Customer Support Assistant with Hybrid Search (ChromaDB + BM25), Cross-Encoder Reranking, and Verified Citations.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[settings.FRONTEND_URL, "http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(chat_router)


@app.get("/")
def health_check():
    collection = get_chroma_collection()
    return {
        "status": "ok",
        "service": "FinBase Hybrid RAG Assistant",
        "indexed_chunks": collection.count(),
        "embedding_model": settings.EMBEDDING_MODEL,
        "reranker_model": settings.RERANKER_MODEL,
        "llm_model": settings.GEMINI_MODEL,
    }
