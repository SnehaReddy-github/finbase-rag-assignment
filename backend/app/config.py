import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

class Settings:
    GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")
    GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
    RERANKER_MODEL: str = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")

    VECTOR_DB_PATH: str = os.getenv("VECTOR_DB_PATH", str(BASE_DIR / "vector_store"))
    BM25_INDEX_PATH: str = os.getenv("BM25_INDEX_PATH", str(BASE_DIR / "vector_store" / "bm25_index.pkl"))
    FRONTEND_URL: str = os.getenv("FRONTEND_URL", "http://localhost:5173")

    CHUNK_SIZE: int = 700
    CHUNK_OVERLAP: int = 120
    TOP_K_RETRIEVE: int = int(os.getenv("TOP_K_RETRIEVE", "8"))
    TOP_K_RERANK: int = int(os.getenv("TOP_K_RERANK", "4"))
    RELEVANCE_THRESHOLD: float = float(os.getenv("RELEVANCE_THRESHOLD", "0.15"))

settings = Settings()

CATEGORY_MAP = {
    "sample_1.pdf": "fixed_deposits_wealth",
    "sample_2.pdf": "payments_upi",
    "sample_3.pdf": "credit_cards",
    "sample_4.pdf": "savings_banking",
    "sample_5.pdf": "personal_loans",
    "sample_6.pdf": "kyc_security",
}
