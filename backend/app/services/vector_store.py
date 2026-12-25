import pickle
import re
from pathlib import Path
from typing import List, Dict, Any
import numpy as np
from rank_bm25 import BM25Okapi

from app.config import settings
from app.services.embeddings import get_embedder

INDEX_PATH = Path(settings.VECTOR_DB_PATH) / "hybrid_index.pkl"


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-zA-Z0-9₹%.+\-]+", text.lower())


def get_chroma_collection():
    """Lightweight stub so main.py health check reports indexed chunk count."""
    class _StoreStats:
        def count(self) -> int:
            if not INDEX_PATH.exists():
                return 0
            with open(INDEX_PATH, "rb") as f:
                return len(pickle.load(f)["ids"])
    return _StoreStats()


def build_indexes(chunks: List[Dict[str, Any]], force_rebuild: bool = False) -> int:
    """Index chunks into a single persistent NumPy (dense) + BM25 (sparse) file."""
    if not force_rebuild and INDEX_PATH.exists():
        with open(INDEX_PATH, "rb") as f:
            data = pickle.load(f)
        print(f"Indexes already exist ({len(data['ids'])} chunks). Skipping rebuild.")
        return len(data["ids"])

    embedder = get_embedder()
    texts = [c["text"] for c in chunks]
    ids = [c["id"] for c in chunks]
    metadatas = [c["metadata"] for c in chunks]

    print(f"Generating embeddings for {len(chunks)} chunks...")
    vectors = embedder.encode(texts, show_progress_bar=True, normalize_embeddings=True)
    vectors = np.asarray(vectors, dtype=np.float32)

    tokenized_corpus = [_tokenize(t) for t in texts]
    bm25 = BM25Okapi(tokenized_corpus)

    payload = {
        "vectors": vectors,
        "bm25": bm25,
        "ids": ids,
        "documents": texts,
        "metadatas": metadatas,
    }
    INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(INDEX_PATH, "wb") as f:
        pickle.dump(payload, f)

    print(f"Indexed {len(chunks)} chunks into NumPy + BM25 store ({INDEX_PATH}).")
    return len(chunks)
