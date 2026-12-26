import math
import pickle
from typing import List, Dict, Any, Optional
import numpy as np

from app.config import settings
from app.services.embeddings import get_embedder, get_reranker
from app.services.vector_store import INDEX_PATH, _tokenize

_index_cache = None


def _load_index():
    global _index_cache
    if _index_cache is None:
        if not INDEX_PATH.exists():
            raise FileNotFoundError(
                f"Index not found at {INDEX_PATH}. Run build_indexes() first."
            )
        with open(INDEX_PATH, "rb") as f:
            _index_cache = pickle.load(f)
    return _index_cache


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def hybrid_retrieve(
    query: str,
    top_k_retrieve: int = settings.TOP_K_RETRIEVE,
    top_k_rerank: int = settings.TOP_K_RERANK,
    category_filter: Optional[str] = None,
    use_reranker: bool = True,
    mode: str = "hybrid",
) -> List[Dict[str, Any]]:
    data = _load_index()
    vectors = data["vectors"]
    ids = data["ids"]
    docs = data["documents"]
    metas = data["metadatas"]

    # Stage 1A: Exact Dense Cosine Search (NumPy dot product on normalized vectors)
    embedder = get_embedder()
    q_vec = np.asarray(embedder.encode([query], normalize_embeddings=True)[0], dtype=np.float32)
    sim_scores = vectors @ q_vec
    dense_order = np.argsort(-sim_scores)

    candidates: Dict[str, Dict[str, Any]] = {}
    rrf_scores: Dict[str, float] = {}
    k_rrf = 60

    added = 0
    for idx in dense_order:
        if added >= top_k_retrieve:
            break
        if category_filter and metas[idx].get("category") != category_filter:
            continue
        cid = ids[idx]
        candidates[cid] = {"id": cid, "text": docs[idx], "metadata": metas[idx]}
        rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (k_rrf + added + 1)
        added += 1

    # Stage 1B: Sparse BM25 Search (only in hybrid mode)
    if mode == "hybrid":
        bm25_scores = data["bm25"].get_scores(_tokenize(query))
        bm25_order = np.argsort(-bm25_scores)
        added = 0
        for idx in bm25_order:
            if added >= top_k_retrieve:
                break
            if category_filter and metas[idx].get("category") != category_filter:
                continue
            cid = ids[idx]
            if cid not in candidates:
                candidates[cid] = {"id": cid, "text": docs[idx], "metadata": metas[idx]}
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (k_rrf + added + 1)
            added += 1

    fused = sorted(
        candidates.values(),
        key=lambda c: rrf_scores.get(c["id"], 0.0),
        reverse=True,
    )[: top_k_retrieve * 2]

    if not fused:
        return []

    # Stage 2: Cross-Encoder Reranking
    if False and use_reranker:
        reranker = get_reranker()
        pairs = [(query, c["text"]) for c in fused]
        raw_scores = reranker.predict(pairs)
        for c, s in zip(fused, raw_scores):
            c["raw_score"] = float(s)
            c["score"] = round(_sigmoid(float(s)), 4)
        fused.sort(key=lambda x: x["score"], reverse=True)
    else:
        max_rrf = max(rrf_scores.values()) or 1.0
        for c in fused:
            c["score"] = round(rrf_scores.get(c["id"], 0.0) / max_rrf, 4)

    return fused[:top_k_rerank]
