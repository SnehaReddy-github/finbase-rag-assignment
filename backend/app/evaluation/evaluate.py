import json
from pathlib import Path
from app.config import settings
from app.services.retriever import hybrid_retrieve

TEST_FILE = Path(__file__).parent / "test_questions.json"


def run_benchmark(mode: str, use_reranker: bool, k: int = 3):
    with open(TEST_FILE, "r", encoding="utf-8-sig") as f:
        questions = json.load(f)

    answerable = [q for q in questions if q["answerable"]]
    unanswerable = [q for q in questions if not q["answerable"]]

    hits = 0
    mrr_total = 0.0
    precision_total = 0.0
    abstain_correct = 0

    for item in answerable:
        res = hybrid_retrieve(
            query=item["question"],
            top_k_retrieve=settings.TOP_K_RETRIEVE,
            top_k_rerank=k,
            use_reranker=use_reranker,
            mode=mode,
        )
        sources = [c["metadata"]["source"] for c in res]
        expected = item["expected_source"]

        relevant_count = sum(1 for s in sources if s == expected)
        precision_total += relevant_count / max(len(sources), 1)

        if expected in sources:
            hits += 1
            rank = sources.index(expected) + 1
            mrr_total += 1.0 / rank

    for item in unanswerable:
        res = hybrid_retrieve(
            query=item["question"],
            top_k_retrieve=settings.TOP_K_RETRIEVE,
            top_k_rerank=k,
            use_reranker=use_reranker,
            mode=mode,
        )
        if not res or res[0]["score"] < settings.RELEVANCE_THRESHOLD:
            abstain_correct += 1

    n_ans = len(answerable)
    n_unans = len(unanswerable)
    return {
        "Config": f"{mode.upper()} + {'Rerank' if use_reranker else 'NoRerank'}",
        f"Hit@{k}": f"{hits / n_ans:.2%}",
        f"Precision@{k}": f"{precision_total / n_ans:.2f}",
        "MRR": f"{mrr_total / n_ans:.3f}",
        "Abstention Acc": f"{abstain_correct / max(n_unans, 1):.2%}",
    }


if __name__ == "__main__":
    print("\nRunning FinBase RAG Evaluation Benchmark...", flush=True)
    dense_res = run_benchmark(mode="dense", use_reranker=False, k=3)
    print("Dense finished.", flush=True)
    hybrid_res = run_benchmark(mode="hybrid", use_reranker=True, k=3)
    print("Hybrid finished.\n", flush=True)

    for row in [dense_res, hybrid_res]:
        print(
            f"{row['Config']:20s} | Hit@3: {row['Hit@3']:>7s} | "
            f"Precision@3: {row['Precision@3']:>5s} | MRR: {row['MRR']:>6s} | "
            f"Abstention Acc: {row['Abstention Acc']:>7s}",
            flush=True,
        )
