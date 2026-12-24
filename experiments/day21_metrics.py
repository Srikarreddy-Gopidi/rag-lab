from tqdm import tqdm

from evals.metrics import mean, precision_at_k, recall_at_k, reciprocal_rank
from experiments.day20_dense import dense_search
from experiments.day20_sparse import sparse_search
from rag.hybrid import merge
from rag.rerank import rerank
from rag.scifact import load_scifact


def evaluate(results, answers):
    """Average each metric over all the claims."""
    return {
        "recall@10": mean([recall_at_k(results[q], answers[q], 10) for q in answers]),
        "recall@20": mean([recall_at_k(results[q], answers[q], 20) for q in answers]),
        "prec@10": mean([precision_at_k(results[q], answers[q], 10) for q in answers]),
        "MRR@10": mean([reciprocal_rank(results[q][:10], answers[q]) for q in answers]),
    }


if __name__ == "__main__":
    docs, questions, answers = load_scifact()
    dense = dense_search(docs, questions)
    sparse = sparse_search(docs, questions)
    hybrid = {q: merge([dense[q], sparse[q]]) for q in questions}
    reranked = {q: rerank(text, hybrid[q][:20], docs)
                for q, text in tqdm(questions.items())}

    searches = {"dense": dense, "sparse": sparse,
                "hybrid": hybrid, "reranked": reranked}
    for name, results in searches.items():
        scores = evaluate(results, answers)
        print(f"{name:<10}", "  ".join(f"{m} {s:.3f}" for m, s in scores.items()))