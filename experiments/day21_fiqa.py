from evals.metrics import recall_at_k
from experiments.day20_dense import CACHE, dense_search
from experiments.day20_sparse import sparse_search
from experiments.day21_metrics import evaluate
from rag.hybrid import merge
from rag.scifact import load_beir

if __name__ == "__main__":
    docs, questions, answers = load_beir("fiqa")
    labels = sum(len(a) for a in answers.values())
    print("documents:", len(docs), " questions:", len(questions), " labels:", labels)

    dense = dense_search(docs, questions, cache=CACHE.with_name("fiqa_dense.npy"))
    sparse = sparse_search(docs, questions)
    c60 = {q: merge([dense[q], sparse[q]], c=60) for q in questions}
    c20 = {q: merge([dense[q], sparse[q]], c=20) for q in questions}

    searches = {"dense": dense, "sparse": sparse,
                "hybrid 60": c60, "hybrid 20": c20}
    for name, results in searches.items():
        scores = evaluate(results, answers)
        print(f"{name:<10}", "  ".join(f"{m} {s:.3f}" for m, s in scores.items()))

    gaps = [recall_at_k(c20[q], answers[q], 20) - recall_at_k(c60[q], answers[q], 20)
            for q in answers]
    print("c=20 vs c=60: better", sum(g > 0 for g in gaps),
          " worse", sum(g < 0 for g in gaps), " same", sum(g == 0 for g in gaps))