from evals.metrics import mean, recall_at_k
from experiments.day20_dense import dense_search
from experiments.day20_sparse import sparse_search
from rag.hybrid import merge
from rag.scifact import load_scifact


def search_both(split):
    docs, questions, answers = load_scifact(split)
    return dense_search(docs, questions), sparse_search(docs, questions), answers


def score(dense, sparse, answers, c):
    return mean([recall_at_k(merge([dense[q], sparse[q]], c=c), answers[q], 20)
                 for q in answers])


if __name__ == "__main__":
    train = search_both("train")
    print("train claims:", len(train[2]))
    results = {c: score(*train, c) for c in (1, 5, 10, 20, 60, 100, 200)}
    for c, s in results.items():
        print(f"c={c:<4} recall@20 {s:.3f}")

    best = max(results, key=results.get)
    print("\nwinner on train: c =", best)

    test = search_both("test")
    print(f"test, c={best}: {score(*test, best):.3f}")
    print(f"test, c=60: {score(*test, 60):.3f}")