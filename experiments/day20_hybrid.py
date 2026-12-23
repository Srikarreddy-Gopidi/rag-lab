from experiments.day20_dense import dense_search, hit_at_k
from experiments.day20_sparse import sparse_search
from rag.hybrid import merge
from rag.scifact import load_scifact


def found(results, answers, k=10):
    """The claims with a correct doc in the top k."""
    return {q for q in answers if set(results[q][:k]) & answers[q]}


if __name__ == "__main__":
    docs, questions, answers = load_scifact()
    dense = dense_search(docs, questions)
    sparse = sparse_search(docs, questions)
    hybrid = {q: merge([dense[q], sparse[q]]) for q in questions}

    print("          dense  sparse  hybrid")
    for k in (1, 5, 10, 100):
        print(f"Hit@{k:<4}  {hit_at_k(dense, answers, k):.3f}  "
              f"{hit_at_k(sparse, answers, k):.3f}   "
              f"{hit_at_k(hybrid, answers, k):.3f}")

    d, s, h = (found(r, answers) for r in (dense, sparse, hybrid))
    print("\nonly dense had it,  hybrid kept:", len((d - s) & h), "of", len(d - s))
    print("only sparse had it, hybrid kept:", len((s - d) & h), "of", len(s - d))
    print("both had it,        hybrid kept:", len(d & s & h), "of", len(d & s))
    print("neither had it,     hybrid found:", len(h - d - s))