from experiments.day20_dense import dense_search, hit_at_k
from rag.bm25 import BM25
from rag.scifact import load_scifact


def sparse_search(docs, questions, k=100):
    """Return {question id: [best doc id, second best, ...]}"""
    bm25 = BM25(docs)
    return {q: [doc_id for doc_id, score in bm25.search(text, k)]
            for q, text in questions.items()}


if __name__ == "__main__":
    docs, questions, answers = load_scifact()
    dense = dense_search(docs, questions)
    sparse = sparse_search(docs, questions)

    print("          dense  sparse")
    for k in (1, 5, 10, 100):
        print(f"Hit@{k:<4}  {hit_at_k(dense, answers, k):.3f}  "
              f"{hit_at_k(sparse, answers, k):.3f}")

    # which claims does each searcher get right in its top 10?
    d = {q for q in answers if set(dense[q][:10]) & answers[q]}
    s = {q for q in answers if set(sparse[q][:10]) & answers[q]}
    print("\nboth found it:   ", len(d & s))
    print("only dense:      ", len(d - s))
    print("only sparse:     ", len(s - d))
    print("neither found it:", len(answers) - len(d | s))