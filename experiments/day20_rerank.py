import time

from experiments.day20_dense import dense_search, hit_at_k
from experiments.day20_sparse import sparse_search
from rag.hybrid import merge
from rag.rerank import get_model, rerank
from rag.scifact import load_scifact
from tqdm import tqdm

TOP = 20

if __name__ == "__main__":
    docs, questions, answers = load_scifact()
    dense = dense_search(docs, questions)
    sparse = sparse_search(docs, questions)
    hybrid = {q: merge([dense[q], sparse[q]]) for q in questions}

    get_model()                      # load first, so it isn't timed
    start = time.time()
    reranked = {q: rerank(text, hybrid[q][:TOP], docs)
                for q, text in tqdm(questions.items())}
    seconds = time.time() - start

    print("         hybrid  reranked")
    for k in (1, 5, 10, 20):
        print(f"Hit@{k:<3}  {hit_at_k(hybrid, answers, k):.3f}   "
              f"{hit_at_k(reranked, answers, k):.3f}")
    print(f"\n{1000 * seconds / len(questions):.0f} ms per question")