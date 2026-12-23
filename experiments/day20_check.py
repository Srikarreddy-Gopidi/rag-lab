from tqdm import tqdm

from experiments.day20_dense import dense_search, hit_at_k
from experiments.day20_hybrid import found
from experiments.day20_sparse import sparse_search
from rag.hybrid import merge
from rag.rerank import get_model
from rag.scifact import load_scifact

if __name__ == "__main__":
    docs, questions, answers = load_scifact()
    dense = dense_search(docs, questions)
    sparse = sparse_search(docs, questions)

    print("\n1. Does the 60 in the merge matter?")
    for c in (1, 10, 60, 200):
        h = {q: merge([dense[q], sparse[q]], c=c) for q in questions}
        print(f"c={c:<4} Hit@1 {hit_at_k(h, answers, 1):.3f}  "
              f"Hit@10 {hit_at_k(h, answers, 10):.3f}")

    # read the top 50 once, then reuse those scores for every size
    hybrid = {q: merge([dense[q], sparse[q]]) for q in questions}
    scores = {}
    for q, text in tqdm(questions.items()):
        ids = hybrid[q][:50]
        values = get_model().predict([(text, docs[d]) for d in ids],
                                     show_progress_bar=False)
        scores[q] = dict(zip(ids, values))

    print("\n2. How many should we rerank?")
    for top in (10, 20, 50):
        r = {q: sorted(hybrid[q][:top], key=lambda d: -scores[q][d])
             for q in questions}
        before, after = found(hybrid, answers, 1), found(r, answers, 1)
        print(f"top {top}: Hit@1 {hit_at_k(r, answers, 1):.3f}  "
              f"Hit@10 {hit_at_k(r, answers, 10):.3f}  "
              f"first place: gained {len(after - before)}, "
              f"lost {len(before - after)}")