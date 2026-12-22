"""Day 19: HNSW with FAISS, at several ef sizes, compared with exact search.

    python -m experiments.day19_hnsw
"""
import faiss
import numpy as np

from experiments.common import exact_top, load_index, load_model, questions

if __name__ == "__main__":
    emb, _, meta = load_index()
    emb = emb.astype("float32")
    q_vecs = load_model().encode(questions(), normalize_embeddings=True).astype("float32")

    index = faiss.IndexHNSWFlat(meta["dim"], 16, faiss.METRIC_INNER_PRODUCT)   # M = 16 friends
    index.add(emb)
    print("top layer number:", index.hnsw.max_level)

    exact = exact_top(q_vecs, emb)
    for ef in [5, 10, 20, 50]:
        index.hnsw.efSearch = ef                    # size of the candidate notepad
        faiss.cvar.hnsw_stats.reset()
        _, hnsw_top = index.search(q_vecs, 5)
        dots = faiss.cvar.hnsw_stats.ndis / len(q_vecs)
        found = [len(set(e) & set(h)) for e, h in zip(exact, hnsw_top)]
        print(f"ef {ef:2d}: found {np.mean(found):.1f} / 5, avg {dots:.0f} dot products")
