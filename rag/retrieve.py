"""Exact search: embed the question, score every chunk with one multiply, keep the top k."""
import numpy as np

from rag.index import load_index, load_model


def embed_question(question: str) -> np.ndarray:
    return load_model().encode(question, normalize_embeddings=True)   # (384,), length 1


def retrieve(question: str, k: int = 5) -> list[tuple[float, dict]]:
    """Top k chunks as (score, record), highest score first."""
    emb, records, _ = load_index()
    q_vec = embed_question(question)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):   # false Mac matmul warnings
        scores = emb @ q_vec                                             # (n_chunks,)
    top = np.argsort(scores)[::-1][:k]
    return [(float(scores[i]), records[i]) for i in top]


if __name__ == "__main__":
    for rank, (score, rec) in enumerate(retrieve("Why was my git push rejected?"), start=1):
        print(f"{rank}. {score:.3f}  {rec['source']}  {rec['text'][:60]!r}")
