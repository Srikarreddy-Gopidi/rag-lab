from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from rag.scifact import load_scifact
import torch

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CACHE = Path(__file__).resolve().parent.parent / "index" / "scifact_dense.npy"


def encode_docs(model, texts, cache, size=5000):
    """Encode in pieces, saving each one, so a crash never loses finished work."""
    cache.parent.mkdir(exist_ok=True)
    pieces = []
    for start in range(0, len(texts), size):
        piece = cache.with_name(f"{cache.stem}_part{start}.npy")
        if not piece.exists():
            print(f"encoding from {start} of {len(texts)}")
            np.save(piece, model.encode(texts[start:start + size], batch_size=64,
                                        normalize_embeddings=True,
                                        show_progress_bar=True))
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()      # hand unused GPU memory back
        pieces.append(piece)

    vecs = np.concatenate([np.load(p) for p in pieces])
    np.save(cache, vecs)
    for p in pieces:
        p.unlink()                           # the full file replaces them
    return vecs

def dense_search(docs, questions, k=100, cache=CACHE):
    """Return {question id: [best doc id, second best, ...]}"""
    model = SentenceTransformer(MODEL, device="cpu")
    doc_ids = list(docs)
    q_ids = list(questions)

    if cache.exists():
        doc_vecs = np.load(cache)
    else:
        doc_vecs = encode_docs(model, list(docs.values()), cache)
    assert len(doc_vecs) == len(doc_ids)

    q_vecs = model.encode(list(questions.values()), normalize_embeddings=True)
    with np.errstate(all="ignore"):          # the false Mac matmul warnings
        scores = q_vecs @ doc_vecs.T
    assert not np.isnan(scores).any()
    print("scores shape:", scores.shape)

    top = np.argsort(-scores, axis=1)[:, :k]
    return {q: [doc_ids[i] for i in row] for q, row in zip(q_ids, top)}


def hit_at_k(results, answers, k):
    """Share of questions with at least one correct doc in the top k."""
    hits = [bool(set(results[q][:k]) & answers[q]) for q in answers]
    return sum(hits) / len(hits)


if __name__ == "__main__":
    docs, questions, answers = load_scifact()
    results = dense_search(docs, questions)
    for k in (1, 5, 10, 100):
        print(f"Hit@{k}: {hit_at_k(results, answers, k):.3f}")