from functools import lru_cache

from sentence_transformers import CrossEncoder

MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"


@lru_cache
def get_model():
    return CrossEncoder(MODEL, device="cpu")


def rerank(question, doc_ids, docs):
    """Read the question with each doc, return the ids best first."""
    pairs = [(question, docs[d]) for d in doc_ids]
    scores = get_model().predict(pairs)
    order = sorted(range(len(doc_ids)), key=lambda i: -scores[i])
    return [doc_ids[i] for i in order]