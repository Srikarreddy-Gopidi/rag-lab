"""Day 17: check that every chunk fits the embedding model's token limit.

    python -m experiments.day17_tokens
"""
from sentence_transformers import SentenceTransformer

from rag.chunking import chunk_doc, embed_text
from rag.config import FOLDERS, MAX_SIZE, MODEL_NAME
from rag.load import load_docs

if __name__ == "__main__":
    model = SentenceTransformer(MODEL_NAME)
    tok, limit = model.tokenizer, model.max_seq_length
    print("model limit:", limit, "tokens")

    chunks = [r for d in load_docs(FOLDERS) for r in chunk_doc(d, MAX_SIZE)]
    counts = [len(tok(embed_text(c))["input_ids"]) for c in chunks]

    buckets = {}
    for n in counts:
        b = (n // 32) * 32
        buckets[b] = buckets.get(b, 0) + 1
    for b in sorted(buckets):
        print(f"{b:>4}-{b + 31:<4} {'#' * buckets[b]} {buckets[b]}")

    over = [(n, c["id"]) for n, c in zip(counts, chunks) if n > limit]
    print(f"\nchunks over {limit}: {len(over)} of {len(chunks)}")
    chars = sum(len(embed_text(c)) for c in chunks)
    print(f"average chars per token: {chars / sum(counts):.2f}")
