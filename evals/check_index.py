"""Check that the three index files agree, and list duplicate texts.

    python -m evals.check_index
"""
from collections import Counter

from rag.config import INDEX_DIR
from rag.index import load_index

if __name__ == "__main__":
    emb, chunks, meta = load_index()        # asserts the counts match
    print("meta:", meta)
    print("loaded:", emb.shape, "and", len(chunks), "records")
    print(f"embeddings.npy: {(INDEX_DIR / 'embeddings.npy').stat().st_size / 1024:.0f} KB")

    counts = Counter(c["text"] for c in chunks)
    dups = {t: n for t, n in counts.items() if n > 1}
    print(f"\nduplicate texts left: {len(dups)}")

    with_copies = [c for c in chunks if c.get("also_in")]
    print(f"records with copies elsewhere: {len(with_copies)}")
    for c in with_copies[:5]:
        print(f"  {c['id']:<34} also_in: {c['also_in']}")
