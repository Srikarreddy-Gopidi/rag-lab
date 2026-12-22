"""Build the index: corpus → clean → chunk → dedup → embed → index/.
Run again whenever the corpus, the chunking or the model changes.

    python -m scripts.build_index
"""
import time

import numpy as np
from sentence_transformers import SentenceTransformer

from rag.chunking import chunk_doc, dedup, embed_text
from rag.config import FOLDERS, INDEX_DIR, MAX_SIZE, MODEL_NAME
from rag.index import save_index
from rag.load import load_docs

if __name__ == "__main__":
    docs = load_docs(FOLDERS)
    chunks = [r for d in docs for r in chunk_doc(d, MAX_SIZE)]
    print(f"{len(docs)} docs → {len(chunks)} chunks")

    unique = dedup(chunks)
    print(f"removed {len(chunks) - len(unique)} duplicate chunks → {len(unique)}")

    model = SentenceTransformer(MODEL_NAME)
    t0 = time.time()
    emb = model.encode([embed_text(c) for c in unique], batch_size=64,
                       normalize_embeddings=True, convert_to_numpy=True)
    print(f"encoded {emb.shape} in {time.time() - t0:.1f}s")

    norms = np.linalg.norm(emb.astype(np.float64), axis=1)
    print("lengths: min", norms.min().round(4), " max", norms.max().round(4))

    meta = {"model": MODEL_NAME, "max_size": MAX_SIZE, "folders": FOLDERS,
            "count": len(unique), "dim": int(emb.shape[1])}
    save_index(emb, unique, meta)
    print("saved to", INDEX_DIR)
