"""The index on disk: embeddings.npy + chunks.jsonl + meta.json, matched by row position."""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from rag.config import INDEX_DIR


def save_index(emb: np.ndarray, chunks: list[dict], meta: dict, out: Path = INDEX_DIR):
    assert emb.shape[0] == len(chunks), "vectors and chunks are out of step!"
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "embeddings.npy", emb)
    with open(out / "chunks.jsonl", "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


@lru_cache(maxsize=1)
def load_index(out: Path = INDEX_DIR):
    """Load once per run. Returns (embeddings, records, meta)."""
    if not (out / "meta.json").exists():
        raise FileNotFoundError(f"No index in {out}. Run: python -m scripts.build_index")
    emb = np.load(out / "embeddings.npy")
    with open(out / "chunks.jsonl", encoding="utf-8") as f:
        records = [json.loads(line) for line in f]
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert emb.shape[0] == len(records) == meta["count"], "index files don't match, rebuild the index"
    return emb, records, meta


@lru_cache(maxsize=1)
def load_model():
    """The embedding model named in meta.json, so questions and chunks always match."""
    from sentence_transformers import SentenceTransformer
    _, _, meta = load_index()
    return SentenceTransformer(meta["model"])
