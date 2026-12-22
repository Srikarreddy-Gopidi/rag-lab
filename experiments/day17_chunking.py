"""Day 17: compare fixed-size, recursive and heading-aware chunking on the corpus.

    python -m experiments.day17_chunking
"""
import random

from rag.chunking import chunk_doc, fixed_chunks, recursive_chunks
from rag.config import FOLDERS, MAX_SIZE
from rag.load import load_docs


def stats(name, chunks):
    sizes = [len(c) for c in chunks]
    print(f"{name:<22} {len(chunks):>4} chunks   min {min(sizes):>3}  max {max(sizes):>3}  "
          f"avg {sum(sizes) // len(sizes)}")


if __name__ == "__main__":
    docs = load_docs(FOLDERS)
    print(len(docs), "docs\n")

    fixed = [t for d in docs for t in fixed_chunks(d["text"], MAX_SIZE, 50)]
    recursive = [t for d in docs for t in recursive_chunks(d["text"], MAX_SIZE)]
    structured = [r["text"] for d in docs for r in chunk_doc(d, MAX_SIZE)]

    stats("fixed 500 / overlap 50", fixed)      # cuts mid-word, mixes topics
    stats("recursive 500", recursive)           # cuts land on blank lines, def, return
    stats("headings + recursive", structured)   # same, and no chunk crosses a heading

    random.seed(0)
    print("\nthree fixed-size chunks, hidden characters visible:")
    for t in random.sample(fixed, 3):
        print("\n---\n" + repr(t))
