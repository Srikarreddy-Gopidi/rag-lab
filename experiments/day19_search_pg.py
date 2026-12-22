"""Day 19, step 2: search in Postgres (no index yet = exact), compare with NumPy, try a filter.

    python -m experiments.day19_search_pg
"""
import numpy as np

from experiments.pg import pg_search
from rag.index import load_index
from rag.retrieve import embed_question

if __name__ == "__main__":
    emb, _, _ = load_index()
    question = "Why was my git push rejected, and what should I do?"
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        numpy_ids = [int(i) for i in np.argsort(emb @ embed_question(question))[::-1][:5]]
    pg_rows = pg_search(question)
    print("numpy ids:", numpy_ids)
    print("pg ids:   ", [row[0] for row in pg_rows])
    for row in pg_rows:
        print(f"  {row[2]:.3f}  {row[1]}")

    # a filter that disagrees with the natural top 5: BPE question, model files only
    question = "How does BPE merge the most frequent pair?"
    for prefix in [None, "day1-14/"]:
        print(f"\nfilter = {prefix}")
        for row in pg_search(question, source_prefix=prefix):
            print(f"  {row[2]:.3f}  {row[1]}")
