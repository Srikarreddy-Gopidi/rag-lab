"""Recall WITH a filter: does pgvector's HNSW index still find the true top 5
among the chunks that pass the filter?

    python -m experiments.day19_filtered_recall
"""
import numpy as np

from experiments.common import questions
from experiments.pg import connect, pg_search
from rag.index import load_index
from rag.retrieve import embed_question

K = 5
FILTERS = ["day1-14/", "day15/", "day16/"]


def true_filtered_top(q_vec, emb, records, prefix):
    """Exact answer: score every chunk, keep only those that pass the filter, take the top K."""
    allowed = np.array([r["source"].startswith(prefix) for r in records])
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        scores = emb @ q_vec
    scores[~allowed] = -np.inf                       # filtered-out chunks can never win
    return set(np.argsort(scores)[::-1][:K].tolist())


if __name__ == "__main__":
    emb, records, _ = load_index()
    conn = connect()
    conn.execute("""
        CREATE INDEX IF NOT EXISTS chunks_hnsw
        ON chunks USING hnsw (embedding vector_cosine_ops)
        WITH (m = 16, ef_construction = 64)
    """)
    conn.execute("SET enable_seqscan = off")         # force the index (demo only)

    # the exact filtered answer for every (question, filter) pair, computed once
    cases = []
    for q in questions():
        q_vec = embed_question(q)
        for prefix in FILTERS:
            cases.append((q, prefix, true_filtered_top(q_vec, emb, records, prefix)))
    print(f"{len(cases)} cases = {len(questions())} questions x {len(FILTERS)} filters\n")

    print(f"{'ef':>4}  {'iterative':<14} {'avg returned':>12} {'recall@5':>9} {'empty':>6}")
    for ef in [10, 20, 40, 100]:
        conn.execute(f"SET hnsw.ef_search = {ef}")
        for mode in ["off", "relaxed_order"]:
            conn.execute(f"SET hnsw.iterative_scan = {mode}")
            returned, recalls, empty = [], [], 0
            for q, prefix, truth in cases:
                got = {row[0] for row in pg_search(q, k=K, source_prefix=prefix)}
                returned.append(len(got))
                recalls.append(len(got & truth) / K)
                empty += len(got) == 0
            print(f"{ef:>4}  {mode:<14} {np.mean(returned):>12.1f} "
                  f"{np.mean(recalls):>9.2f} {empty:>6}")