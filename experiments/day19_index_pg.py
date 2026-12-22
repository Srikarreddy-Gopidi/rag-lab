"""Day 19, step 3: an HNSW index inside Postgres, and the filter trap.

    python -m experiments.day19_index_pg
"""
from experiments.pg import connect, pg_search
from rag.retrieve import embed_question

if __name__ == "__main__":
    conn = connect()
    conn.execute("""
        CREATE INDEX IF NOT EXISTS chunks_hnsw
        ON chunks USING hnsw (embedding vector_cosine_ops)
        WITH (m = 16, ef_construction = 64)
    """)
    # The table is so small that Postgres would rather check every row.
    # Force the index so we can see how it behaves (demo only, never in a real app).
    conn.execute("SET enable_seqscan = off")

    question = "How does BPE merge the most frequent pair?"
    q = embed_question(question)
    plan = conn.execute("EXPLAIN SELECT id FROM chunks ORDER BY embedding <=> %s LIMIT 5", [q]).fetchall()
    print("plan:", plan[1][0] if len(plan) > 1 else plan[0][0])

    for ef in [10, 40]:
        conn.execute(f"SET hnsw.ef_search = {ef}")
        for mode in ["off", "relaxed_order"]:
            conn.execute(f"SET hnsw.iterative_scan = {mode}")
            rows = pg_search(question, source_prefix="day1-14/")
            scores = [round(r[2], 3) for r in rows]
            print(f"ef {ef:2d}, iterative {mode:13s}: {len(rows)} results  {scores}")
