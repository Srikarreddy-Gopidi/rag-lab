"""Day 19, step 1: put the chunks into a Postgres table, one row per chunk.

    python -m experiments.day19_load_pg
"""
from experiments.pg import connect
from rag.index import load_index

if __name__ == "__main__":
    emb, records, meta = load_index()
    conn = connect()

    conn.execute("DROP TABLE IF EXISTS chunks")          # safe to rerun
    conn.execute(f"""
        CREATE TABLE chunks (
            id        integer PRIMARY KEY,               -- row number in embeddings.npy
            source    text,
            heading   text,
            body      text,
            embedding vector({meta["dim"]})
        )
    """)
    with conn.cursor() as cur:
        cur.executemany(
            "INSERT INTO chunks (id, source, heading, body, embedding) VALUES (%s, %s, %s, %s, %s)",
            [(i, r["source"], r.get("heading"), r["text"], emb[i]) for i, r in enumerate(records)],
        )

    print("rows in table:", conn.execute("SELECT count(*) FROM chunks").fetchone()[0])
    for row in conn.execute("SELECT id, source, left(body, 60) FROM chunks ORDER BY id LIMIT 3"):
        print(row)
