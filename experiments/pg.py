"""Shared by the pgvector experiments: the connection and a search function.
Needs Postgres with pgvector running, e.g.

    docker run -d --name pgvec -e POSTGRES_HOST_AUTH_METHOD=trust -p 5432:5432 pgvector/pgvector:pg17
"""
from functools import lru_cache

import psycopg
from pgvector.psycopg import register_vector

from rag.retrieve import embed_question

DSN = "host=localhost user=postgres dbname=postgres"


@lru_cache(maxsize=1)
def connect():
    conn = psycopg.connect(DSN, autocommit=True)
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    register_vector(conn)              # teaches psycopg what a vector column is
    return conn


def pg_search(question, k=5, source_prefix=None):
    """Top k rows as (id, source, score). source_prefix filters by file path, e.g. "day16/"."""
    q = embed_question(question)
    where = "WHERE source LIKE %s" if source_prefix else ""
    params = [q] + ([source_prefix + "%"] if source_prefix else []) + [q, k]
    sql = f"""
        SELECT id, source, 1 - (embedding <=> %s) AS score
        FROM chunks
        {where}
        ORDER BY embedding <=> %s
        LIMIT %s
    """
    return connect().execute(sql, params).fetchall()
