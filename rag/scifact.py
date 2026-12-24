from datasets import load_dataset


def load_beir(name, split="test"):
    """Load any BEIR dataset by name, e.g. "scifact" or "fiqa"."""
    corpus = load_dataset(f"BeIR/{name}", "corpus", split="corpus")
    queries = load_dataset(f"BeIR/{name}", "queries", split="queries")
    labels = load_dataset(f"BeIR/{name}-qrels", split=split)

    docs = {row["_id"]: row["title"] + "\n" + row["text"] for row in corpus}
    all_questions = {row["_id"]: row["text"] for row in queries}

    # question id -> set of correct document ids
    answers = {}
    for row in labels:
        if row["score"] > 0:
            q_id = str(row["query-id"])
            answers.setdefault(q_id, set()).add(str(row["corpus-id"]))

    # keep only the questions that have an answer key
    questions = {q_id: all_questions[q_id] for q_id in answers}
    return docs, questions, answers


def load_scifact(split="test"):
    return load_beir("scifact", split)