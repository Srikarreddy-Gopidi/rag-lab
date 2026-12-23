from datasets import load_dataset


def load_scifact():
    corpus = load_dataset("BeIR/scifact", "corpus", split="corpus")
    queries = load_dataset("BeIR/scifact", "queries", split="queries")
    labels = load_dataset("BeIR/scifact-qrels", split="test")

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


if __name__ == "__main__":
    docs, questions, answers = load_scifact()
    print("documents:", len(docs))
    print("questions:", len(questions))
    print("labels:   ", sum(len(a) for a in answers.values()))

    for ids in answers.values():
        assert ids <= docs.keys()   # every answer really exists

    q_id = next(iter(questions))
    print("\nQ:", questions[q_id])
    for d_id in answers[q_id]:
        print("A:", docs[d_id][:300])