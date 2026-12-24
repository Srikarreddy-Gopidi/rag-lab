"""Retrieval metrics: recall@k, precision@k, MRR."""


def recall_at_k(ranked, correct, k):
    """Of all the correct documents that exist, what share is in the top k?"""
    top = ranked[:k]
    found = sum(1 for doc_id in top if doc_id in correct)
    return found / len(correct)

def precision_at_k(ranked, correct, k):
    """Of all the documents in the top k, what share is correct?"""
    top = ranked[:k]
    found = sum(1 for doc_id in top if doc_id in correct)
    return found / k

def reciprocal_rank(ranked, correct):
    """1 / place of the first correct document, or 0 if there is none."""
    for place, doc_id in enumerate(ranked, start=1):
        if doc_id in correct:
            return 1 / place
    return 0.0


def mean(scores):
    """Average of one score per claim."""
    return sum(scores) / len(scores)


if __name__ == "__main__":
    ranked = ["X", "A", "Y", "B", "Z"]
    correct = {"A", "B", "C"}
    print("recall@5:", round(recall_at_k(ranked, correct, 5), 2))
    print("recall@2:", round(recall_at_k(ranked, correct, 2), 2))
    print("precision@5:", round(precision_at_k(ranked, correct, 5), 2))
    print("precision@2:", round(precision_at_k(ranked, correct, 2), 2))
    print("one claim:", reciprocal_rank(ranked, correct))
    print("not found:", reciprocal_rank(["X", "Y"], correct))

    claims = [
        ["A", "X", "Y", "Z"],  # first correct at place 1
        ["X", "A", "B", "Z"],  # places 2 and 3
        ["X", "Y", "Z", "A"],  # place 4
    ]
    scores = [reciprocal_rank(r, correct) for r in claims]
    print("scores:", scores)
    print("MRR:", round(mean(scores), 2))