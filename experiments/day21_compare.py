from evals.metrics import recall_at_k
from experiments.day21_tune_c import search_both
from rag.hybrid import merge


def compare(split, new=20, old=60, k=20):
    """Count the claims where the new C beats, ties or loses to the old C."""
    dense, sparse, answers = search_both(split)
    better = worse = same = 0
    for q in answers:
        lists = [dense[q], sparse[q]]
        a = recall_at_k(merge(lists, c=new), answers[q], k)
        b = recall_at_k(merge(lists, c=old), answers[q], k)
        if a > b:
            better += 1
        elif a < b:
            worse += 1
        else:
            same += 1
    print(f"{split}: better {better}, worse {worse}, same {same}")


if __name__ == "__main__":
    compare("train")
    compare("test")