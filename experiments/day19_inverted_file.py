"""Day 19: IVF from scratch. k-means puts the chunks on "shelves"; a search opens
only the closest nprobe shelves. Compared with exact search.

    python -m experiments.day19_inverted_file
"""
from collections import Counter

import numpy as np

from experiments.common import exact_top, load_index, load_model, questions

N_SHELVES = 8


def kmeans(X, n_shelves, n_rounds=20, seed=0):
    rng = np.random.default_rng(seed)
    centres = X[rng.choice(len(X), n_shelves, replace=False)].copy()   # pins on random chunks
    assign = np.full(len(X), -1)                                        # -1 = on no shelf yet
    for r in range(n_rounds):
        with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
            scores = X @ centres.T                                      # (chunks, shelves)
        new_assign = scores.argmax(axis=1)          # 1. every chunk joins its closest centre
        moved = (new_assign != assign).sum()
        assign = new_assign
        print(f"round {r}: {moved} chunks switched shelf")
        if moved == 0:
            break
        for s in range(n_shelves):                  # 2. every centre moves to its group's average
            members = X[assign == s]
            if len(members) > 0:
                c = members.mean(axis=0)
                centres[s] = c / np.linalg.norm(c)  # back to length 1
    return centres, assign


def ivf_search(q_vec, emb, centres, shelves, k=5, nprobe=1):
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        open_shelves = np.argsort(centres @ q_vec)[::-1][:nprobe]       # round 1: centres
        candidates = np.concatenate([shelves[s] for s in open_shelves])
        scores = emb[candidates] @ q_vec                                # round 2: open shelves only
    top = candidates[np.argsort(scores)[::-1][:k]]
    return top, len(centres) + len(candidates)                          # row numbers, dot products


if __name__ == "__main__":
    emb, records, _ = load_index()
    centres, assign = kmeans(emb, N_SHELVES)
    print("chunks per shelf:", np.bincount(assign, minlength=N_SHELVES))

    for s in range(N_SHELVES):
        members = np.where(assign == s)[0]
        files = Counter(records[i]["source"] for i in members)
        print(f"\nshelf {s}: {len(members)} chunks")
        for name, count in files.most_common(3):
            print(f"   {count:3d}  {name}")

    shelves = [np.where(assign == s)[0] for s in range(N_SHELVES)]
    q_vecs = load_model().encode(questions(), normalize_embeddings=True)
    exact = exact_top(q_vecs, emb)

    print()
    for nprobe in [1, 2, 3, N_SHELVES]:
        found, dots = [], []
        for q_vec, e in zip(q_vecs, exact):
            top, n = ivf_search(q_vec, emb, centres, shelves, nprobe=nprobe)
            found.append(len(set(e) & set(top)))
            dots.append(n)
        print(f"nprobe {nprobe}: found {np.mean(found):.1f} / 5 of the exact top 5, "
              f"avg {np.mean(dots):.0f} dot products (exact = {len(emb)})")
