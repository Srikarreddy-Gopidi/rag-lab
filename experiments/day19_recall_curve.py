"""Compare IVF and HNSW fairly: recall@5 vs cost at many settings.

    python -m experiments.day19_recall_curve
"""
import faiss
import numpy as np
import matplotlib
matplotlib.use("Agg")                       # save to a file, no window
import matplotlib.pyplot as plt
from rag.config import ROOT

from experiments.common import exact_top, load_index, load_model, questions
from experiments.day19_inverted_file import ivf_search, kmeans

K = 5
TARGETS = [0.8, 0.9, 1.0]          # recall levels to compare at


def recall(exact, found):
    """Average share of the exact top K that the fast search also found."""
    return float(np.mean([len(set(e) & set(f)) / K for e, f in zip(exact, found)]))


if __name__ == "__main__":
    emb, _, meta = load_index()
    emb = emb.astype("float32")
    q_vecs = load_model().encode(questions(), normalize_embeddings=True).astype("float32")
    exact = exact_top(q_vecs, emb, K)

    # IVF: one sweep over nprobe
    centres, assign = kmeans(emb, 8)
    shelves = [np.where(assign == s)[0] for s in range(8)]
    ivf_rows = []
    for nprobe in range(1, 9):
        found, cost = [], []
        for q in q_vecs:
            top, n = ivf_search(q, emb, centres, shelves, k=K, nprobe=nprobe)
            found.append(top)
            cost.append(n)
        ivf_rows.append((f"nprobe {nprobe}", recall(exact, found), np.mean(cost)))

    # HNSW: one sweep over ef
    index = faiss.IndexHNSWFlat(meta["dim"], 16, faiss.METRIC_INNER_PRODUCT)
    faiss.omp_set_num_threads(1)   # build the graph in one fixed order, so every run gets the same graph
    index.add(emb)
    hnsw_rows = []
    for ef in [5, 8, 10, 15, 20, 30, 50]:
        index.hnsw.efSearch = ef
        faiss.cvar.hnsw_stats.reset()
        _, found = index.search(q_vecs, K)
        cost = faiss.cvar.hnsw_stats.ndis / len(q_vecs)
        hnsw_rows.append((f"ef {ef}", recall(exact, found), cost))

    print(f"\n{'method':<6} {'setting':<10} {'recall@5':>9} {'cost':>6}")
    for name, rows in [("IVF", ivf_rows), ("HNSW", hnsw_rows)]:
        for setting, r, c in rows:
            print(f"{name:<6} {setting:<10} {r:>9.2f} {c:>6.0f}")

    # the commenter's question: at the SAME recall, which one is cheaper?
    print(f"\ncheapest setting that reaches each recall (exact search = {len(emb)})")
    for t in TARGETS:
        for name, rows in [("IVF", ivf_rows), ("HNSW", hnsw_rows)]:
            ok = [row for row in rows if row[1] >= t]
            best = min(ok, key=lambda row: row[2]) if ok else None
            print(f"  recall >= {t:.1f}  {name:<5} "
                  + (f"{best[0]:<10} cost {best[2]:.0f}" if best else "never reached"))

        # ---- step 2: draw both curves on one chart ----


    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    styles = {"IVF": "#257de0", "HNSW": "#f47230"}
    for name, rows in [("IVF", ivf_rows), ("HNSW", hnsw_rows)]:
        cost = [c for _, _, c in rows]
        rec = [r for _, r, _ in rows]
        ax.plot(cost, rec, color=styles[name], linewidth=2, marker="o", markersize=6,
                markeredgecolor="white", markeredgewidth=1.5)
        ax.annotate(name, (cost[-1], rec[-1]), xytext=(8, -4), textcoords="offset points",
                    color="#333", fontsize=11, fontweight="bold")

    ax.axvline(len(emb), color="#999", linestyle="--", linewidth=1)
    ax.annotate("exact search\n(checks all 209)", (len(emb), 0.6), xytext=(-8, 0),
                textcoords="offset points", ha="right", color="#666", fontsize=9)
    ax.axhline(0.9, color="#ccc", linewidth=1)

    ax.set_title("At the same recall, HNSW checks fewer chunks than IVF",
                 loc="left", fontsize=13, fontweight="bold", color="#222")
    ax.set_xlabel("Chunks checked per question (cost)", color="#555")
    ax.set_ylabel("Recall@5 vs exact search", color="#555")
    ax.set_ylim(0.5, 1.03)
    ax.set_xlim(0, 240)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    ax.grid(axis="y", color="#eee")
    ax.tick_params(colors="#555")

    out = ROOT / "docs" / "recall_curve.png"
    fig.tight_layout()
    fig.savefig(out)
    print("\nsaved chart to", out)