"""
Semantic search with sentence embeddings (Day 16).

Run from the project root:
    python day16/semantic_search.py

Steps:
    1. Sentences -> vectors (embeddings)
    2. Cosine similarity, by hand
    3. Search: question -> closest sentences
    4. Where embeddings struggle (negation, word order)
    5. The "map": 384 dimensions squashed to 2 with PCA

Requires: pip install sentence-transformers scikit-learn matplotlib
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sentence_transformers import SentenceTransformer

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"   # 384-dim embeddings
PLOT_PATH = "day16/embedding_map.png"

TOPICS = ["accounts", "weather", "food", "machine learning", "sports"]
CORPUS = [
    # accounts (0-7)
    "Click 'Forgot password' on the sign-in page to get a reset link.",
    "Two-factor authentication adds a code from your phone at login.",
    "Your account is locked after five failed sign-in attempts.",
    "You can change your email address in account settings.",
    "Delete your account from the privacy section of settings.",
    "We will never ask for your password by email.",
    "Use a password manager to keep strong, unique passwords.",
    "Sessions expire after 30 days of inactivity.",
    # weather (8-15)
    "Heavy rain is expected on Saturday afternoon.",
    "Tomorrow will be sunny with a high of 25 degrees.",
    "A storm warning is in effect for the coast tonight.",
    "Snow is likely in the mountains this weekend.",
    "Humidity will stay high through Thursday.",
    "Bring an umbrella: showers are forecast all week.",
    "Strong winds may knock down power lines.",
    "The heatwave will end by Monday.",
    # food (16-23)
    "Boil the pasta in salted water for ten minutes.",
    "Knead the dough until it is smooth and elastic.",
    "Add garlic to the pan once the oil is hot.",
    "This Italian restaurant serves homemade ravioli.",
    "Let the cake cool before adding the frosting.",
    "Marinate the chicken overnight for more flavour.",
    "Fresh basil makes a tomato sauce taste brighter.",
    "The new noodle bar downtown is open until midnight.",
    # machine learning (24-31)
    "Neural networks learn by adjusting weights with gradient descent.",
    "Overfitting happens when a model memorizes its training data.",
    "Backpropagation computes gradients using the chain rule.",
    "Attention lets each token look at other tokens in the sequence.",
    "Regularization helps a model generalize to new data.",
    "A learning rate that is too high makes training diverge.",
    "Embeddings map words to vectors of numbers.",
    "Dropout randomly turns off neurons during training.",
    # sports (32-39)
    "The striker scored twice in the second half.",
    "The marathon route passes through the old town.",
    "She won the tennis final in straight sets.",
    "The team signed a new goalkeeper this summer.",
    "Stretch before running to avoid injury.",
    "The match was postponed because of the rain.",
    "He broke the national record in the 100 metres.",
    "Basketball season starts in October.",
]
LABELS = [t for t in TOPICS for _ in range(8)]    # 8 sentences per topic, in order

QUERIES = [
    "I can't sign in to my account",
    "Will it rain this weekend?",
    "How do neural networks learn?",
    "Where can I eat pasta tonight?",
    "Why did the football game get cancelled?",
]

HARD_PAIRS = [
    ("I love this phone", "I don't love this phone"),         # opposite
    ("The food was good", "The food was not good"),           # opposite
    ("The cat chased the dog", "The dog chased the cat"),     # reversed
    ("The flight was delayed", "The flight was on time"),     # opposite
    ("I love this phone", "This phone is great"),             # same meaning, different words
]


# ---------------------------------------------------------------- helpers
def embed(model, texts):
    """Texts -> (n, 384) array of length-1 vectors, in float64 (avoids spurious matmul warnings on Mac)."""
    return model.encode(texts, normalize_embeddings=True).astype(np.float64)


def cosine(a, b):
    """Cosine similarity: dot product divided by the two lengths."""
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def search(model, corpus_emb, query, k=3):
    """Return the k corpus indexes most similar to the query, with their scores."""
    q = embed(model, [query])[0]                  # (384,)
    scores = corpus_emb @ q                       # (N,): cosine, since all vectors have length 1
    top = np.argsort(-scores)[:k]                 # highest scores first
    return [(int(i), float(scores[i])) for i in top]


# ---------------------------------------------------------------- steps
def step1_vectors(model):
    print("=== 1. sentences -> vectors ===")
    sentences = ["I forgot my password", "How do I reset my login?", "What's the weather tomorrow?"]
    emb = embed(model, sentences)
    print("shape:", emb.shape)                    # (3, 384): one row (arrow) per sentence
    print("first 8 numbers of sentence 0:", emb[0][:8].round(4))
    return sentences, emb


def step2_cosine(sentences, emb):
    print("\n=== 2. cosine similarity ===")
    for i, j in [(0, 1), (0, 2), (1, 2)]:
        print(f"{cosine(emb[i], emb[j]):.3f}  {sentences[i]!r} vs {sentences[j]!r}")
    print("vector lengths:", np.linalg.norm(emb, axis=1).round(3), "(all 1, so cosine = dot product)")


def step3_search(model, corpus_emb):
    print("\n=== 3. search over", len(CORPUS), "sentences ===")
    for query in QUERIES:
        print(f"\nQ: {query}")
        for i, score in search(model, corpus_emb, query):
            print(f"   {score:.3f}  [{LABELS[i]}] {CORPUS[i]}")


def step4_hard_pairs(model):
    print("\n=== 4. where embeddings struggle ===")
    for a, b in HARD_PAIRS:
        va, vb = embed(model, [a, b])
        print(f"{float(va @ vb):.3f}  {a!r} vs {b!r}")


def step5_map(corpus_emb):
    print("\n=== 5. the map (PCA to 2D) ===")
    points = PCA(n_components=2).fit_transform(corpus_emb)     # (40, 384) -> (40, 2)
    colors = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
    markers = ["o", "s", "^", "D", "P"]                        # shapes too, readable without colour

    plt.figure(figsize=(8, 6))
    for topic, color, marker in zip(TOPICS, colors, markers):
        idx = [i for i, label in enumerate(LABELS) if label == topic]
        plt.scatter(points[idx, 0], points[idx, 1], c=color, marker=marker, s=70,
                    label=topic, edgecolors="white", linewidths=1)
    for i, (x, y) in enumerate(points):                        # index labels, to look up in CORPUS
        plt.annotate(str(i), (x, y), fontsize=7, xytext=(3, 3), textcoords="offset points")

    plt.legend()
    plt.title(f"{len(CORPUS)} sentences, 384 dimensions squashed to 2 with PCA")
    plt.xlabel("PCA 1")
    plt.ylabel("PCA 2")
    plt.tight_layout()
    plt.savefig(PLOT_PATH, dpi=150)
    print("saved", PLOT_PATH)


# ---------------------------------------------------------------- main
def main():
    model = SentenceTransformer(MODEL_NAME)
    sentences, emb = step1_vectors(model)
    step2_cosine(sentences, emb)

    corpus_emb = embed(model, CORPUS)             # the "index": embed every sentence once, up front
    print("\ncorpus embeddings:", corpus_emb.shape)
    step3_search(model, corpus_emb)
    step4_hard_pairs(model)
    step5_map(corpus_emb)


if __name__ == "__main__":
    main()