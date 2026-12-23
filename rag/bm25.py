import math
import re
from collections import Counter, defaultdict


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.length = {}                  # doc id -> number of words
        self.index = defaultdict(dict)    # word -> {doc id: count}
        for doc_id, text in docs.items():
            words = tokenize(text)
            self.length[doc_id] = len(words)
            for word, count in Counter(words).items():
                self.index[word][doc_id] = count
        self.avg_length = sum(self.length.values()) / len(docs)

    def rarity(self, word):
        n = len(self.index.get(word, {}))        # docs containing the word
        total = len(self.length)
        return math.log(1 + (total - n + 0.5) / (n + 0.5))

    def search(self, question, k=100):
        scores = defaultdict(float)
        for word in tokenize(question):
            rarity = self.rarity(word)                                # rule 1
            for doc_id, count in self.index.get(word, {}).items():
                size = self.length[doc_id] / self.avg_length
                penalty = self.k1 * (1 - self.b + self.b * size)      # rule 3
                repeats = count * (self.k1 + 1) / (count + penalty)   # rule 2
                scores[doc_id] += rarity * repeats
        return sorted(scores.items(), key=lambda x: -x[1])[:k]


if __name__ == "__main__":
    toy = {
        "A": "the model crashed at 257 tokens",
        "B": "the the the the the the model",
        "C": "the week was long and the model trained and the plots were fine "
             "and the 257 came up once in the middle of the notes",
        "D": "the weather was sunny",
    }
    bm25 = BM25(toy)
    for word in ("the", "model", "257"):
        print(f"rarity of {word!r}: {bm25.rarity(word):.2f}")
    for doc_id, score in bm25.search("the crash at 257"):
        print(doc_id, round(score, 2))