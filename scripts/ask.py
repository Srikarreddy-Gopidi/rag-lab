"""Ask a question about the corpus and get a cited answer.

    python -m scripts.ask "Why was my git push rejected, and what should I do?"
"""
import sys

from rag.answer import answer

if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "Why was my git push rejected, and what should I do?"
    text, results, stop = answer(question)

    print("stop_reason:", stop)
    print("\nANSWER:\n", text)
    print("\nSOURCES GIVEN:")
    for n, (score, rec) in enumerate(results, start=1):
        print(f"  [{n}] {score:.3f}  {rec['source']}")
