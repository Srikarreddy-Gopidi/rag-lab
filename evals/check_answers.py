"""Grade full answers (retrieval + Claude Haiku) automatically, 5 runs per question.
Every answer is logged to evals/logs/check_log.jsonl (not in git).

    python -m evals.check_answers      # 10 API calls, about 2 cents
"""
import json
import re

from rag.answer import answer
from rag.config import EVALS_DIR

RUNS = 5
REFUSAL = "not in sources."

TESTS = [
    {"q": "Why was my git push rejected, and what should I do?",
     "should_answer": True, "must_include": ["pull"]},
    {"q": "What happens if I give my GPT one more token than it was built for?",
     "should_answer": False, "must_include": []},
]


def check(text, n_sources, should_answer, must_include=()):
    clean = text.strip().lower().replace("\u2019", "'")          # curly ' → straight '
    cites = [int(n) for n in re.findall(r"\[(\d+)\]", text)]
    refused = clean.startswith(REFUSAL)
    return {
        "citations_valid": all(1 <= c <= n_sources for c in cites),
        "cited_something": refused or len(cites) > 0,
        "right_behaviour": refused != should_answer,              # refuse only when it should
        "keywords_found": all(w.lower() in clean for w in must_include),
    }


if __name__ == "__main__":
    log_dir = EVALS_DIR / "logs"
    log_dir.mkdir(exist_ok=True)
    with open(log_dir / "check_log.jsonl", "w", encoding="utf-8") as log:
        for t in TESTS:
            passes = 0
            for run in range(RUNS):
                text, results, stop = answer(t["q"])
                r = check(text, len(results), t["should_answer"], t["must_include"])
                ok = all(r.values()) and stop == "end_turn"
                passes += ok
                log.write(json.dumps({"q": t["q"], "run": run, "ok": ok, "checks": r,
                                      "stop": stop, "answer": text}) + "\n")
                if not ok:
                    print("  FAIL ANSWER:", text[:200])
            print(f"{passes}/{RUNS}  {t['q'][:55]}")
