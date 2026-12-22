"""Shared by the Day 19 experiments: the index, the model and the test questions."""
import json

import numpy as np

from rag.config import EVALS_DIR
from rag.index import load_index, load_model

EXTRA_QUESTION = "How does my attention head mask future tokens?"


def questions() -> list[str]:
    items = json.loads((EVALS_DIR / "eval_questions.json").read_text(encoding="utf-8"))
    return [item["q"] for item in items] + [EXTRA_QUESTION]


def exact_top(q_vecs: np.ndarray, emb: np.ndarray, k: int = 5) -> np.ndarray:
    """Exact search for several questions at once → (n_questions, k) row numbers."""
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        return np.argsort(q_vecs @ emb.T, axis=1)[:, ::-1][:, :k]


__all__ = ["load_index", "load_model", "questions", "exact_top"]
