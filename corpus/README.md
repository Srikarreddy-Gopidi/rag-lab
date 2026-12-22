# Corpus

The documents this RAG system searches: a frozen snapshot of the code and notes from [mini-gpt](https://github.com/Srikarreddy-Gopidi/mini-gpt) (Days 1 to 16), taken on 2026-12-21.

| Folder | What it is |
| --- | --- |
| `day1-14/` | A character-level GPT built step by step in PyTorch |
| `day15/` | Hugging Face models, the Claude API, prompt engineering |
| `day16/` | BPE tokenizer, context window, semantic search, and `progress-notes.md` |

It is a snapshot on purpose: the evaluation questions in `evals/eval_questions.json` are labelled against these exact files, so results stay comparable over time. To search other documents, add a folder here and list it in `FOLDERS` in `rag/config.py`, then rebuild the index.

This README is not indexed: only the folders in `FOLDERS` are.
