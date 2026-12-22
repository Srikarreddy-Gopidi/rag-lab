"""Read documents from corpus/ and clean them."""
import re
from pathlib import Path

from rag.config import CORPUS_DIR

SKIP_NAMES = {".env"}
SKIP_DIRS = {".git", "__pycache__", ".venv", "venv"}
KEEP_SUFFIXES = {".md", ".py"}


def clean(text: str) -> str:
    # 1. strip trailing spaces/tabs on every line, keep leading indentation
    lines = [line.rstrip() for line in text.splitlines()]
    text = "\n".join(lines)
    # 2. squash 3+ newlines (2+ blank lines) into exactly one blank line
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip("\n") + "\n"


def load_docs(folders: list[str], root: Path = CORPUS_DIR) -> list[dict]:
    """Every .md / .py file under root/<folder>, cleaned.
    `source` is the path relative to root, e.g. "day16/progress-notes.md"."""
    files = []
    for name in folders:
        p = root / name
        if p.is_file():
            files.append(p)
        elif p.is_dir():
            files.extend(sorted(p.rglob("*")))
        else:
            print(f"Warning: {p} not found, skipping.")

    docs = []
    for f in files:
        if not f.is_file():
            continue
        if f.name in SKIP_NAMES or f.suffix not in KEEP_SUFFIXES:
            continue
        if any(part in SKIP_DIRS for part in f.parts):
            continue

        text = clean(f.read_text(encoding="utf-8"))
        if not text.strip():
            continue

        docs.append({"source": f.relative_to(root).as_posix(), "text": text})
    return docs


if __name__ == "__main__":
    from rag.config import FOLDERS

    docs = load_docs(FOLDERS)
    print(len(docs), "docs")
    for d in docs:
        print(f"{len(d['text']):>7} chars  {d['source']}")
    assert not any(d["source"].endswith(".env") for d in docs), ".env leaked!"
