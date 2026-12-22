"""Paths and settings shared by every script. Change things here, not in the scripts."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent      # the rag-lab folder
CORPUS_DIR = ROOT / "corpus"                        # the documents we search
INDEX_DIR = ROOT / "index"                          # built by scripts/build_index.py (not in git)
EVALS_DIR = ROOT / "evals"

FOLDERS = ["day1-14", "day15", "day16"]             # folders inside corpus/ to index
MODEL_NAME = "all-MiniLM-L6-v2"                     # 384 numbers per chunk, 256-token limit
MAX_SIZE = 500                                      # max characters per chunk
