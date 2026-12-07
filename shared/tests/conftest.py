"""The IFEval checkers need NLTK's sentence tokenizer (the evaluator image downloads it). Fetch it once into
shared/.nltk_data for local tests, so IFEval grading is tested for real (a missing tokenizer now raises)."""

import os
from pathlib import Path

NLTK_DIR = Path(__file__).resolve().parents[1] / ".nltk_data"
os.environ.setdefault("NLTK_DATA", str(NLTK_DIR))

import nltk  # noqa: E402

if str(NLTK_DIR) not in nltk.data.path:
    nltk.data.path.insert(0, str(NLTK_DIR))
for resource in ("punkt", "punkt_tab"):
    try:
        nltk.data.find(f"tokenizers/{resource}")
    except LookupError:
        nltk.download(resource, download_dir=str(NLTK_DIR), quiet=True)
