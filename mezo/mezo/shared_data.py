"""The only source of training data: shared/'s weightspace_bench (hash-checked practice pools, train/dev splits and
the evaluation prompt format). Locally it is imported from ../shared; on Modal, modal_runtime adds it to the image."""

import sys
from pathlib import Path

SHARED = Path(__file__).resolve().parents[2] / "shared"
if (SHARED / "weightspace_bench").is_dir() and str(SHARED) not in sys.path:
    sys.path.insert(0, str(SHARED))

from weightspace_bench import data, protocol  # noqa: E402

TASKS = data.TASKS

__all__ = ["SHARED", "TASKS", "data", "protocol"]
