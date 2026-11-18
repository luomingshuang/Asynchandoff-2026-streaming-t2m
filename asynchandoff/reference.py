"""Activate the traceable experiment implementation without eager model loading."""

import sys
from pathlib import Path


def activate():
    root = Path(__file__).resolve().parents[1] / "reference"
    if not root.is_dir():
        raise FileNotFoundError(
            "Use a source checkout; reference/ is required for experiment scripts."
        )
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root
