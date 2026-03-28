"""
Demo script for the Autonomous ML Research Loop.

Thin wrapper around the root-level demo so it can be invoked as:
    python scripts/demo.py [--dataset PATH] [--target COL] [--problem TEXT]

All logic lives in the project-root demo.py to keep a single source of truth.
"""
from __future__ import annotations

import sys
import os

# Ensure the project root (parent of scripts/) is on sys.path so all imports resolve
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

# Change CWD to project root so relative paths (outputs/, etc.) resolve correctly
os.chdir(_PROJECT_ROOT)

from demo import main  # noqa: E402

if __name__ == "__main__":
    main()
