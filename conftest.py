"""Make the repo root importable without an editable install.

backend/research_agent/ isn't pip-installed in this venv (hatchling isn't available
here), so pytest can't find it unless the repo root is on sys.path. This is
the Phase 1 backlog item from docs/learning/phase0-baseline.md item 1.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
