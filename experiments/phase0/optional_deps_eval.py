"""Probe: does optional `jieba` availability change the RAG benchmark?

Phase 0 finding: the committed report (before we installed jieba) does not match a
rerun with jieba installed. This wrapper blocks the jieba import, runs the same
benchmark, and writes its report to a separate directory for comparison.

    py -3.11 experiments/phase0/optional_deps_eval.py
"""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


class BlockOptionalDeps:
    BLOCKED = {"jieba", "rank_bm25"}

    def find_spec(self, fullname, path=None, target=None):
        if fullname in self.BLOCKED:
            raise ModuleNotFoundError(f"blocked by experiments/phase0/optional_deps_eval.py: {fullname}")
        return None


sys.meta_path.insert(0, BlockOptionalDeps())
sys.argv = [
    str(ROOT / "experiments" / "rag_retrieval" / "evaluate.py"),
    "--output-dir",
    str(ROOT / "experiments" / "phase0" / "no_jieba"),
]
runpy.run_path(sys.argv[0], run_name="__main__")
