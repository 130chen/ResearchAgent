"""Probe: does optional `jieba` availability change the RAG benchmark?

Phase 0 finding: the committed report (before we installed jieba) does not match a
rerun with jieba installed. This wrapper blocks the jieba/rank_bm25 imports, runs the
same benchmark, and writes its report to a separate directory for comparison.

The benchmark still runs the real chain (BGE-M3 + Qdrant + BGE reranker); only the
sparse side degrades to `lexical_overlap_search`, which is the point of the probe.
It needs Qdrant and the BGE model weights, and it writes into its own Qdrant
collection so live knowledge-base data is untouched. The committed reports in
`experiments/phase0/no_jieba/` are never overwritten: `evaluate.py` writes a
timestamped run directory whenever `metrics.json` already exists.

    ./.venv/Scripts/python.exe experiments/phase0/optional_deps_eval.py
"""

from __future__ import annotations

import os
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

# A collection of its own, so this probe can coexist with a `rag_retrieval` run.
os.environ.setdefault("RAG_BENCHMARK_COLLECTION", "rag_benchmark_phase0_no_jieba")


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
