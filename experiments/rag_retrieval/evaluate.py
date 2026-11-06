from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from statistics import mean, pstdev
from typing import Any


os.environ["DATABASE_URL"] = "sqlite:///./experiments/rag_retrieval/rag_eval.db"
os.environ["VECTOR_STORE_PROVIDER"] = "stub"
os.environ["EMBEDDING_PROVIDER"] = "stub"
os.environ["LLM_PROVIDER"] = "stub"
os.environ["LLM_API_KEY"] = ""

if __package__ in {None, ""}:
    sys.path.append(str(Path(__file__).resolve().parents[2]))

from backend.research_agent.actions.services import (  # noqa: E402
    build_query_rewrite,
    hybrid_retrieve,
    hyde_document_query,
    infer_query_rewrite_intent,
    lexical_keyword_query,
    planned_search_queries,
    query_rewrite_search_queries,
    query_rewrite_weight_map,
    step_back_query,
)
from backend.research_agent.context.db_models import Asset  # noqa: E402
from backend.research_agent.context.models import TurnScopedRequest  # noqa: E402
from backend.research_agent.rag.vector_store import reset_vector_store  # noqa: E402


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def make_asset(asset_id: str, title: str, sections: list[list[str]]) -> Asset:
    content = "\n\n".join(f"## {heading}\n\n{body}" for heading, body in sections)
    return Asset(id=asset_id, title=title, asset_type="note", content=content)


def load_benchmark(path: Path) -> tuple[list[Asset], list[dict[str, Any]], list[dict[str, Any]]]:
    rows = read_jsonl(path)
    assets = [
        make_asset(str(row["asset_id"]), str(row["title"]), list(row["sections"]))
        for row in rows
        if row.get("type") == "asset"
    ]
    cases = [row for row in rows if row.get("type") == "case"]
    gold_by_case = {str(row["case_id"]): set(row["gold"]) for row in cases}
    paraphrases = [
        {**row, "gold": sorted(gold_by_case[str(row["case_id"])])}
        for row in rows
        if row.get("type") == "paraphrase" and str(row.get("case_id")) in gold_by_case
    ]
    return assets, cases, paraphrases


def request_for(query: str) -> TurnScopedRequest:
    return TurnScopedRequest(project_id="proj-bench", session_id="sess-bench", sequence_id=1, user_query=query)


def baseline_queries(query: str) -> tuple[list[str], dict[str, float]]:
    queries = planned_search_queries(query, query)[:3]
    return queries, {item: 1.0 for item in queries}


def step_back_queries(query: str) -> tuple[list[str], dict[str, float]]:
    intent = infer_query_rewrite_intent(query)
    queries = [query, step_back_query(query, query, intent), lexical_keyword_query(query, query, intent)]
    return queries, {queries[0]: 1.0, queries[1]: 0.56, queries[2]: 0.68}


def hyde_queries(query: str) -> tuple[list[str], dict[str, float]]:
    intent = infer_query_rewrite_intent(query)
    queries = [query, lexical_keyword_query(query, query, intent), hyde_document_query(query, query, intent)]
    return queries, {queries[0]: 1.0, queries[1]: 0.68, queries[2]: 0.54}


def hybrid_three_queries(query: str) -> tuple[list[str], dict[str, float]]:
    intent = infer_query_rewrite_intent(query)
    queries = [query, step_back_query(query, query, intent), hyde_document_query(query, query, intent)]
    return queries, {queries[0]: 1.0, queries[1]: 0.56, queries[2]: 0.54}


def hybrid_full_queries(query: str) -> tuple[list[str], dict[str, float]]:
    rewrite = build_query_rewrite(query, query)
    return query_rewrite_search_queries(rewrite), query_rewrite_weight_map(rewrite)


def evidence_text(item: Any) -> str:
    return f"{item.title}\n{item.snippet}"


def first_gold_rank(evidence_items: list[Any], gold_markers: set[str]) -> int | None:
    for index, item in enumerate(evidence_items, start=1):
        text = evidence_text(item)
        if any(marker in text for marker in gold_markers):
            return index
    return None


def coverage(evidence_items: list[Any], gold_markers: set[str]) -> float:
    if not gold_markers:
        return 0.0
    matched = {
        marker
        for marker in gold_markers
        if any(marker in evidence_text(item) for item in evidence_items)
    }
    return len(matched) / len(gold_markers)


def is_drift(evidence_items: list[Any]) -> bool:
    return bool(evidence_items and "DIST:" in evidence_text(evidence_items[0]))


def evaluate_strategy(
    assets: list[Asset],
    case_id: str,
    query: str,
    gold_markers: set[str],
    query_plan: tuple[list[str], dict[str, float]],
) -> dict[str, Any]:
    reset_vector_store()
    queries, query_weights = query_plan
    retrieval = hybrid_retrieve(request_for(query), assets=assets, search_queries=queries, query_weights=query_weights)
    evidence_items = retrieval.evidence_items
    rank = first_gold_rank(evidence_items, gold_markers)
    return {
        "case_id": case_id,
        "query": query,
        "queries": queries,
        "hit1": 1.0 if rank == 1 else 0.0,
        "hit3": 1.0 if rank is not None and rank <= 3 else 0.0,
        "hit5": 1.0 if rank is not None and rank <= 5 else 0.0,
        "mrr5": 1.0 / rank if rank is not None and rank <= 5 else 0.0,
        "coverage5": coverage(evidence_items[:5], gold_markers),
        "top_gold_rank": rank or 999,
        "top_title": evidence_items[0].title if evidence_items else "",
        "drift": 1.0 if is_drift(evidence_items) else 0.0,
        "matched_query": evidence_items[0].tags[-1] if evidence_items and evidence_items[0].tags else "",
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, float]:
    return {
        "hit1": mean(row["hit1"] for row in rows),
        "hit3": mean(row["hit3"] for row in rows),
        "hit5": mean(row["hit5"] for row in rows),
        "mrr5": mean(row["mrr5"] for row in rows),
        "coverage5": mean(row["coverage5"] for row in rows),
        "avg_rank": mean(row["top_gold_rank"] for row in rows),
        "rank_stdev": pstdev(row["top_gold_rank"] for row in rows),
        "drift_rate": mean(row["drift"] for row in rows),
    }


def run_benchmark(data_path: Path) -> dict[str, Any]:
    assets, cases, paraphrases = load_benchmark(data_path)
    strategies = {
        "baseline": baseline_queries,
        "step_back": step_back_queries,
        "hyde": hyde_queries,
        "hybrid_3": hybrid_three_queries,
        "hybrid_full": hybrid_full_queries,
    }
    rows_by_strategy: dict[str, list[dict[str, Any]]] = {name: [] for name in strategies}
    for case in cases:
        case_id = str(case["case_id"])
        query = str(case["query"])
        gold = set(case["gold"])
        for name, query_builder in strategies.items():
            rows_by_strategy[name].append(evaluate_strategy(assets, case_id, query, gold, query_builder(query)))

    paraphrase_rows: dict[str, list[dict[str, Any]]] = {"baseline": [], "hybrid_full": []}
    for case in paraphrases:
        case_id = str(case["case_id"])
        query = str(case["query"])
        gold = set(case["gold"])
        paraphrase_rows["baseline"].append(evaluate_strategy(assets, case_id, query, gold, baseline_queries(query)))
        paraphrase_rows["hybrid_full"].append(evaluate_strategy(assets, case_id, query, gold, hybrid_full_queries(query)))

    return {
        "data_path": str(data_path),
        "case_count": len(cases),
        "paraphrase_count": len(paraphrases),
        "summary": {name: summarize(rows) for name, rows in rows_by_strategy.items()},
        "paraphrase_summary": {name: summarize(rows) for name, rows in paraphrase_rows.items()},
        "rows_by_strategy": rows_by_strategy,
    }


def format_percent(value: float) -> str:
    return f"{value * 100:.1f}%"


def markdown_report(result: dict[str, Any]) -> str:
    lines = [
        "# RAG Retrieval Benchmark Report",
        "",
        f"- Data: `{result['data_path']}`",
        f"- Cases: `{result['case_count']}`",
        f"- Paraphrases: `{result['paraphrase_count']}`",
        "- Metrics: Hit@1, Hit@5, MRR@5, Coverage@5, Top-1 distractor drift rate.",
        "",
        "## Strategy Summary",
        "",
        "| Strategy | Hit@1 | Hit@3 | Hit@5 | MRR@5 | Coverage@5 | Drift rate |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, metrics in result["summary"].items():
        lines.append(
            f"| {name} | {format_percent(metrics['hit1'])} | {format_percent(metrics['hit3'])} | "
            f"{format_percent(metrics['hit5'])} | {metrics['mrr5']:.3f} | "
            f"{format_percent(metrics['coverage5'])} | {format_percent(metrics['drift_rate'])} |"
        )
    lines.extend(
        [
            "",
            "## Paraphrase Robustness",
            "",
            "| Strategy | Hit@1 | Hit@5 | MRR@5 | Coverage@5 | Drift rate |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for name, metrics in result["paraphrase_summary"].items():
        lines.append(
            f"| {name} | {format_percent(metrics['hit1'])} | {format_percent(metrics['hit5'])} | "
            f"{metrics['mrr5']:.3f} | {format_percent(metrics['coverage5'])} | "
            f"{format_percent(metrics['drift_rate'])} |"
        )
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate RAG retrieval strategies on a semantic communication benchmark.")
    parser.add_argument("--data", type=Path, default=Path("experiments/rag_retrieval/data/semantic_communication.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("experiments/rag_retrieval/reports"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = run_benchmark(args.data)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = args.output_dir / "metrics.json"
    report_path = args.output_dir / "rag-retrieval-report.md"
    metrics_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    report_path.write_text(markdown_report(result), encoding="utf-8")
    print(json.dumps({"report_path": str(report_path), "metrics_path": str(metrics_path)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
