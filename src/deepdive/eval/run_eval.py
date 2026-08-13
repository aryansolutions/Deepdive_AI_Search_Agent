"""Run DeepDive against the labeled eval set and score it automatically.

Two cheap, deterministic metrics (no extra LLM calls needed):
  - keyword_coverage: fraction of `expected_keywords` that appear in the
    final report (case-insensitive substring match).
  - citation_validity: fraction of citations whose source_url actually
    appears among the sources the researcher agents retrieved (catches the
    agent citing a URL it never actually looked at).

Usage:
    python -m deepdive.eval.run_eval
    python -m deepdive.eval.run_eval --out eval_results.json
"""
import argparse
import json
import sys
import time
from typing import Any, Dict, List

from .dataset import EVAL_SET
from ..graph import build_graph


def keyword_coverage(report: str, expected_keywords: List[str]) -> float:
    if not expected_keywords:
        return 1.0
    report_lower = report.lower()
    hits = sum(1 for kw in expected_keywords if kw.lower() in report_lower)
    return hits / len(expected_keywords)


def citation_validity(result: Dict[str, Any]) -> float:
    synthesis = result.get("synthesis")
    findings = result.get("findings", [])
    if synthesis is None or not synthesis.citations:
        return 1.0  # nothing to be wrong about

    known_urls = {s.url for f in findings for s in f.sources}
    if not known_urls:
        return 0.0

    valid = sum(1 for c in synthesis.citations if c.source_url in known_urls)
    return valid / len(synthesis.citations)


def run(limit: int = None) -> List[Dict[str, Any]]:
    graph = build_graph()
    items = EVAL_SET[:limit] if limit else EVAL_SET
    results = []

    for item in items:
        start = time.time()
        try:
            state = graph.invoke({"query": item["question"], "revision_count": 0})
            report = state.get("final_report", "") or ""
            row = {
                "question": item["question"],
                "keyword_coverage": round(keyword_coverage(report, item["expected_keywords"]), 2),
                "citation_validity": round(citation_validity(state), 2),
                "verified_first_pass": state.get("revision_count", 0) <= 1,
                "revision_count": state.get("revision_count", 0),
                "num_sub_questions": len(state.get("sub_questions", [])),
                "num_citations": len(state.get("synthesis").citations) if state.get("synthesis") else 0,
                "elapsed_seconds": round(time.time() - start, 1),
                "error": None,
            }
        except Exception as exc:  # noqa: BLE001
            row = {
                "question": item["question"],
                "keyword_coverage": None,
                "citation_validity": None,
                "verified_first_pass": None,
                "revision_count": None,
                "num_sub_questions": None,
                "num_citations": None,
                "elapsed_seconds": round(time.time() - start, 1),
                "error": str(exc),
            }
        results.append(row)
        print(f"[eval] {item['question'][:60]:<60} -> {row}")

    return results


def print_summary(results: List[Dict[str, Any]]) -> None:
    ok = [r for r in results if r["error"] is None]
    print("\n=== DeepDive Eval Summary ===")
    print(f"Questions run:        {len(results)}")
    print(f"Completed w/o error:  {len(ok)}/{len(results)}")
    if ok:
        avg_kw = sum(r["keyword_coverage"] for r in ok) / len(ok)
        avg_cite = sum(r["citation_validity"] for r in ok) / len(ok)
        first_pass = sum(1 for r in ok if r["verified_first_pass"]) / len(ok)
        print(f"Avg keyword coverage: {avg_kw:.2f}")
        print(f"Avg citation validity:{avg_cite:.2f}")
        print(f"Verified first pass:  {first_pass:.0%}")


def main():
    parser = argparse.ArgumentParser(description="Run DeepDive's eval harness.")
    parser.add_argument("--limit", type=int, default=None, help="Only run the first N questions.")
    parser.add_argument("--out", type=str, default=None, help="Optional path to write results as JSON.")
    args = parser.parse_args()

    results = run(limit=args.limit)
    print_summary(results)

    if args.out:
        with open(args.out, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nWrote results to {args.out}")


if __name__ == "__main__":
    sys.exit(main())
