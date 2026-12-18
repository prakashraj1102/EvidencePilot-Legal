#!/usr/bin/env python3
"""Re-score a saved Legal benchmark run under ground-truth v1.2 without LLM calls."""
from __future__ import annotations

import argparse
import importlib.util
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, help="Existing *_answers result directory")
    parser.add_argument("--merge-dir", help="Optional partial rerun folder; its question IDs replace matching old rows")
    args = parser.parse_args()

    script = Path(__file__).resolve()
    base = script.parents[1]
    truth_path = base / "ground_truth" / "benchmark_v1.2.json"
    truth = json.loads(truth_path.read_text(encoding="utf-8"))
    questions = {row["id"]: row for row in truth["questions"]}

    runner_path = script.with_name("run_benchmark.py")
    spec = importlib.util.spec_from_file_location("legal_benchmark_v1_1", runner_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load benchmark scoring helpers: {runner_path}")
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)

    input_dir = Path(args.input_dir).expanduser().resolve()
    source_path = input_dir / "question_results.jsonl"
    rows = read_jsonl(source_path)
    positions = {str(row["question_id"]): index for index, row in enumerate(rows)}

    if args.merge_dir:
        merge_path = Path(args.merge_dir).expanduser().resolve() / "question_results.jsonl"
        for row in read_jsonl(merge_path):
            qid = str(row["question_id"])
            if qid in positions:
                rows[positions[qid]] = row
            else:
                positions[qid] = len(rows)
                rows.append(row)

    rescored = 0
    for row in rows:
        qid = str(row.get("question_id") or "")
        question = questions.get(qid)
        if question is None:
            raise RuntimeError(f"Question {qid} is absent from ground_truth v1.1.")
        answer = row.get("answer")

        # These errors occurred after the answer was generated, during progress formatting.
        if row.get("error", "").startswith("TypeError: unsupported format string passed to NoneType") and isinstance(answer, dict):
            row.pop("error", None)
            row["status"] = "completed"

        if isinstance(answer, dict):
            row["answer_evaluation"] = runner.answer_metrics(question, answer)
            row["citation_evaluation"] = runner.citation_metrics(
                question, answer, row.get("gold_chunk_ids") or []
            )
            if row.get("identifier_type"):
                if question["answerable"]:
                    facts = question.get("required_facts", [])
                    row["identifier_lookup_correct"] = all(
                        runner.norm_fact(fact) in runner.norm_fact(runner.claims_text(answer))
                        for fact in facts
                    )
                else:
                    row["identifier_lookup_correct"] = bool(answer.get("insufficient_evidence")) and not bool(answer.get("claims"))
            rescored += 1
            continue

        error = str(row.get("error") or row.get("answer_generation_error") or "")
        if "LocalAnswerError" in error or row.get("answer_generation_status") == "rejected_by_validation":
            failed_answer = {
                "claims": [],
                "insufficient_evidence": False,
                "response_warnings": ["The model output failed answer validation; no answer was returned."],
            }
            row["answer_evaluation"] = runner.answer_metrics(question, failed_answer)
            row["answer_evaluation"]["generation_failed"] = True
            row["citation_evaluation"] = runner.citation_metrics(
                question, {}, row.get("gold_chunk_ids") or []
            )
            row["answer_generation_error"] = error
            row["answer_generation_status"] = "rejected_by_validation"
            row["status"] = "completed_with_generation_error"
            rescored += 1

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_dir = input_dir.parent / f"{input_dir.name}_rescored_v1_1_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=False)
    results_path = output_dir / "question_results.jsonl"
    write_jsonl(results_path, rows)

    summary = runner.aggregate(rows)
    for category in sorted({row["category"] for row in rows}):
        group = [row for row in rows if row["category"] == category]
        part = runner.aggregate(group)
        summary["by_category"][category] = {
            "question_count": len(group),
            "hybrid_recall_at_20": part["retrieval"]["hybrid_recall_at_20"],
            "reranked_recall_at_5": part["retrieval"]["reranked_recall_at_5"],
            "reranked_mrr_at_5": part["retrieval"]["reranked_mrr_at_5"],
        }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_run": str(input_dir),
        "merged_run": str(Path(args.merge_dir).resolve()) if args.merge_dir else None,
        "ground_truth_version": "benchmark_v1.2.json",
        "rescoring_only_no_llm_calls": True,
        "rescored_question_count": rescored,
        "question_count": len(rows),
    }
    (output_dir / "rescore_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Re-scored {rescored} question records without LLM calls.")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("Results:", output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
