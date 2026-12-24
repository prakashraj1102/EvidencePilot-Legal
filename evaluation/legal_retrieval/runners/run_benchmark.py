#!/usr/bin/env python3
"""Run EvidencePilot Legal synthetic benchmark against an already indexed workspace.

Default: hybrid retrieval + reranking + deterministic identifier lookup.
Add --answers to generate non-identifier answers using the selected provider.
The script refuses to use the default/production legal Qdrant path or workspace.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def norm(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip().casefold()


def norm_fact(value: Any) -> str:
    # EVIDENCEPILOT_DURATION_EQUIVALENCE_V1_2
    # Normalize common equivalent forms without using semantic/LLM matching.
    text = norm(value)
    text = re.sub(r"\b(?:1|one)\s+calendar\s+day\b", "one day", text)
    text = re.sub(r"\b1\s+day\b", "one day", text)
    return re.sub(r"[^a-z0-9%]+", "", text)


def page_numbers(row: dict[str, Any]) -> set[int]:
    try:
        start = int(row.get("page_start", row.get("page_number_physical", 0)))
        end = int(row.get("page_end", start))
        return set(range(start, end + 1)) if start > 0 and end >= start else set()
    except (TypeError, ValueError):
        return set()


def get_document_ids(root: Path, workspace_id: str, truth: dict[str, Any]) -> dict[str, str]:
    from evidencepilot.document_registry import DocumentRegistry

    registry = DocumentRegistry(root, workspace_id=workspace_id)
    file_to_id: dict[str, str] = {}
    for row in registry.list_documents(limit=5000):
        filename = row.get("original_filename") or row.get("source_filename") or row.get("filename")
        if filename and row.get("document_id"):
            file_to_id[Path(str(filename)).name] = str(row["document_id"])

    result: dict[str, str] = {}
    missing: list[str] = []
    for key, doc in truth["documents"].items():
        filename = Path(str(doc["filename"])).name
        if filename not in file_to_id:
            missing.append(filename)
        else:
            result[key] = file_to_id[filename]
    if missing:
        raise RuntimeError("Documents missing from evaluation workspace: " + ", ".join(missing))
    return result


def map_gold_chunks(
    truth: dict[str, Any], records: list[dict[str, Any]], doc_ids: dict[str, str]
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Map each page+anchor label to eligible, source-faithful indexed chunk IDs."""
    mapped: dict[str, dict[str, Any]] = {}
    errors: list[str] = []
    for question in truth["questions"]:
        qid = question["id"]
        gold: set[str] = set()
        resolved_pages: list[dict[str, Any]] = []
        for ref in question.get("evidence", []):
            doc_key = ref["document_key"]
            doc_id = doc_ids.get(doc_key)
            if not doc_id:
                errors.append(f"{qid}: unknown document key {doc_key}")
                continue
            anchors = [norm(anchor) for anchor in ref.get("anchors", []) if norm(anchor)]
            for page in ref.get("pages", []):
                candidates = [
                    row for row in records
                    if str(row.get("document_id")) == doc_id and int(page) in page_numbers(row)
                ]
                per_anchor: list[set[str]] = []
                for anchor in anchors:
                    ids = {
                        str(row["chunk_id"]) for row in candidates
                        if anchor in norm(row.get("text"))
                    }
                    if not ids:
                        errors.append(f"{qid}: anchor {anchor!r} not found in indexed chunks ({doc_key}, page {page})")
                    per_anchor.append(ids)
                if per_anchor:
                    common = set.intersection(*per_anchor) if all(per_anchor) else set()
                    # Prefer a chunk carrying all anchors. If source text was split,
                    # retain the exact chunks carrying each individual anchor.
                    page_ids = common or set.union(*per_anchor)
                else:
                    page_ids = set()
                gold.update(page_ids)
                resolved_pages.append({
                    "document_key": doc_key,
                    "document_id": doc_id,
                    "page": int(page),
                    "role": ref.get("role", "primary"),
                    "anchors": ref.get("anchors", []),
                    "chunk_ids": sorted(page_ids),
                })
        if question["answerable"] and not gold:
            errors.append(f"{qid}: answerable question has no mapped evidence chunks")
        mapped[qid] = {
            "gold_chunk_ids": sorted(gold),
            "evidence_pages": resolved_pages,
            "answerable": bool(question["answerable"]),
        }
    return mapped, errors


class TimedRetriever:
    def __init__(self, inner: Any):
        self.inner = inner
        self.last_seconds = 0.0

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)

    def retrieve(self, *args: Any, **kwargs: Any):
        started = time.perf_counter()
        try:
            return self.inner.retrieve(*args, **kwargs)
        finally:
            self.last_seconds = time.perf_counter() - started

    def close(self):
        self.inner.close()


class TimedReranker:
    def __init__(self, inner: Any):
        self.inner = inner
        self.last_seconds = 0.0

    def rerank(self, *args: Any, **kwargs: Any):
        started = time.perf_counter()
        try:
            return self.inner.rerank(*args, **kwargs)
        finally:
            self.last_seconds = time.perf_counter() - started

    def close(self):
        self.inner.close()


def ranking_metrics(ids: list[str], gold: set[str], k: int) -> dict[str, Any]:
    if not gold:
        return {f"hit@{k}": None, f"recall@{k}": None, f"mrr@{k}": None}
    top = ids[:k]
    matched = len(set(top) & gold)
    first = next((rank for rank, chunk_id in enumerate(ids, 1) if chunk_id in gold), None)
    return {
        f"hit@{k}": bool(matched),
        f"recall@{k}": matched / len(gold),
        f"mrr@{k}": (1.0 / first) if first and first <= k else 0.0,
    }


def claims_text(answer: dict[str, Any]) -> str:
    claims = answer.get("claims") or []
    if isinstance(claims, list):
        text = "\n".join(str(item.get("text", "")) for item in claims if isinstance(item, dict))
        if text.strip():
            return text
    for key in ("answer", "answer_text", "response", "text", "summary"):
        value = answer.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return ""


def answer_metrics(question: dict[str, Any], answer: dict[str, Any]) -> dict[str, Any]:
    text = claims_text(answer)
    normalized = norm_fact(text)
    required = [str(item) for item in question.get("required_facts", [])]
    aliases_by_fact = question.get("required_fact_aliases") or {}
    matched = []

    for item in required:
        accepted_forms = [item]
        aliases = aliases_by_fact.get(item, []) if isinstance(aliases_by_fact, dict) else []
        if isinstance(aliases, str):
            aliases = [aliases]
        if isinstance(aliases, list):
            accepted_forms.extend(str(alias) for alias in aliases)

        if any(
            norm_fact(form) and norm_fact(form) in normalized
            for form in accepted_forms
        ):
            matched.append(item)
    insufficient = bool(answer.get("insufficient_evidence"))
    if question["answerable"]:
        complete = bool(required) and len(matched) == len(required)
        correct = complete and not insufficient
        abstention = None
    else:
        complete = None
        correct = insufficient
        abstention = insufficient
    return {
        "insufficient_evidence": insufficient,
        "required_facts": required,
        "matched_required_facts": matched,
        "required_fact_recall": len(matched) / len(required) if required else None,
        "all_required_facts_present": complete,
        "answer_correct_under_required_fact_rule": correct,
        "abstention_correct": abstention,
        "claim_text": text,
        "response_warnings": answer.get("response_warnings", []),
    }


def citation_metrics(
    question: dict[str, Any], answer: dict[str, Any], gold_chunk_ids: list[str]
) -> dict[str, Any]:
    """Score citations against exact gold chunks, not merely the same PDF page."""
    register = answer.get("source_register") or {}
    if isinstance(register, list):
        entries = {
            str(item.get("source_id")): item for item in register
            if isinstance(item, dict) and item.get("source_id")
        }
    elif isinstance(register, dict):
        entries = register
    else:
        entries = {}

    claims = answer.get("claims") or []
    cited_ids = sorted({
        str(source_id)
        for claim in claims if isinstance(claim, dict)
        for source_id in (claim.get("source_ids") or [])
    })
    gold = {str(item) for item in gold_chunk_ids}
    cited_details: list[dict[str, Any]] = []
    supported_ids: set[str] = set()
    cited_gold: set[str] = set()
    unknown_ids: list[str] = []

    for source_id in cited_ids:
        entry = entries.get(source_id)
        if not isinstance(entry, dict):
            unknown_ids.append(source_id)
            continue
        chunk_id = str(entry.get("chunk_id") or "")
        supported = bool(chunk_id and chunk_id in gold)
        if supported:
            supported_ids.add(source_id)
            cited_gold.add(chunk_id)
        cited_details.append({
            "source_id": source_id,
            "chunk_id": chunk_id or None,
            "document_id": entry.get("document_id"),
            "page_start": entry.get("page_start"),
            "page_end": entry.get("page_end"),
            "matches_exact_gold_chunk": supported,
        })

    precision = len(supported_ids) / len(cited_ids) if cited_ids else 0.0
    coverage = len(cited_gold) / len(gold) if gold else None
    return {
        "cited_source_ids": cited_ids,
        "unknown_source_ids": unknown_ids,
        "citation_precision_by_exact_gold_chunk": precision if question["answerable"] else None,
        "evidence_chunk_coverage": coverage,
        "all_gold_chunks_cited": (cited_gold == gold) if gold else None,
        "unsupported_source_ids": sorted(set(cited_ids) - supported_ids),
        "cited_sources": cited_details,
    }

def average(values: list[float]) -> float | None:
    return round(statistics.mean(values), 4) if values else None


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    semantic = [row for row in rows if row.get("retrieval_mode") == "hybrid"]
    with_answer = [row for row in rows if isinstance(row.get("answer_evaluation"), dict)]
    answerable = [row for row in with_answer if row.get("answerable")]
    unanswerable = [row for row in with_answer if not row.get("answerable")]

    def vals(items: list[dict[str, Any]], section: str, metric: str) -> list[float]:
        return [float(row[section][metric]) for row in items if row.get(section) and isinstance(row[section].get(metric), (int, float))]

    return {
        "question_count": len(rows),
        "hybrid_question_count": len(semantic),
        "identifier_lookup_question_count": sum(row.get("retrieval_mode") == "identifier_lookup" for row in rows),
        "retrieval": {
            "hybrid_hit_rate_at_20": average(vals(semantic, "retrieval_metrics", "hybrid_hit@20")),
            "hybrid_recall_at_20": average(vals(semantic, "retrieval_metrics", "hybrid_recall@20")),
            "hybrid_mrr_at_20": average(vals(semantic, "retrieval_metrics", "hybrid_mrr@20")),
            "reranked_hit_rate_at_5": average(vals(semantic, "retrieval_metrics", "reranked_hit@5")),
            "reranked_recall_at_5": average(vals(semantic, "retrieval_metrics", "reranked_recall@5")),
            "reranked_mrr_at_5": average(vals(semantic, "retrieval_metrics", "reranked_mrr@5")),
        },
        "answers": {
            "evaluated_question_count": len(with_answer),
            "answerable_question_count": len(answerable),
            "answerable_required_fact_complete_rate": average(vals(answerable, "answer_evaluation", "all_required_facts_present")),
            "answerable_correct_rate_under_required_fact_rule": average(vals(answerable, "answer_evaluation", "answer_correct_under_required_fact_rule")),
            "unanswerable_count": len(unanswerable),
            "unanswerable_abstention_accuracy": average(vals(unanswerable, "answer_evaluation", "abstention_correct")),
            "answer_generation_failure_count": sum(bool(row.get("answer_evaluation", {}).get("generation_failed")) for row in with_answer),
            "mean_citation_precision_exact_gold_chunk": average(vals(answerable, "citation_evaluation", "citation_precision_by_exact_gold_chunk")),
            "mean_evidence_chunk_coverage": average(vals(answerable, "citation_evaluation", "evidence_chunk_coverage")),
        },
        "by_category": {},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", default="legal_eval_v1_20261218")
    parser.add_argument("--qdrant-path", default="data/qdrant_evidencepilot_legal_eval_v1")
    parser.add_argument("--collection", default="evidencepilot_legal_eval_v1")
    parser.add_argument("--candidate-k", type=int, default=20)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--provider", choices=("phi4", "gemini"), default="phi4",
                        help="Answer-generation provider; phi4 remains the default.")
    parser.add_argument("--model", default="phi4-mini:3.8b", help="Local Ollama model.")
    parser.add_argument("--gemini-model", default=None,
                        help="Gemini model override; defaults to GEMINI_MODEL or the Free Tier model.")
    parser.add_argument("--answers", action="store_true",
                        help="Generate answers for general questions using the selected provider.")
    parser.add_argument("--question-ids", help="Optional comma-separated IDs for a focused rerun, e.g. LQ014.")
    parser.add_argument(
        "--ground-truth",
        default="benchmark_v1.2.json",
        help="Ground-truth filename under evaluation/legal_retrieval/ground_truth, or an absolute JSON path.",
    )
    args = parser.parse_args()

    script = Path(__file__).resolve()
    root = script.parents[3]
    if args.provider == "gemini":
        from dotenv import load_dotenv
        load_dotenv(root / ".env", override=False)
    if args.workspace in {"local_default", "legal_d7909dd293024fd181a31188118d0020"}:
        raise SystemExit("Refusing to evaluate a production/default workspace.")
    qdrant_path = Path(args.qdrant_path)
    if not qdrant_path.is_absolute():
        qdrant_path = root / qdrant_path
    if qdrant_path.resolve() == (root / "data/qdrant_evidencepilot_legal").resolve():
        raise SystemExit("Refusing to use the production Legal Qdrant directory.")
    if args.candidate_k < 1 or args.top_k < 1 or args.top_k > args.candidate_k:
        raise SystemExit("Require candidate-k >= 1 and 1 <= top-k <= candidate-k.")

    base = root / "evaluation" / "legal_retrieval"
    truth_path = Path(args.ground_truth).expanduser()
    if not truth_path.is_absolute():
        truth_path = base / "ground_truth" / truth_path
    if not truth_path.is_file():
        raise SystemExit(f"Ground-truth file not found: {truth_path}")
    truth_path = truth_path.resolve()
    truth = json.loads(truth_path.read_text(encoding="utf-8"))
    if args.question_ids:
        selected_ids = {part.strip() for part in args.question_ids.split(",") if part.strip()}
        known_ids = {item["id"] for item in truth["questions"]}
        unknown_ids = selected_ids - known_ids
        if unknown_ids:
            raise SystemExit("Unknown question IDs: " + ", ".join(sorted(unknown_ids)))
        truth["questions"] = [item for item in truth["questions"] if item["id"] in selected_ids]
        if not truth["questions"]:
            raise SystemExit("No questions selected.")

    from evidencepilot.legal_answer_generation import (
        LocalAnswerError,
        LocalLegalAnswerGenerator,
        identify_requested_identifier_type,
    )
    from evidencepilot.gemini_answer_generation import (
        GeminiAnswerError,
        GeminiLegalAnswerGenerator,
    )
    from evidencepilot.legal_retrieval import LegalRetrievalService
    from evidencepilot.library_retrieval import LibraryHybridRetriever
    from evidencepilot.reranking import CrossEncoderReranker

    print("[1/4] Resolving registered documents and validating indexed corpus...")
    doc_ids = get_document_ids(root, args.workspace, truth)
    actual_retriever = LibraryHybridRetriever(
        project_root=root,
        workspace_id=args.workspace,
        qdrant_path=qdrant_path,
        collection_name=args.collection,
        device=args.device,
        load_search_components=True,
    )
    mapped, mapping_errors = map_gold_chunks(truth, actual_retriever.corpus_records, doc_ids)
    if mapping_errors:
        actual_retriever.close()
        print("Ground-truth to chunk mapping failed:")
        for error in mapping_errors[:100]:
            print(" -", error)
        return 2
    print(f"Validated {len(actual_retriever.corpus_records)} indexed chunks across {len(doc_ids)} documents.")
    print(f"Mapped evidence for {sum(bool(item['gold_chunk_ids']) for item in mapped.values())} questions.")

    print("[2/4] Loading cross-encoder and identifier corpus...")
    timed_retriever = TimedRetriever(actual_retriever)
    actual_reranker = CrossEncoderReranker(device=args.device)
    timed_reranker = TimedReranker(actual_reranker)
    service = LegalRetrievalService(
        root, args.workspace, retriever=timed_retriever, reranker=timed_reranker
    )
    identifier_corpus = service.indexed_corpus_for_identifier_lookup()
    # Identifier questions always use this local deterministic implementation.
    identifier_generator = LocalLegalAnswerGenerator(model=args.model)

    generator = None
    answer_model = None

    if args.answers:
        if args.provider == "phi4":
            generator = identifier_generator
            generator.ensure_model_available()
            answer_model = generator.model
        else:
            generator = GeminiLegalAnswerGenerator(model=args.gemini_model)
            answer_model = generator.model

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_dir = base / "results" / (
        f"{run_id}_{args.provider}_{'answers' if args.answers else 'retrieval'}"
    )
    output_dir.mkdir(parents=True, exist_ok=False)
    filename_to_id = {Path(doc["filename"]).name: doc_ids[key] for key, doc in truth["documents"].items()}
    truth_with_docs = dict(truth)
    rows_out: list[dict[str, Any]] = []

    print(f"[3/4] Evaluating {len(truth['questions'])} questions..." + (" (answers enabled)" if args.answers else " (retrieval only)"))
    try:
        for index, question in enumerate(truth["questions"], 1):
            qid = question["id"]
            gold = set(mapped[qid]["gold_chunk_ids"])
            identifier_type = identify_requested_identifier_type(question["query"])
            is_identifier = bool(identifier_type)
            timed_retriever.last_seconds = 0.0
            timed_reranker.last_seconds = 0.0
            row: dict[str, Any] = {
                "question_id": qid,
                "category": question["category"],
                "query": question["query"],
                "answerable": bool(question["answerable"]),
                "retrieval_mode": "identifier_lookup" if is_identifier else "hybrid",
                "identifier_type": identifier_type,
                "answer_provider": (
                    "deterministic_identifier_lookup"
                    if is_identifier else args.provider if args.answers else None
                ),
                "gold_chunk_ids": sorted(gold),
                "expected_answer": question.get("expected_answer"),
            }
            print(f"  [{index:02d}/{len(truth['questions'])}] {qid} {question['category']} ", end="", flush=True)
            try:
                search_started = time.perf_counter()
                search_result = service.search(
                    question["query"],
                    candidate_k=args.candidate_k,
                    top_k=args.top_k,
                    identifier_lookup_only=is_identifier,
                )
                search_wall = time.perf_counter() - search_started
                hybrid_rows = search_result.get("hybrid_candidates", [])
                final_rows = search_result.get("results", [])
                hybrid_ids = [str(item["chunk_id"]) for item in hybrid_rows]
                final_ids = [str(item["chunk_id"]) for item in final_rows]
                if not is_identifier:
                    row["retrieval_metrics"] = {
                        **{f"hybrid_{key}": value for key, value in ranking_metrics(hybrid_ids, gold, args.candidate_k).items()},
                        **{f"reranked_{key}": value for key, value in ranking_metrics(final_ids, gold, args.top_k).items()},
                    }
                row["timings"] = {
                    "hybrid_seconds": round(timed_retriever.last_seconds, 4),
                    "reranker_seconds": round(timed_reranker.last_seconds, 4),
                    "search_wall_seconds": round(search_wall, 4),
                }
                row["hybrid_candidates"] = [
                    {"chunk_id": item.get("chunk_id"), "rank": item.get("rank"),
                     "dense_rank": item.get("dense_rank"), "bm25_rank": item.get("bm25_rank")}
                    for item in hybrid_rows
                ]
                row["reranked_results"] = [
                    {"chunk_id": item.get("chunk_id"), "reranker_rank": item.get("reranker_rank"),
                     "hybrid_rank": item.get("hybrid_rank"), "document_id": item.get("document_id"),
                     "page_start": item.get("page_start"), "page_end": item.get("page_end"),
                     "section_title": item.get("section_title"), "structure_type": item.get("structure_type")}
                    for item in final_rows
                ]

                # Always evaluate exact identifier lookup; it does not call the LLM.
                should_answer = args.answers or is_identifier
                if should_answer:
                    answer_started = time.perf_counter()
                    try:
                        selected_generator = (
                            identifier_generator if is_identifier else generator
                        )
                        if selected_generator is None:
                            raise RuntimeError(
                                "Answer generation was requested without a configured provider."
                            )

                        answer = selected_generator.generate(
                            question["query"], final_rows, args.workspace,
                            max_sources=5,
                            identifier_corpus=identifier_corpus if is_identifier else None,
                        )
                    except (LocalAnswerError, GeminiAnswerError) as exc:
                        # Preserve strict source-ID validation. A rejected model answer is
                        # a generation failure, not a successful abstention.
                        row["answer_generation_error"] = f"{type(exc).__name__}: {exc}"
                        row["answer_generation_status"] = (
                            exc.category
                            if isinstance(exc, GeminiAnswerError)
                            else "generation_error"
                        )
                        failed_answer = {
                            "claims": [], "insufficient_evidence": False,
                            "response_warnings": ["The model output failed answer validation; no answer was returned."],
                        }
                        row["answer_evaluation"] = answer_metrics(question, failed_answer)
                        row["answer_evaluation"]["generation_failed"] = True
                        row["citation_evaluation"] = citation_metrics(question, {}, sorted(gold))
                    else:
                        row["timings"]["answer_wall_seconds"] = round(time.perf_counter() - answer_started, 4)
                        row["answer"] = answer
                        row["answer_evaluation"] = answer_metrics(question, answer)
                        row["citation_evaluation"] = citation_metrics(question, answer, sorted(gold))
                        metrics = answer.get("metrics") or {}
                        if metrics:
                            row["timings"]["generator_metrics"] = metrics
                        if is_identifier:
                            expected_facts = question.get("required_facts", [])
                            row["identifier_lookup_correct"] = all(
                                norm_fact(fact) in norm_fact(claims_text(answer)) for fact in expected_facts
                            ) if question["answerable"] else bool(answer.get("insufficient_evidence"))
                if row.get("answer_evaluation", {}).get("generation_failed"):
                    row["status"] = "completed_with_generation_error"
                else:
                    row["status"] = "completed"
                if is_identifier:
                    correct = row.get("identifier_lookup_correct")
                    print(f"identifier lookup {'PASS' if correct else 'CHECK'}")
                elif row.get("retrieval_metrics"):
                    metric_value = row["retrieval_metrics"].get(f"reranked_recall@{args.top_k}")
                    display_value = f"{metric_value:.2f}" if isinstance(metric_value, (int, float)) else "N/A"
                    print(f"Recall@{args.top_k}={display_value}")
                else:
                    print("completed")
            except Exception as exc:
                row["status"] = "error"
                row["error"] = f"{type(exc).__name__}: {exc}"
                print("ERROR:", row["error"])
            rows_out.append(row)
    finally:
        service.close()

    results_path = output_dir / "question_results.jsonl"
    with results_path.open("w", encoding="utf-8") as handle:
        for row in rows_out:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = aggregate(rows_out)
    for category in sorted({row["category"] for row in rows_out}):
        group = [row for row in rows_out if row["category"] == category]
        category_summary = aggregate(group)
        summary["by_category"][category] = {
            "question_count": len(group),
            "hybrid_recall_at_20": category_summary["retrieval"]["hybrid_recall_at_20"],
            "reranked_recall_at_5": category_summary["retrieval"]["reranked_recall_at_5"],
            "reranked_mrr_at_5": category_summary["retrieval"]["reranked_mrr_at_5"],
        }
    manifest = {
        "run_id": output_dir.name,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "benchmark_id": truth.get("benchmark_id"),
        "corpus_id": truth.get("corpus_id"),
        "ground_truth_version": truth_path.name,
        "ground_truth_schema_version": truth.get("schema_version"),
        "selected_question_ids": [item["id"] for item in truth["questions"]],
        "workspace_id": args.workspace,
        "qdrant_path": str(qdrant_path),
        "qdrant_collection": args.collection,
        "indexed_documents": len(doc_ids),
        "indexed_chunks": len(actual_retriever.corpus_records),
        "candidate_k": args.candidate_k,
        "top_k": args.top_k,
        "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
        "reranker_model": getattr(actual_reranker, "model_name", None),
        "answer_generation_enabled": bool(args.answers),
        "selected_provider": args.provider,
        "answer_provider": args.provider if args.answers else None,
        "answer_model": answer_model,
        "identifier_answer_provider": "local_deterministic_lookup",
    }
    (output_dir / "ground_truth_chunk_mapping.json").write_text(
        json.dumps(mapped, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (output_dir / "run_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print("\n[4/4] Benchmark summary")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("\nSaved results:", output_dir)
    print("Question results:", results_path)
    accepted_statuses = {"completed", "completed_with_generation_error"}
    return 0 if all(row.get("status") in accepted_statuses for row in rows_out) else 1


if __name__ == "__main__":
    raise SystemExit(main())
