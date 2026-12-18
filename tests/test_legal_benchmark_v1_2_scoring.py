import importlib.util
import json
from pathlib import Path

RUNNER_PATH = Path("evaluation/legal_retrieval/runners/run_benchmark.py")
TRUTH_PATH = Path("evaluation/legal_retrieval/ground_truth/benchmark_v1.2.json")


def load_runner():
    spec = importlib.util.spec_from_file_location("legal_benchmark_v1_2_test", RUNNER_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_one_day_duration_forms_normalize_equivalently():
    runner = load_runner()
    assert runner.norm_fact("one day") == runner.norm_fact("1 calendar day")
    assert runner.norm_fact("one calendar day") == runner.norm_fact("1 day")


def test_lq035_accepts_one_calendar_day_answer():
    runner = load_runner()
    question = {
        "answerable": True,
        "required_facts": ["18 March 2026", "19 March 2026", "one day"],
    }
    answer = {
        "claims": [{"text": "Due 18 March 2026; received 19 March 2026; 1 calendar day later.", "source_ids": ["S1"]}],
        "insufficient_evidence": False,
    }
    metrics = runner.answer_metrics(question, answer)
    assert metrics["all_required_facts_present"] is True


def test_lq040_requires_only_the_elapsed_duration():
    truth = json.loads(TRUTH_PATH.read_text(encoding="utf-8"))
    question = next(item for item in truth["questions"] if item["id"] == "LQ040")
    assert question["required_facts"] == ["one calendar day"]
    assert question["expected_answer"] == "One calendar day later."


def test_lq040_scores_a_direct_duration_answer_as_complete():
    runner = load_runner()
    question = {"answerable": True, "required_facts": ["one calendar day"]}
    answer = {
        "claims": [{"text": "The handover occurred 1 calendar day later.", "source_ids": ["S1"]}],
        "insufficient_evidence": False,
    }
    metrics = runner.answer_metrics(question, answer)
    assert metrics["all_required_facts_present"] is True
    assert metrics["answer_correct_under_required_fact_rule"] is True
