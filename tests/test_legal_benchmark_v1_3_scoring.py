import copy
import importlib.util
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUNNER_PATH = ROOT / "evaluation/legal_retrieval/runners/run_benchmark.py"
V12_PATH = ROOT / "evaluation/legal_retrieval/ground_truth/benchmark_v1.2.json"
V13_PATH = ROOT / "evaluation/legal_retrieval/ground_truth/benchmark_v1.3.json"


def load_runner():
    spec = importlib.util.spec_from_file_location(
        "legal_benchmark_v1_3_test", RUNNER_PATH
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_questions(path):
    truth = json.loads(path.read_text(encoding="utf-8"))
    return {item["id"]: item for item in truth["questions"]}


def answer_with(text):
    return {
        "claims": [{"text": text, "source_ids": ["S1"]}],
        "insufficient_evidence": False,
    }


def test_v1_3_has_50_questions_and_preserves_v1_2_questions_except_two_corrections():
    v12 = json.loads(V12_PATH.read_text(encoding="utf-8"))
    v13 = json.loads(V13_PATH.read_text(encoding="utf-8"))

    assert v12["schema_version"] == "1.2"
    assert v13["schema_version"] == "1.3"
    assert v12["benchmark_id"] != v13["benchmark_id"]
    assert len(v12["questions"]) == len(v13["questions"]) == 50

    expected_questions = copy.deepcopy(v12["questions"])

    for question in expected_questions:
        if question["id"] == "LQ001":
            question["required_facts"] = ["Ms. Kavya Sharma"]
        elif question["id"] == "LQ030":
            question["required_fact_aliases"] = {
                "amendment prevails": ["Amendment No. 1 prevails"]
            }

    assert v13["questions"] == expected_questions


def test_v1_3_lq001_scores_the_answer_critical_name_only():
    runner = load_runner()
    question = load_questions(V13_PATH)["LQ001"]

    metrics = runner.answer_metrics(
        question,
        answer_with("Ms. Kavya Sharma"),
    )

    assert metrics["required_facts"] == ["Ms. Kavya Sharma"]
    assert metrics["matched_required_facts"] == ["Ms. Kavya Sharma"]
    assert metrics["all_required_facts_present"] is True
    assert metrics["answer_correct_under_required_fact_rule"] is True


def test_v1_3_lq030_accepts_only_the_explicit_amendment_precedence_alias():
    runner = load_runner()
    question = load_questions(V13_PATH)["LQ030"]

    answer = answer_with(
        "Original deadline: 15 March 2026. "
        "Revised deadline: 18 March 2026. "
        "Amendment No. 1 prevails."
    )
    metrics = runner.answer_metrics(question, answer)

    assert metrics["matched_required_facts"] == question["required_facts"]
    assert metrics["all_required_facts_present"] is True
    assert metrics["answer_correct_under_required_fact_rule"] is True


def test_precedence_alias_is_not_global_or_semantic_matching():
    runner = load_runner()

    no_alias_question = {
        "answerable": True,
        "required_facts": ["amendment prevails"],
    }
    answer = answer_with("Amendment No. 1 prevails.")

    metrics = runner.answer_metrics(no_alias_question, answer)
    assert metrics["all_required_facts_present"] is False

    unrelated_question = {
        "answerable": True,
        "required_facts": ["amendment applies"],
        "required_fact_aliases": {
            "amendment prevails": ["Amendment No. 1 prevails"]
        },
    }
    metrics = runner.answer_metrics(unrelated_question, answer)
    assert metrics["all_required_facts_present"] is False


def test_v1_2_scoring_remains_unchanged():
    runner = load_runner()
    questions = load_questions(V12_PATH)

    lq001 = runner.answer_metrics(
        questions["LQ001"],
        answer_with("Ms. Kavya Sharma"),
    )
    assert lq001["all_required_facts_present"] is False

    lq030 = runner.answer_metrics(
        questions["LQ030"],
        answer_with(
            "Original deadline: 15 March 2026. "
            "Revised deadline: 18 March 2026. "
            "Amendment No. 1 prevails."
        ),
    )
    assert lq030["all_required_facts_present"] is False
