import csv
import json
from collections import Counter
from pathlib import Path


TASK_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = TASK_DIR / "data"
RESULTS_DIR = TASK_DIR / "results"

GOLDEN_FILE = DATA_DIR / "golden.jsonl"
ANSWERS_FILE = RESULTS_DIR / "baseline_answers.json"
RAGAS_CSV = RESULTS_DIR / "baseline_ragas_retry.csv"
RAGAS_SUMMARY = RESULTS_DIR / "baseline_ragas_retry_summary.json"

UNKNOWN_ANSWER = "I don't have information on that"

EXPECTED_METRICS = {
    "faithfulness": 0.8472,
    "answer_relevancy": 0.7647,
    "context_precision": 1.0,
    "context_recall": 1.0,
}


def load_jsonl(path):
    with path.open(encoding="utf-8-sig") as file:
        return [json.loads(line) for line in file if line.strip()]


def load_json(path):
    with path.open(encoding="utf-8-sig") as file:
        return json.load(file)


def test_golden_dataset_has_expected_questions_and_distribution():
    records = load_jsonl(GOLDEN_FILE)

    assert len(records) == 15
    assert len({record["id"] for record in records}) == 15

    counts = Counter(record["type"] for record in records)

    assert counts == {
        "simple": 8,
        "multi_chunk": 4,
        "unanswerable": 3,
    }

    assert sum(record["answerable"] for record in records) == 12
    assert sum(not record["answerable"] for record in records) == 3


def test_golden_dataset_records_have_required_fields():
    records = load_jsonl(GOLDEN_FILE)

    required_fields = {
        "id",
        "type",
        "answerable",
        "question",
        "ground_truth",
        "expected_sources",
        "expected_pages",
    }

    for record in records:
        assert required_fields.issubset(record.keys())
        assert record["question"].strip()
        assert record["ground_truth"].strip()

        if record["answerable"]:
            assert record["expected_sources"]
            assert record["expected_pages"]
        else:
            assert record["expected_sources"] == []
            assert record["expected_pages"] == []
            assert record["ground_truth"] == UNKNOWN_ANSWER


def test_saved_answers_cover_all_golden_questions():
    golden = load_jsonl(GOLDEN_FILE)
    answers = load_json(ANSWERS_FILE)

    assert len(answers) == len(golden)

    golden_ids = {record["id"] for record in golden}
    answer_ids = {record["id"] for record in answers}

    assert answer_ids == golden_ids
    assert len(answer_ids) == len(answers)


def test_all_answerable_questions_have_expected_source_hits():
    answers = load_json(ANSWERS_FILE)

    answerable = [
        record for record in answers
        if record["answerable"]
    ]

    assert len(answerable) == 12

    for record in answerable:
        assert record["source_hit"] is True, record["id"]
        assert record["abstained"] is False, record["id"]

        retrieved_sources = set(record["retrieved_sources"])

        assert set(record["expected_sources"]).issubset(
            retrieved_sources
        ), record["id"]


def test_all_unanswerable_questions_are_correctly_rejected():
    answers = load_json(ANSWERS_FILE)

    unanswerable = [
        record for record in answers
        if not record["answerable"]
    ]

    assert len(unanswerable) == 3

    for record in unanswerable:
        assert record["abstained"] is True, record["id"]
        assert record["answer"] == UNKNOWN_ANSWER, record["id"]
        assert record["citations"] == [], record["id"]


def test_all_saved_citations_are_valid():
    answers = load_json(ANSWERS_FILE)

    for record in answers:
        assert record["all_citations_valid"] is True, record["id"]
        assert record["invalid_citations"] == [], record["id"]

        valid_citations = {
            (item["source"], item["page"])
            for item in record["valid_citations"]
        }

        for citation in record["citations"]:
            assert (
                citation["source"],
                citation["page"],
            ) in valid_citations, record["id"]


def test_answerable_questions_have_expected_source_and_page_citations():
    answers = load_json(ANSWERS_FILE)

    for record in answers:
        if not record["answerable"]:
            continue

        valid_citations = {
            (item["source"], item["page"])
            for item in record["valid_citations"]
        }

        expected_citations = {
            (source, page)
            for source in record["expected_sources"]
            for page in record["expected_pages"]
        }

        assert expected_citations.issubset(
            valid_citations
        ), record["id"]


def test_saved_answers_have_valid_latency_values():
    answers = load_json(ANSWERS_FILE)

    for record in answers:
        assert isinstance(record["latency_ms"], (int, float))
        assert record["latency_ms"] >= 0


def test_final_ragas_summary_has_all_successful_metrics():
    summary = load_json(RAGAS_SUMMARY)

    assert summary["total_saved_answers"] == 15
    assert summary["answerable_questions"] == 12
    assert summary["evaluation_workers"] == 1

    for metric, expected_mean in EXPECTED_METRICS.items():
        result = summary["metrics"][metric]

        assert result["successful"] == 12
        assert result["missing"] == 0
        assert abs(result["mean"] - expected_mean) < 0.0001


def test_final_ragas_csv_contains_all_answerable_questions():
    with RAGAS_CSV.open(
        encoding="utf-8-sig",
        newline="",
    ) as file:
        reader = csv.DictReader(file)
        rows = list(reader)
        columns = set(reader.fieldnames or [])

    expected_columns = {
        "user_input",
        "retrieved_contexts",
        "response",
        "reference",
        "faithfulness",
        "answer_relevancy",
        "context_precision",
        "context_recall",
    }

    assert expected_columns.issubset(columns)
    assert len(rows) == 12

    for row in rows:
        for metric in EXPECTED_METRICS:
            value = float(row[metric])
            assert 0.0 <= value <= 1.0

