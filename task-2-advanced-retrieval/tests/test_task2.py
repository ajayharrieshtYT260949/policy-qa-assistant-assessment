import sys
from pathlib import Path

TASK2_SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(TASK2_SRC))

from advanced_retrieval import (
    AdvancedRetriever,
    tokenize,
    reciprocal_rank_fusion,
)


def test_tokenize_lowercases_and_removes_punctuation():
    result = tokenize("Company POLICY: Remote-Work 2026!")

    assert result == [
        "company", "policy", "remote", "work", "2026"
    ]


def test_reciprocal_rank_fusion_combines_rankings():
    chunk_a = {"id": "a", "source": "leave_policy.txt"}
    chunk_b = {"id": "b", "source": "remote_work_policy.txt"}
    chunk_c = {"id": "c", "source": "travel_policy.txt"}

    results = reciprocal_rank_fusion(
        [chunk_a, chunk_b],
        [chunk_b, chunk_c],
    )

    assert len(results) == 3
    assert results[0]["id"] == "b"


def test_reciprocal_rank_fusion_removes_duplicate_ids():
    chunk_a = {"id": "a", "source": "leave_policy.txt"}
    chunk_b = {"id": "b", "source": "remote_work_policy.txt"}

    results = reciprocal_rank_fusion(
        [chunk_a, chunk_b],
        [chunk_a],
    )

    result_ids = [chunk["id"] for chunk in results]

    assert len(result_ids) == 2
    assert len(set(result_ids)) == 2


def test_reciprocal_rank_fusion_respects_limit():
    chunks = [
        {"id": str(i), "source": f"policy_{i}.txt"}
        for i in range(5)
    ]

    results = reciprocal_rank_fusion(chunks, limit=3)

    assert len(results) == 3


def test_query_rewriting_returns_four_phrasings():
    retriever = AdvancedRetriever.__new__(AdvancedRetriever)

    results = retriever.rewrite_queries(
        "How many casual leave days are allowed?"
    )

    assert len(results) == 4
    assert results[0] == "How many casual leave days are allowed?"
    assert all(isinstance(query, str) for query in results)


def test_hit_at_k_finds_expected_source_in_top_three():
    results = [
        {"source": "remote_work_policy.txt"},
        {"source": "leave_policy.txt"},
        {"source": "expense_reimbursement_policy.txt"},
        {"source": "travel_policy.txt"},
    ]

    assert AdvancedRetriever.hit_at_k(
        results, "expense_reimbursement_policy.txt", k=3
    ) is True


def test_hit_at_k_returns_false_when_source_is_outside_top_three():
    results = [
        {"source": "remote_work_policy.txt"},
        {"source": "leave_policy.txt"},
        {"source": "travel_policy.txt"},
        {"source": "expense_reimbursement_policy.txt"},
    ]

    assert AdvancedRetriever.hit_at_k(
        results, "expense_reimbursement_policy.txt", k=3
    ) is False


def test_correct_source_rank_returns_first_matching_rank():
    results = [
        {"source": "remote_work_policy.txt"},
        {"source": "leave_policy.txt"},
        {"source": "leave_policy.txt"},
    ]

    assert AdvancedRetriever.correct_source_rank(
        results, "leave_policy.txt"
    ) == 2


def test_correct_source_rank_returns_none_when_missing():
    results = [
        {"source": "remote_work_policy.txt"},
        {"source": "leave_policy.txt"},
    ]

    assert AdvancedRetriever.correct_source_rank(
        results, "travel_policy.txt"
    ) is None
