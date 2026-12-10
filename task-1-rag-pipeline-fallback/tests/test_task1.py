
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

SRC = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(SRC))

import rag_pipeline
from rag_pipeline import PolicyRAG, COLLECTION_NAME, MIN_SCORE, ENCODING


@pytest.fixture
def rag():
    instance = PolicyRAG()
    yield instance
    instance.client.close()


def test_qdrant_contains_all_chunks(rag):
    count = rag.client.count(
        collection_name=COLLECTION_NAME,
        exact=True,
    ).count

    assert count == 40


def test_retrieval_finds_correct_leave_policy(rag):
    results = rag.retrieve(
        "How many casual leave days do employees receive?",
        k=4,
    )

    assert results
    assert results[0]["source"] == "leave_policy.txt"
    assert "6 days" in results[0]["text"]
    assert results[0]["score"] >= MIN_SCORE


def test_context_stays_within_token_budget(rag):
    chunks = rag.retrieve(
        "What leave benefits do employees receive?",
        k=10,
    )

    context = rag.fit_context(chunks, budget=100)
    token_count = len(ENCODING.encode(context))

    assert token_count <= 100


def test_unanswerable_question_does_not_call_llm(rag):
    original_post = rag_pipeline.requests.post

    def guarded_post(url, *args, **kwargs):
        if url.endswith("/api/chat"):
            pytest.fail("LLM must not be called for unsupported questions")
        return original_post(url, *args, **kwargs)

    with patch.object(
        rag_pipeline.requests,
        "post",
        side_effect=guarded_post,
    ):
        answer = rag.answer(
            "Who won the 2024 Olympic men's football tournament?"
        )

    assert answer == "I don't have information on that"


def test_unanswerable_retrieval_is_below_threshold(rag):
    results = rag.retrieve(
        "What is the capital city of France?",
        k=4,
    )

    assert results
    assert results[0]["score"] < MIN_SCORE
