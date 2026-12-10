import sys
from pathlib import Path

from fastapi.testclient import TestClient


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TASK3_SRC = PROJECT_ROOT / "task-3-citations-api" / "src"

sys.path.insert(0, str(TASK3_SRC))

from citation_pipeline import CitationPipeline
from app import create_app


class FakeRAG:
    def __init__(self, chunks=None):
        self.chunks = chunks or []
        self.client = None

    def retrieve(self, question, k=4):
        return self.chunks

    def fit_context(self, chunks, budget=1800):
        return "\n\n".join(
            f"[Source: {chunk['source']}, Page {chunk['page']}]\n"
            f"{chunk['text']}"
            for chunk in chunks
        )


def sample_chunk():
    return {
        "text": (
            "Full-time employees receive 20 days of paid annual leave "
            "per calendar year."
        ),
        "source": "leave_policy.txt",
        "page": 1,
        "department": "HR",
        "year": 2026,
        "score": 0.91,
    }


def test_parse_citations_extracts_source_and_page():
    answer = (
        "Employees receive 20 days of annual leave. "
        "[Source: leave_policy.txt, Page 1]"
    )

    citations = CitationPipeline.parse_citations(answer)

    assert citations == [
        {
            "source": "leave_policy.txt",
            "page": 1,
        }
    ]


def test_valid_citation_matches_retrieved_chunk():
    answer = (
        "Employees receive 20 days of annual leave. "
        "[Source: leave_policy.txt, Page 1]"
    )

    report = CitationPipeline.validate_citations(
        answer,
        [sample_chunk()],
    )

    assert len(report["valid_citations"]) == 1
    assert report["invalid_citations"] == []
    assert report["missing_citation"] is False
    assert report["all_citations_valid"] is True


def test_invalid_citation_is_detected():
    answer = (
        "Employees receive 30 days of annual leave. "
        "[Source: fake_policy.txt, Page 9]"
    )

    report = CitationPipeline.validate_citations(
        answer,
        [sample_chunk()],
    )

    assert report["invalid_citations"] == [
        {
            "source": "fake_policy.txt",
            "page": 9,
        }
    ]
    assert report["all_citations_valid"] is False


def test_missing_citation_is_detected():
    answer = "Employees receive 20 days of paid annual leave."

    report = CitationPipeline.validate_citations(
        answer,
        [sample_chunk()],
    )

    assert report["missing_citation"] is True
    assert report["all_citations_valid"] is False


def test_unknown_answer_does_not_require_citation():
    report = CitationPipeline.validate_citations(
        "I don't have information on that",
        [sample_chunk()],
    )

    assert report["missing_citation"] is False
    assert report["all_citations_valid"] is True


def test_empty_retrieval_returns_no_results():
    pipeline = CitationPipeline(rag=FakeRAG([]))

    result = pipeline.ask("What is the company overtime policy?")

    assert result["no_results"] is True
    assert result["sources"] == []
    assert result["answer"] == "I don't have information on that"


def test_api_health_endpoint():
    pipeline = CitationPipeline(rag=FakeRAG([sample_chunk()]))
    client = TestClient(
        create_app(
            pipeline=pipeline,
            api_key="test-key",
        )
    )

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_api_rejects_missing_or_invalid_api_key():
    pipeline = CitationPipeline(rag=FakeRAG([sample_chunk()]))
    client = TestClient(
        create_app(
            pipeline=pipeline,
            api_key="test-key",
        )
    )

    response = client.post(
        "/ask",
        json={"question": "How many annual leave days are provided?"},
    )

    assert response.status_code == 401


def test_api_returns_answer_and_sources(monkeypatch):
    pipeline = CitationPipeline(rag=FakeRAG([sample_chunk()]))

    monkeypatch.setattr(
        pipeline,
        "generate",
        lambda question, chunks, prompt_mode: (
            "Employees receive 20 days of paid annual leave. "
            "[Source: leave_policy.txt, Page 1]"
        ),
    )

    client = TestClient(
        create_app(
            pipeline=pipeline,
            api_key="test-key",
        )
    )

    response = client.post(
        "/ask",
        headers={"X-API-Key": "test-key"},
        json={
            "question": "How many annual leave days are provided?"
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["no_results"] is False
    assert data["sources"][0]["source"] == "leave_policy.txt"
    assert data["all_citations_valid"] is True


def test_api_returns_404_when_no_relevant_results():
    pipeline = CitationPipeline(rag=FakeRAG([]))

    client = TestClient(
        create_app(
            pipeline=pipeline,
            api_key="test-key",
        )
    )

    response = client.post(
        "/ask",
        headers={"X-API-Key": "test-key"},
        json={
            "question": "What is the company overtime policy?"
        },
    )

    assert response.status_code == 404
    assert (
        response.json()["detail"]["error"]
        == "no_relevant_policy_results"
    )


def test_grounding_rejects_fabricated_citation():
    pipeline = CitationPipeline(rag=FakeRAG([sample_chunk()]))

    answer = (
        "Employees receive 20 days of annual leave. "
        "[Source: overtime_policy.txt, Page 2]"
    )

    result = pipeline.enforce_grounding(
        answer,
        [sample_chunk()],
    )

    assert result == "I don't have information on that"


def test_grounding_adds_citation_when_evidence_supports_answer():
    pipeline = CitationPipeline(rag=FakeRAG([sample_chunk()]))

    answer = "Employees receive 20 days of paid annual leave."

    result = pipeline.enforce_grounding(
        answer,
        [sample_chunk()],
    )

    assert result.endswith(
        "[Source: leave_policy.txt, Page 1]"
    )

def test_grounding_combines_evidence_from_same_source_and_page():
    pipeline = CitationPipeline(rag=FakeRAG([sample_chunk()]))

    first_chunk = sample_chunk()
    first_chunk["text"] = (
        "Suspected security incidents must be reported "
        "to the IT security team immediately."
    )

    second_chunk = sample_chunk()
    second_chunk["text"] = (
        "Sensitive company information must only be stored "
        "in approved company systems."
    )

    answer = (
        "Suspected security incidents must be reported "
        "to the IT security team immediately, and sensitive "
        "company information must only be stored in approved "
        "company systems."
    )

    result = pipeline.enforce_grounding(
        answer,
        [first_chunk, second_chunk],
    )

    assert result.endswith(
        "[Source: leave_policy.txt, Page 1]"
    )


def test_grounding_rejects_unsupported_claim():
    pipeline = CitationPipeline(rag=FakeRAG([sample_chunk()]))

    answer = (
        "Employees receive 30 days of paid annual leave."
    )

    result = pipeline.enforce_grounding(
        answer,
        [sample_chunk()],
    )

    assert result == "I don't have information on that"


def test_grounding_normalizes_unknown_answer():
    pipeline = CitationPipeline(rag=FakeRAG([sample_chunk()]))

    answer = (
        "The context does not provide information "
        "about paid parental leave."
    )

    result = pipeline.enforce_grounding(
        answer,
        [sample_chunk()],
    )

    assert result == "I don't have information on that"


def test_grounding_rejects_citation_that_does_not_support_claim():
    pipeline = CitationPipeline(rag=FakeRAG([sample_chunk()]))

    answer = (
        "The company provides a monthly internet allowance "
        "of 5000 rupees. "
        "[Source: leave_policy.txt, Page 1]"
    )

    result = pipeline.enforce_grounding(
        answer,
        [sample_chunk()],
    )

    assert result == "I don't have information on that"


def test_production_ask_uses_only_one_retrieval(monkeypatch):
    pipeline = CitationPipeline(rag=FakeRAG([sample_chunk()]))

    retrieval_calls = []
    original_retrieve = pipeline.retrieve

    def tracked_retrieve(question, k=4):
        retrieval_calls.append(question)
        return original_retrieve(question, k=k)

    monkeypatch.setattr(pipeline, "retrieve", tracked_retrieve)

    monkeypatch.setattr(
        pipeline,
        "generate",
        lambda question, chunks, prompt_mode: (
            "Employees receive 20 days of paid annual leave."
        ),
    )

    result = pipeline.ask("How many annual leave days are provided?")

    assert len(retrieval_calls) == 1
    assert result["no_results"] is False
    assert result["all_citations_valid"] is True
    assert result["answer"].endswith(
        "[Source: leave_policy.txt, Page 1]"
    )


def test_production_ask_rejects_unsupported_answer(monkeypatch):
    pipeline = CitationPipeline(rag=FakeRAG([sample_chunk()]))

    monkeypatch.setattr(
        pipeline,
        "generate",
        lambda question, chunks, prompt_mode: (
            "Employees receive 30 days of paid annual leave."
        ),
    )

    result = pipeline.ask("How many annual leave days are provided?")

    assert result["answer"] == "I don't have information on that"
    assert result["citations"] == []
    assert result["missing_citation"] is False
    assert result["all_citations_valid"] is True


def test_production_ask_rejects_fabricated_citation(monkeypatch):
    pipeline = CitationPipeline(rag=FakeRAG([sample_chunk()]))

    monkeypatch.setattr(
        pipeline,
        "generate",
        lambda question, chunks, prompt_mode: (
            "Employees receive 20 days of annual leave. "
            "[Source: fake_policy.txt, Page 9]"
        ),
    )

    result = pipeline.ask("How many annual leave days are provided?")

    assert result["answer"] == "I don't have information on that"
    assert result["citations"] == []
    assert result["invalid_citations"] == []
    assert result["all_citations_valid"] is True
