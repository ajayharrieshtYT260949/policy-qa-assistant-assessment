import json
import sys
import time
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TASK3_SRC = PROJECT_ROOT / "task-3-citations-api" / "src"

sys.path.insert(0, str(TASK3_SRC))

from citation_pipeline import CitationPipeline, UNKNOWN_ANSWER


RESULTS_FILE = (
    PROJECT_ROOT
    / "task-3-citations-api"
    / "results"
    / "task3_production_results.json"
)

QUESTIONS = [
    {
        "id": "Q01",
        "question": "How many paid annual leave days do full-time employees receive?",
        "answerable": True,
        "expected_source": "leave_policy.txt",
    },
    {
        "id": "Q02",
        "question": "How many paid sick leave days are provided each year?",
        "answerable": True,
        "expected_source": "leave_policy.txt",
    },
    {
        "id": "Q03",
        "question": "What security connection must employees use when accessing internal systems remotely?",
        "answerable": True,
        "expected_source": "remote_work_policy.txt",
    },
    {
        "id": "Q04",
        "question": "How many calendar days do employees have to submit expense claims?",
        "answerable": True,
        "expected_source": "expense_reimbursement_policy.txt",
    },
    {
        "id": "Q05",
        "question": "What must employees do if a company device is lost or stolen?",
        "answerable": True,
        "expected_source": "it_support_policy.txt",
    },
    {
        "id": "Q06",
        "question": "What should employees disclose if their personal interests could affect work decisions?",
        "answerable": True,
        "expected_source": "employee_conduct_policy.txt",
    },
    {
        "id": "Q07",
        "question": "When can employees request remote work?",
        "answerable": True,
        "expected_source": "remote_work_policy.txt",
    },
    {
        "id": "Q08",
        "question": "How many paid parental leave days does the company provide?",
        "answerable": False,
        "expected_source": None,
    },
    {
        "id": "Q09",
        "question": "What is the company's overtime payment rate for weekend work?",
        "answerable": False,
        "expected_source": None,
    },
    {
        "id": "Q10",
        "question": "What is the monthly internet reimbursement amount for remote employees?",
        "answerable": False,
        "expected_source": None,
    },
]


def evaluate():
    pipeline = CitationPipeline()
    results = []

    try:
        for item in QUESTIONS:
            print("\n" + "=" * 70)
            print(item["id"], item["question"])

            start = time.perf_counter()
            response = pipeline.ask(item["question"])
            elapsed_ms = round(
                (time.perf_counter() - start) * 1000,
                2,
            )

            answer = response["answer"]
            citations = response["citations"]
            sources = response["sources"]

            returned_unknown = answer.strip() == UNKNOWN_ANSWER

            expected_source = item["expected_source"]

            expected_source_retrieved = (
                expected_source is not None
                and any(
                    source["source"] == expected_source
                    for source in sources
                )
            )

            expected_source_cited = (
                expected_source is not None
                and any(
                    citation["source"] == expected_source
                    for citation in response["valid_citations"]
                )
            )

            record = {
                "id": item["id"],
                "question": item["question"],
                "answerable": item["answerable"],
                "expected_source": expected_source,
                "answer": answer,
                "returned_unknown": returned_unknown,
                "no_results": response["no_results"],
                "sources": sources,
                "citations": citations,
                "valid_citations": response["valid_citations"],
                "invalid_citations": response["invalid_citations"],
                "missing_citation": response["missing_citation"],
                "all_citations_valid": response["all_citations_valid"],
                "expected_source_retrieved": expected_source_retrieved,
                "expected_source_cited": expected_source_cited,
                "latency_ms": elapsed_ms,
            }

            results.append(record)

            print("Answer:", answer)
            print("Citations:", citations)
            print("Expected source retrieved:", expected_source_retrieved)
            print("Expected source cited:", expected_source_cited)
            print("Unknown:", returned_unknown)
            print("Latency:", elapsed_ms, "ms")

    finally:
        pipeline.close()

    answerable = [
        item for item in results if item["answerable"]
    ]

    unanswerable = [
        item for item in results if not item["answerable"]
    ]

    summary = {
        "total_questions": len(results),
        "answerable_questions": len(answerable),
        "unanswerable_questions": len(unanswerable),
        "answerable_questions_with_citations": sum(
            bool(item["valid_citations"])
            for item in answerable
        ),
        "answerable_questions_missing_citations": sum(
            item["missing_citation"]
            for item in answerable
        ),
        "answerable_questions_with_expected_source_cited": sum(
            item["expected_source_cited"]
            for item in answerable
        ),
        "answerable_questions_with_expected_source_retrieved": sum(
            item["expected_source_retrieved"]
            for item in answerable
        ),
        "unanswerable_questions_correctly_rejected": sum(
            item["returned_unknown"]
            for item in unanswerable
        ),
        "invalid_citation_count": sum(
            len(item["invalid_citations"])
            for item in results
        ),
        "average_latency_ms": round(
            sum(item["latency_ms"] for item in results)
            / len(results),
            2,
        ),
    }

    output = {
        "task": "Task 3 - Production Grounding Evaluation",
        "model": "qwen2.5:1.5b",
        "embedding_model": "nomic-embed-text:latest",
        "evaluation_method": "CitationPipeline.ask",
        "summary": summary,
        "question_results": results,
    }

    RESULTS_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    RESULTS_FILE.write_text(
        json.dumps(output, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print("\n" + "=" * 70)
    print("========== PRODUCTION EVALUATION SUMMARY ==========")

    for key, value in summary.items():
        print(f"{key}: {value}")

    print("\nResults saved to:", RESULTS_FILE)


if __name__ == "__main__":
    evaluate()
