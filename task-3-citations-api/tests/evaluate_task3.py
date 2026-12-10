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
    / "task3_results.json"
)

QUESTIONS = [
    {
        "id": "Q01",
        "question": "How many paid annual leave days do full-time employees receive?",
        "answerable": True,
        "expected_answer": "20 days",
        "expected_source": "leave_policy.txt",
    },
    {
        "id": "Q02",
        "question": "How many paid sick leave days are provided each year?",
        "answerable": True,
        "expected_answer": "10 days",
        "expected_source": "leave_policy.txt",
    },
    {
        "id": "Q03",
        "question": "What security connection must employees use when accessing internal systems remotely?",
        "answerable": True,
        "expected_answer": "company VPN",
        "expected_source": "remote_work_policy.txt",
    },
    {
        "id": "Q04",
        "question": "How many calendar days do employees have to submit expense claims?",
        "answerable": True,
        "expected_answer": "30 calendar days",
        "expected_source": "expense_reimbursement_policy.txt",
    },
    {
        "id": "Q05",
        "question": "What must employees do if a company device is lost or stolen?",
        "answerable": True,
        "expected_answer": "report it to IT immediately",
        "expected_source": "it_support_policy.txt",
    },
    {
        "id": "Q06",
        "question": "What should employees disclose if their personal interests could affect work decisions?",
        "answerable": True,
        "expected_answer": "conflicts of interest",
        "expected_source": "employee_conduct_policy.txt",
    },
    {
        "id": "Q07",
        "question": "When can employees request remote work?",
        "answerable": True,
        "expected_answer": "after completing their probation period",
        "expected_source": "remote_work_policy.txt",
    },
    {
        "id": "Q08",
        "question": "How many paid parental leave days does the company provide?",
        "answerable": False,
        "expected_answer": None,
        "expected_source": None,
    },
    {
        "id": "Q09",
        "question": "What is the company's overtime payment rate for weekend work?",
        "answerable": False,
        "expected_answer": None,
        "expected_source": None,
    },
    {
        "id": "Q10",
        "question": "What is the monthly internet reimbursement amount for remote employees?",
        "answerable": False,
        "expected_answer": None,
        "expected_source": None,
    },
]

PROMPT_MODES = [
    "basic",
    "context_only",
    "strict_citations",
]


def evaluate():
    pipeline = CitationPipeline()
    all_results = []
    manual_reviews = []

    try:
        for item in QUESTIONS:
            print("\n" + "=" * 70)
            print(item["id"], item["question"])

            start = time.perf_counter()
            chunks = pipeline.retrieve(item["question"])
            retrieval_ms = round(
                (time.perf_counter() - start) * 1000,
                2,
            )

            question_results = {
                "id": item["id"],
                "question": item["question"],
                "answerable": item["answerable"],
                "expected_answer": item["expected_answer"],
                "expected_source": item["expected_source"],
                "retrieved_sources": [
                    {
                        "source": chunk["source"],
                        "page": chunk["page"],
                        "score": round(float(chunk["score"]), 4),
                    }
                    for chunk in chunks
                ],
                "retrieval_ms": retrieval_ms,
                "prompts": {},
            }

            for mode in PROMPT_MODES:
                if not chunks:
                    answer = UNKNOWN_ANSWER
                    citation_report = {
                        "citations": [],
                        "valid_citations": [],
                        "invalid_citations": [],
                        "missing_citation": False,
                        "all_citations_valid": True,
                    }
                else:
                    answer = pipeline.generate(
                        item["question"],
                        chunks,
                        mode,
                    )

                    citation_report = pipeline.validate_citations(
                        answer,
                        chunks,
                    )

                is_unknown = answer.strip().lower().startswith(
                    UNKNOWN_ANSWER.lower()
                )

                result = {
                    "answer": answer,
                    "returned_unknown": is_unknown,
                    **citation_report,
                }

                question_results["prompts"][mode] = result

                print(f"\n[{mode}]")
                print(answer)
                print(
                    "Citations valid:",
                    result["all_citations_valid"],
                )

            strict_answer = question_results["prompts"][
                "strict_citations"
            ]["answer"]

            if len(manual_reviews) < 5:
                manual_reviews.append({
                    "question_id": item["id"],
                    "question": item["question"],
                    "answer": strict_answer,
                    "faithfulness_score_0_to_1": None,
                    "review_status": "pending_manual_review",
                    "review_notes": "",
                })

            all_results.append(question_results)

    finally:
        pipeline.close()

    summary = {}

    for mode in PROMPT_MODES:
        mode_results = [
            item["prompts"][mode]
            for item in all_results
        ]

        summary[mode] = {
            "total_questions": len(mode_results),
            "unknown_answers": sum(
                result["returned_unknown"]
                for result in mode_results
            ),
            "answers_with_citations": sum(
                bool(result["citations"])
                for result in mode_results
            ),
            "missing_citations": sum(
                result["missing_citation"]
                for result in mode_results
            ),
            "invalid_citations": sum(
                len(result["invalid_citations"])
                for result in mode_results
            ),
            "answers_with_all_citations_valid": sum(
                result["all_citations_valid"]
                for result in mode_results
            ),
        }

    output = {
        "task": "Task 3 - Citation-Aware Policy Q&A API",
        "model": "qwen2.5:1.5b",
        "embedding_model": "nomic-embed-text:latest",
        "question_count": len(QUESTIONS),
        "answerable_questions": sum(
            item["answerable"] for item in QUESTIONS
        ),
        "unanswerable_questions": sum(
            not item["answerable"] for item in QUESTIONS
        ),
        "prompt_comparison": summary,
        "question_results": all_results,
        "manual_faithfulness_review": manual_reviews,
    }

    RESULTS_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    RESULTS_FILE.write_text(
        json.dumps(output, indent=4),
        encoding="utf-8",
    )

    print("\n========== TASK 3 PROMPT COMPARISON ==========")

    for mode, metrics in summary.items():
        print(f"\n{mode}")
        for key, value in metrics.items():
            print(f"  {key}: {value}")

    print("\nResults saved to:", RESULTS_FILE)
    print(
        "\nManual faithfulness review required for the "
        "five strict-prompt answers in the results file."
    )


if __name__ == "__main__":
    evaluate()
