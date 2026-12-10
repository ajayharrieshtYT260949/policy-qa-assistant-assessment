import json
import time
from pathlib import Path

from run_baseline import (
    RESULTS_DIR,
    ANSWERS_FILE,
    load_golden_dataset,
    build_production_answer,
    UNKNOWN_ANSWER,
    CitationPipeline,
)


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    golden_records = load_golden_dataset()
    evaluation_records = []

    print("\n========== REGENERATING BASELINE ANSWERS ==========")
    print("Using corrected citation grounding logic.")
    print("RAGAS evaluation will NOT run.")

    pipeline = CitationPipeline()

    try:
        for index, golden in enumerate(golden_records, start=1):
            question = golden["question"]

            print(
                f"\n[{index}/{len(golden_records)}] "
                f'{golden["id"]}: {question}'
            )

            start_time = time.perf_counter()

            result = build_production_answer(
                pipeline,
                question,
            )

            latency_ms = (
                time.perf_counter() - start_time
            ) * 1000

            chunks = result["chunks"]

            retrieved_contexts = [
                chunk["text"]
                for chunk in chunks
            ]

            retrieved_sources = sorted({
                chunk["source"]
                for chunk in chunks
            })

            expected_sources = golden["expected_sources"]

            source_hit = (
                any(
                    source in retrieved_sources
                    for source in expected_sources
                )
                if golden["answerable"]
                else None
            )

            abstained = (
                result["answer"].strip() == UNKNOWN_ANSWER
            )

            evaluation_record = {
                "id": golden["id"],
                "type": golden["type"],
                "answerable": golden["answerable"],
                "question": question,
                "expected_answer": golden["ground_truth"],
                "expected_sources": expected_sources,
                "expected_pages": golden["expected_pages"],
                "answer": result["answer"],
                "retrieved_contexts": retrieved_contexts,
                "retrieved_sources": retrieved_sources,
                "sources": result["sources"],
                "citations": result.get("citations", []),
                "valid_citations": result.get(
                    "valid_citations", []
                ),
                "invalid_citations": result.get(
                    "invalid_citations", []
                ),
                "all_citations_valid": result.get(
                    "all_citations_valid", True
                ),
                "no_results": result["no_results"],
                "abstained": abstained,
                "source_hit": source_hit,
                "latency_ms": round(latency_ms, 2),
            }

            evaluation_records.append(evaluation_record)

            print("Answer:", result["answer"])
            print("Retrieved chunks:", len(chunks))
            print("Retrieved sources:", retrieved_sources)
            print("Source hit:", source_hit)
            print("Abstained:", abstained)
            print("Latency:", round(latency_ms, 2), "ms")

    finally:
        pipeline.close()

    ANSWERS_FILE.write_text(
        json.dumps(
            evaluation_records,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print("\n========== REGENERATION SUMMARY ==========")

    answerable = [
        record for record in evaluation_records
        if record["answerable"]
    ]

    unanswerable = [
        record for record in evaluation_records
        if not record["answerable"]
    ]

    source_hits = sum(
        record["source_hit"] is True
        for record in answerable
    )

    correct_abstentions = sum(
        record["abstained"]
        for record in unanswerable
    )

    invalid_citations = sum(
        len(record["invalid_citations"])
        for record in evaluation_records
    )

    false_abstentions = [
        record["id"]
        for record in answerable
        if record["abstained"]
    ]

    print("Total questions:", len(evaluation_records))
    print("Answerable:", len(answerable))
    print("Unanswerable:", len(unanswerable))
    print("Source hits:", f"{source_hits}/{len(answerable)}")
    print(
        "Correct abstentions:",
        f"{correct_abstentions}/{len(unanswerable)}",
    )
    print("Invalid citations:", invalid_citations)
    print("False abstentions:", false_abstentions)

    print("\nSaved updated answers:", ANSWERS_FILE)
    print("SUCCESS: Answer regeneration completed.")


if __name__ == "__main__":
    main()
