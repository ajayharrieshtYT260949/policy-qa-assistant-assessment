import json
import sys
import time
from pathlib import Path

from datasets import Dataset
from langchain_community.llms import Ollama
from langchain_community.embeddings import OllamaEmbeddings

from ragas import evaluate
from ragas.run_config import RunConfig
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TASK3_SRC = PROJECT_ROOT / "task-3-citations-api" / "src"

if str(TASK3_SRC) not in sys.path:
    sys.path.insert(0, str(TASK3_SRC))

from citation_pipeline import CitationPipeline, UNKNOWN_ANSWER


DATASET_FILE = (
    PROJECT_ROOT
    / "task-4-golden-evaluation"
    / "data"
    / "golden.jsonl"
)

RESULTS_DIR = (
    PROJECT_ROOT
    / "task-4-golden-evaluation"
    / "results"
)

ANSWERS_FILE = RESULTS_DIR / "baseline_answers.json"
METRICS_FILE = RESULTS_DIR / "baseline_ragas.csv"
SUMMARY_FILE = RESULTS_DIR / "baseline_summary.json"

OLLAMA_URL = "http://localhost:11434"
LLM_MODEL = "qwen2.5:1.5b"
EMBED_MODEL = "nomic-embed-text:latest"


def load_golden_dataset():
    records = [
        json.loads(line)
        for line in DATASET_FILE.read_text(
            encoding="utf-8-sig"
        ).splitlines()
        if line.strip()
    ]

    if len(records) != 15:
        raise ValueError(
            f"Expected 15 golden questions, found {len(records)}"
        )

    return records


def build_production_answer(pipeline, question):
    """
    Mirror CitationPipeline.ask() while retaining retrieved chunks.

    Retrieval happens exactly once. Generation, grounding, and citation
    validation all use the same retrieved chunks.
    """
    chunks = pipeline.retrieve(question)

    if not chunks:
        return {
            "answer": UNKNOWN_ANSWER,
            "chunks": [],
            "sources": [],
            "citations": [],
            "valid_citations": [],
            "invalid_citations": [],
            "missing_citation": False,
            "all_citations_valid": True,
            "no_results": True,
        }

    raw_answer = pipeline.generate(
        question,
        chunks,
        "strict_citations",
    )

    final_answer = pipeline.enforce_grounding(
        raw_answer,
        chunks,
    )

    citation_report = pipeline.validate_citations(
        final_answer,
        chunks,
    )

    unique_sources = []
    seen_sources = set()

    for chunk in chunks:
        key = (
            chunk["source"],
            int(chunk["page"]),
        )

        if key not in seen_sources:
            seen_sources.add(key)

            unique_sources.append({
                "source": chunk["source"],
                "page": int(chunk["page"]),
                "department": chunk.get("department"),
                "year": chunk.get("year"),
                "score": float(chunk.get("score", 0)),
            })

    return {
        "answer": final_answer,
        "chunks": chunks,
        "sources": unique_sources,
        **citation_report,
        "no_results": False,
    }


def run_baseline():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    golden_records = load_golden_dataset()

    print("\n========== INITIALIZING CITATION PIPELINE ==========")

    pipeline = CitationPipeline()

    evaluation_records = []

    try:
        print("\n========== RUNNING 15 GOLDEN QUESTIONS ==========")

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

    print("\n========== SAVING BASELINE ANSWERS ==========")

    ANSWERS_FILE.write_text(
        json.dumps(
            evaluation_records,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print("Saved:", ANSWERS_FILE)

    answerable_records = [
        record
        for record in evaluation_records
        if record["answerable"]
    ]

    unanswerable_records = [
        record
        for record in evaluation_records
        if not record["answerable"]
    ]

    print("\n========== BUILDING RAGAS DATASET ==========")

    ragas_rows = []

    for record in answerable_records:
        ragas_rows.append({
            "user_input": record["question"],
            "response": record["answer"],
            "retrieved_contexts": record["retrieved_contexts"],
            "reference": record["expected_answer"],
        })

    ragas_dataset = Dataset.from_list(ragas_rows)

    print("RAGAS questions:", len(ragas_rows))
    print("Dataset columns:", ragas_dataset.column_names)

    print("\n========== INITIALIZING LOCAL RAGAS MODELS ==========")

    local_llm = Ollama(
        base_url=OLLAMA_URL,
        model=LLM_MODEL,
        temperature=0,
        num_predict=256,
    )

    local_embeddings = OllamaEmbeddings(
        base_url=OLLAMA_URL,
        model=EMBED_MODEL,
    )

    ragas_llm = LangchainLLMWrapper(local_llm)
    ragas_embeddings = LangchainEmbeddingsWrapper(
        local_embeddings
    )

    print("Evaluation LLM:", LLM_MODEL)
    print("Evaluation embeddings:", EMBED_MODEL)

    print("\n========== RUNNING RAGAS EVALUATION ==========")
    print("Metrics: faithfulness, answer_relevancy,")
    print("         context_precision, context_recall")
    print("This may take some time on your CPU.")

    ragas_run_config = RunConfig(
        timeout=300,
        max_retries=2,
        max_wait=10,
        max_workers=2,
    )

    ragas_result = evaluate(
        dataset=ragas_dataset,
        metrics=[
            faithfulness,
            answer_relevancy,
            context_precision,
            context_recall,
        ],
        llm=ragas_llm,
        embeddings=ragas_embeddings,
        run_config=ragas_run_config,
        raise_exceptions=False,
        show_progress=True,
    )

    metrics_df = ragas_result.to_pandas()
    metrics_df.to_csv(
        METRICS_FILE,
        index=False,
    )

    print("\n========== RAGAS PER-QUESTION RESULTS ==========")
    print(metrics_df.to_string(index=False))

    metric_names = [
        "faithfulness",
        "answer_relevancy",
        "context_precision",
        "context_recall",
    ]

    metric_averages = {}

    for metric_name in metric_names:
        if metric_name in metrics_df.columns:
            values = metrics_df[metric_name].dropna()

            metric_averages[metric_name] = (
                round(float(values.mean()), 4)
                if not values.empty
                else None
            )
        else:
            metric_averages[metric_name] = None

    print("\n========== UNANSWERABLE QUESTION RESULTS ==========")

    correct_abstentions = sum(
        record["abstained"]
        for record in unanswerable_records
    )

    abstention_accuracy = (
        correct_abstentions / len(unanswerable_records)
        if unanswerable_records
        else 0
    )

    for record in unanswerable_records:
        print(
            record["id"],
            "|",
            "Correct abstention:",
            record["abstained"],
            "|",
            "Retrieved chunks:",
            len(record["retrieved_contexts"]),
            "|",
            "Answer:",
            record["answer"],
        )

    answerable_source_hits = sum(
        bool(record["source_hit"])
        for record in answerable_records
    )

    source_hit_rate = (
        answerable_source_hits / len(answerable_records)
        if answerable_records
        else 0
    )

    summary = {
        "total_questions": len(evaluation_records),
        "answerable_questions": len(answerable_records),
        "unanswerable_questions": len(unanswerable_records),
        "ragas_question_count": len(ragas_rows),
        "ragas_metric_averages": metric_averages,
        "source_hit_count": answerable_source_hits,
        "source_hit_rate": round(source_hit_rate, 4),
        "correct_abstentions": correct_abstentions,
        "abstention_accuracy": round(
            abstention_accuracy,
            4,
        ),
        "invalid_citation_count": sum(
            len(record["invalid_citations"])
            for record in evaluation_records
        ),
        "average_latency_ms": round(
            sum(
                record["latency_ms"]
                for record in evaluation_records
            ) / len(evaluation_records),
            2,
        ),
    }

    SUMMARY_FILE.write_text(
        json.dumps(
            summary,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n========== BASELINE SUMMARY ==========")
    print(json.dumps(summary, indent=2))

    print("\n========== GENERATED FILES ==========")
    print("Answers:", ANSWERS_FILE)
    print("RAGAS metrics:", METRICS_FILE)
    print("Summary:", SUMMARY_FILE)

    print("\nSUCCESS: Baseline evaluation completed.")


if __name__ == "__main__":
    run_baseline()
