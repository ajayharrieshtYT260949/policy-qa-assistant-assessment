import json
from pathlib import Path

import pandas as pd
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
RESULTS_DIR = PROJECT_ROOT / "task-4-golden-evaluation" / "results"

ANSWERS_FILE = RESULTS_DIR / "baseline_answers.json"
METRICS_FILE = RESULTS_DIR / "baseline_ragas_retry.csv"
SUMMARY_FILE = RESULTS_DIR / "baseline_ragas_retry_summary.json"

OLLAMA_URL = "http://localhost:11434"
LLM_MODEL = "qwen2.5:1.5b"
EMBED_MODEL = "nomic-embed-text:latest"


def main():
    print("========== LOADING SAVED BASELINE ANSWERS ==========")

    if not ANSWERS_FILE.exists():
        raise FileNotFoundError(
            f"Baseline answers not found: {ANSWERS_FILE}"
        )

    records = json.loads(
        ANSWERS_FILE.read_text(encoding="utf-8")
    )

    answerable_records = [
        record
        for record in records
        if record["answerable"]
    ]

    print("Total saved answers:", len(records))
    print("Answerable answers:", len(answerable_records))

    ragas_rows = []

    for record in answerable_records:
        ragas_rows.append({
            "user_input": record["question"],
            "response": record["answer"],
            "retrieved_contexts": record["retrieved_contexts"],
            "reference": record["expected_answer"],
        })

    dataset = Dataset.from_list(ragas_rows)

    print("RAGAS dataset rows:", len(ragas_rows))
    print("Dataset columns:", dataset.column_names)

    print("\n========== INITIALIZING LOCAL MODELS ==========")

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

    print("LLM:", LLM_MODEL)
    print("Embeddings:", EMBED_MODEL)

    run_config = RunConfig(
        timeout=300,
        max_retries=2,
        max_wait=10,
        max_workers=1,
    )

    print("\n========== RAGAS CONFIGURATION ==========")
    print("Timeout: 300 seconds")
    print("Maximum retries: 2")
    print("Maximum workers: 1")

    print("\n========== RUNNING RAGAS EVALUATION ==========")
    print("Using saved answers; production pipeline will NOT run again.")

    result = evaluate(
        dataset=dataset,
        metrics=[
            faithfulness,
            answer_relevancy,
            context_precision,
            context_recall,
        ],
        llm=ragas_llm,
        embeddings=ragas_embeddings,
        run_config=run_config,
        raise_exceptions=False,
        show_progress=True,
    )

    metrics_df = result.to_pandas()

    metrics_df.to_csv(
        METRICS_FILE,
        index=False,
    )

    print("\n========== PER-QUESTION METRICS ==========")
    print(metrics_df.to_string(index=False))

    metric_names = [
        "faithfulness",
        "answer_relevancy",
        "context_precision",
        "context_recall",
    ]

    metric_summary = {}

    print("\n========== METRIC COMPLETION CHECK ==========")

    for name in metric_names:
        if name not in metrics_df.columns:
            metric_summary[name] = {
                "successful": 0,
                "missing": len(metrics_df),
                "mean": None,
            }
            continue

        values = metrics_df[name].dropna()

        metric_summary[name] = {
            "successful": int(values.count()),
            "missing": int(metrics_df[name].isna().sum()),
            "mean": (
                round(float(values.mean()), 4)
                if not values.empty
                else None
            ),
        }

        print(
            f"{name}: "
            f"{metric_summary[name]['successful']}/{len(metrics_df)} "
            f"successful | "
            f"mean={metric_summary[name]['mean']}"
        )

    summary = {
        "total_saved_answers": len(records),
        "answerable_questions": len(answerable_records),
        "evaluation_workers": 1,
        "timeout_seconds": 300,
        "max_retries": 2,
        "metrics": metric_summary,
    }

    SUMMARY_FILE.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print("\n========== EVALUATION SUMMARY ==========")
    print(json.dumps(summary, indent=2))

    print("\n========== OUTPUT FILES ==========")
    print("Metrics:", METRICS_FILE)
    print("Summary:", SUMMARY_FILE)

    print("\nSUCCESS: RAGAS-only evaluation completed.")


if __name__ == "__main__":
    main()
