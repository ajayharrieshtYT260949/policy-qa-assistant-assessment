# Task 4 — Golden Dataset Evaluation

## Objective

Evaluate the policy question-answering system against a curated golden
dataset containing answerable, multi-chunk, and unanswerable questions.

The evaluation measures:

- Retrieval source-hit rate
- Correct abstention behavior
- Citation validity
- Faithfulness
- Answer relevancy
- Context precision
- Context recall
- Answer-generation latency

All model inference and evaluation were performed locally.

## Project Structure

```text
task-4-golden-evaluation/
├── data/
│   └── golden.jsonl
├── results/
│   ├── baseline_answers.json
│   ├── baseline_ragas_retry.csv
│   ├── baseline_ragas_retry_summary.json
│   ├── baseline_ragas.csv
│   └── baseline_summary.json
├── src/
│   ├── regenerate_answers.py
│   ├── run_baseline.py
│   └── run_ragas_only.py
└── tests/
    └── test_task4.py
```

## Golden Dataset

The dataset contains 15 manually curated questions.

| Question category | Count |
|---|---:|
| Simple answerable | 8 |
| Multi-chunk answerable | 4 |
| Unanswerable | 3 |
| **Total** | **15** |

The 12 answerable questions cover HR, IT, security, expenses,
remote work, and business travel policies.

The three unanswerable questions test whether the system correctly
rejects questions for which the supplied policies contain no answer.

Each record contains:

- Question ID
- Question category
- Answerability
- Question
- Ground-truth answer
- Expected source documents
- Expected page numbers

## Models and Evaluation Setup

The evaluation uses local Ollama models:

| Component | Model |
|---|---|
| Text embeddings | `nomic-embed-text:latest` |
| Answer generation | `qwen2.5:1.5b` |

RAGAS evaluates the 12 answerable questions.

The three unanswerable questions are evaluated separately through
the application's abstention behavior.

RAGAS uses the local language model and embedding model through
LangChain-compatible wrappers.

No paid API key or cloud inference service is required.

## Evaluation Metrics

### Retrieval and application metrics

**Source hit rate**

Percentage of answerable questions for which the expected source
document was retrieved.

**Correct abstention accuracy**

Percentage of unanswerable questions for which the system correctly
returned the configured unknown-answer response.

**Citation validity**

Checks whether generated citations refer to retrieved evidence
and contain valid source and page references.

### RAGAS metrics

**Faithfulness**

Measures whether the generated answer is supported by the retrieved
contexts.

**Answer relevancy**

Measures how relevant the generated answer is to the user's question.

**Context precision**

Measures whether retrieved contexts are relevant to the question.

**Context recall**

Measures how much of the reference answer's information is represented
in the retrieved contexts.

## Final Evaluation Results

The final regenerated answers were evaluated using the retry evaluation
run. All four RAGAS metrics completed successfully for all 12 answerable
questions.

| Metric | Score | Successful | Missing |
|---|---:|---:|---:|
| Faithfulness | 84.72% | 12 | 0 |
| Answer relevancy | 76.47% | 12 | 0 |
| Context precision | 100% | 12 | 0 |
| Context recall | 100% | 12 | 0 |

### Application-level results

| Metric | Result |
|---|---:|
| Total golden questions | 15 |
| Answerable questions | 12 |
| Unanswerable questions | 3 |
| Expected source hits | 12/12 |
| Source hit rate | 100% |
| Correct abstentions | 3/3 |
| Abstention accuracy | 100% |
| Invalid citations | 0 |

The final answers and their retrieval/citation metadata are saved in:

`results/baseline_answers.json`

The final RAGAS per-question metrics are saved in:

`results/baseline_ragas_retry.csv`

The final aggregate metrics are saved in:

`results/baseline_ragas_retry_summary.json`

The older `baseline_ragas.csv` and `baseline_summary.json` files
belong to an earlier evaluation run. Use the `baseline_ragas_retry`
artifacts as the final evaluation results.

## Running the Evaluation

Run commands from the repository root with the project virtual
environment activated.

### 1. Regenerate production answers

```powershell
python .\task-4-golden-evaluation\src\regenerate_answers.py
```

This runs the production retrieval, generation, citation-validation,
and grounding pipeline against all 15 golden questions.

It updates `results/baseline_answers.json`.

### 2. Run RAGAS evaluation

```powershell
python .\task-4-golden-evaluation\src\run_ragas_only.py
```

This evaluates the saved answers without rerunning production answer
generation.

It updates the final RAGAS CSV and summary JSON.

### 3. Run Task 4 tests

```powershell
python -m pytest .\task-4-golden-evaluation\tests -v
```

### 4. Run the complete project test suite

```powershell
python -m pytest -v
```

## Limitations

- The golden dataset contains only 15 questions and is not representative
  of every possible user query or policy document.
- RAGAS scores are estimates produced using a small local language model
  and should not be interpreted as universal quality guarantees.
- The grounding and citation checks are application-level validation
  mechanisms; lexical evidence coverage does not establish complete
  semantic entailment.
- Results may vary with model versions, prompt changes, retrieval
  configuration, and evaluation settings.
- The evaluation was performed locally on CPU-constrained hardware,
  so latency should not be treated as a production deployment benchmark.

## Conclusion

The final evaluation demonstrates that the policy QA pipeline retrieved
the expected source for all 12 answerable questions, correctly abstained
on all three unanswerable questions, and produced no invalid citations.

The RAGAS results provide additional evidence about answer grounding,
relevancy, and retrieval-context quality on this curated dataset.
