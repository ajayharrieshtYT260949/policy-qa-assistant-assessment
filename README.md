# Policy Q&A Assistant — RAG Assessment

A local-first, citation-aware Policy Q&A Assistant built using Retrieval-Augmented Generation (RAG), hybrid search, vector databases, FastAPI, and locally hosted LLMs.

The system answers company-policy questions using retrieved document evidence, provides source citations, rejects unsupported questions, and evaluates answer quality using a golden dataset and RAGAS.

---

## 1. Project Overview

### Scenario

Build a Policy Q&A Assistant for a company that can answer employee questions using internal policy documents.

The system must:

- Answer questions only using company documents.
- Retrieve relevant information accurately.
- Provide source and page citations.
- Refuse to answer when sufficient evidence is unavailable.
- Support advanced retrieval techniques.
- Validate citations and reduce hallucinations.
- Measure answer quality using a golden evaluation dataset.

### Main Objectives

1. Build an end-to-end RAG indexing and question-answering pipeline.
2. Improve retrieval using hybrid search and reranking.
3. Implement citation validation and hallucination control.
4. Evaluate the system using RAGAS and improve identified failures.

---

## 2. Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python |
| LLM | Ollama — Qwen 2.5 1.5B |
| Embedding model | Ollama — nomic-embed-text |
| Vector database | Qdrant |
| Keyword retrieval | BM25 |
| Hybrid retrieval | Reciprocal Rank Fusion |
| Reranking | Cross-Encoder |
| API framework | FastAPI |
| Data validation | Pydantic |
| Evaluation | RAGAS |
| Testing | Pytest |
| Document processing | PyMuPDF, python-docx |
| Version control | Git and GitHub |

All language-model and embedding inference is designed to run locally using Ollama.

---

## 3. Project Architecture

```text
                COMPANY POLICY DOCUMENTS
                           |
                           v
                  DOCUMENT INGESTION
                           |
                  Load and Parse Files
                           |
                      Chunking
                           |
                     Embeddings
                           |
                           v
                    QDRANT DATABASE
                           |
                           |
USER QUESTION ------------+
       |
       v
 QUERY PROCESSING
       |
       v
 ADVANCED RETRIEVAL
       |
       +---- BM25 Search
       |
       +---- Vector Search
       |
       +---- Hybrid Fusion (RRF)
       |
       +---- Cross-Encoder Reranking
       |
       v
 RELEVANT DOCUMENT CHUNKS
       |
       v
 CONTEXT FORMATTING
       |
       v
 GROUNDED LLM GENERATION
       |
       v
 CITATION VALIDATION
       |
       v
 GROUNDING VALIDATION
       |
       +---- Supported Answer
       |
       +---- Unknown Answer
       |
       v
       API RESPONSE
```

---

# 4. Task 1 — RAG Pipeline with Fallback

### Objective

Build an end-to-end Retrieval-Augmented Generation pipeline that retrieves relevant document chunks and generates answers using only the retrieved context.

### Implementation

The indexing pipeline follows these stages:

1. **Load:** Read the company policy documents.
2. **Parse:** Extract text and document metadata.
3. **Chunk:** Split documents into smaller sections suitable for retrieval.
4. **Embed:** Convert text chunks into numerical vector representations.
5. **Store:** Save embeddings and metadata in Qdrant.

The implementation also uses stable chunk identifiers and supports repeatable ingestion.

### Query Pipeline

When a user asks a question:

1. Convert the question into an embedding.
2. Retrieve the top-k relevant document chunks.
3. Check the retrieval similarity score.
4. Apply the fallback when evidence is insufficient.
5. Build a context-aware prompt.
6. Generate an answer using the local LLM.

### Fallback Mechanism

The system uses a minimum retrieval score threshold.

When retrieved evidence does not meet the configured threshold, the LLM is not called.

The fallback response is:

`I don't have information on that`

### Context Budget Management

Implemented `fit_context(chunks, budget)` to control how much retrieved information is passed to the LLM.

This helps prevent unnecessarily large prompts and keeps context within a configured token budget.

### Key Concepts

- RAG architecture
- Document ingestion
- Text chunking
- Embeddings
- Vector similarity
- Qdrant
- Retrieval fallback
- Context token budgeting

---

# 5. Task 2 — Advanced Retrieval

### Objective

Improve retrieval quality by combining keyword-based and semantic search, followed by reranking.

### BM25 Retrieval

Implemented BM25 using `rank_bm25`.

BM25 identifies relevant documents by matching important terms in the user's query against indexed document text.

It is useful for exact terms, policy names, and specific keywords.

### Vector Retrieval

Vector search uses embeddings to retrieve semantically similar document chunks.

Unlike keyword search, it can identify related meanings even when the wording differs.

### Hybrid Search

Combined BM25 and vector retrieval using Reciprocal Rank Fusion (RRF).

The fusion formula is:

\[
RRF(d)=\sum_{r \in R}\frac{1}{60+rank_r(d)}
\]

Where:

- `d` represents a document.
- `R` represents the retrieval result lists.
- `rank` represents the document's position in each list.
- `60` is the RRF constant.

This combines keyword and semantic retrieval rankings.

### Cross-Encoder Reranking

Implemented a Cross-Encoder reranking stage.

The retrieval pipeline first obtains candidate chunks and then reranks them based on query-document relevance.

The intended flow is:

`Initial candidates → Cross-Encoder → Top relevant chunks`

This improves the relevance of the context supplied to the LLM.

### Query Rewriting

Implemented alternative query phrasing to improve retrieval coverage.

Multiple retrieval results are combined using RRF.

### Metadata Filtering

Retrieval supports metadata filters, including:

- Department
- Year

This helps restrict results to relevant policy versions and departments.

### Key Concepts

- BM25
- Semantic vector search
- Hybrid retrieval
- Reciprocal Rank Fusion
- Cross-Encoder reranking
- Query rewriting
- Metadata filtering

---

# 6. Task 3 — Citations and Hallucination Control

### Objective

Ensure generated answers are grounded in retrieved evidence and provide verifiable document citations.

### Citation Formatting

Retrieved chunks are formatted with source information:

`[Source: file.pdf, Page n]`

The prompt requires the LLM to cite the evidence supporting its answer.

### Citation Parsing

Implemented regular-expression-based citation parsing.

The validation process checks whether cited sources and pages exist in the retrieved chunks.

Citations that do not match retrieved evidence are treated as invalid.

### Prompt Comparison

The assessment considers three prompt strategies:

1. Basic prompting.
2. Answer only using retrieved context.
3. Answer only using retrieved context, cite evidence, and admit when information is unavailable.

The stricter prompting approach is designed to reduce unsupported answers.

### Manual Faithfulness Validation

Answers can be divided into individual claims and checked against retrieved evidence.

This helps identify statements that are not supported by the source documents.

### Grounding Validation

Implemented additional grounding checks to prevent unsupported answers.

The pipeline:

- Validates citations.
- Checks answer evidence coverage.
- Rejects unsupported answers.
- Handles unanswerable questions.
- Combines evidence from chunks belonging to the same source and page.

The multi-chunk grounding improvement prevents a complete answer from being incorrectly rejected merely because its separate claims appear in different chunks on the same page.

### FastAPI Integration

Implemented a protected question-answering API.

The API provides:

- `POST /ask` — Submit a question and receive an answer with source information.
- `GET /health` — Check service health.

API-key protection is implemented for protected endpoints.

### Key Concepts

- Grounded prompting
- Citation extraction
- Citation validation
- Evidence coverage
- Hallucination control
- Manual faithfulness evaluation
- FastAPI
- API-key protection

---

# 7. Task 4 — Golden Dataset and RAGAS Evaluation

### Objective

Evaluate the complete RAG pipeline using a fixed golden dataset and identify opportunities for improvement.

### Golden Dataset

Created:

`task-4-golden-evaluation/data/golden.jsonl`

The dataset contains 15 questions:

| Question Category | Count |
|---|---:|
| Simple questions | 8 |
| Multi-chunk questions | 4 |
| Unanswerable questions | 3 |
| **Total** | **15** |

Each record includes:

- Question ID
- Question type
- Answerability
- Question
- Ground-truth answer
- Expected sources
- Expected pages

### Evaluation Process

1. Load the golden dataset.
2. Run the production RAG pipeline against all questions.
3. Save generated answers and retrieved evidence.
4. Validate citations and expected sources.
5. Check whether unanswerable questions are correctly rejected.
6. Evaluate answer quality using RAGAS.

### RAGAS Metrics

Four metrics are used:

**Faithfulness**

Measures whether the generated answer is supported by the retrieved context.

**Answer Relevancy**

Measures how relevant the generated answer is to the user's question.

**Context Precision**

Measures how relevant the retrieved context is to answering the question.

**Context Recall**

Measures whether the retrieved context contains the information needed to answer the question.

### Initial and Improved Evaluation

A multi-chunk grounding issue was identified in the evaluation process.

The original grounding implementation evaluated evidence coverage against individual chunks. This caused a supported answer to be rejected when its claims were distributed across multiple chunks from the same source and page.

The grounding logic was improved to combine evidence from matching source-page groups.

The production answers were regenerated and RAGAS was executed again.

| Metric | Before Fix | After Fix |
|---|---:|---:|
| Faithfulness | 76.39% | **84.72%** |
| Answer Relevancy | 69.72% | **76.47%** |
| Context Precision | 100% | 100% |
| Context Recall | 100% | 100% |

The improved evaluation showed increases in faithfulness and answer relevancy.

These results are based on the 12 answerable golden questions. The dataset is small and curated, so the results should not be interpreted as a guarantee of performance on arbitrary company documents.

### Additional Evaluation Results

- Source hits: 12/12 answerable questions.
- Correct abstentions: 3/3 unanswerable questions.
- Invalid citations: 0.
- Missing RAGAS metric results: 0.

### Key Concepts

- Golden datasets
- RAGAS
- Faithfulness
- Answer relevancy
- Context precision
- Context recall
- Failure analysis
- Iterative improvement

---

# 8. Project Structure

```text
policy-qa-assistant-assessment/
│
├── documents/
│
├── task-1-rag-pipeline-fallback/
│   ├── src/
│   │   └── rag_pipeline.py
│   └── tests/
│
├── task-2-advanced-retrieval/
│   ├── src/
│   │   └── advanced_retrieval.py
│   └── tests/
│
├── task-3-citations-api/
│   ├── src/
│   │   ├── app.py
│   │   └── citation_pipeline.py
│   └── tests/
│
├── task-4-golden-evaluation/
│   ├── data/
│   │   └── golden.jsonl
│   ├── results/
│   │   ├── baseline_answers.json
│   │   ├── baseline_ragas_retry.csv
│   │   └── baseline_ragas_retry_summary.json
│   ├── src/
│   │   ├── run_baseline.py
│   │   ├── run_ragas_only.py
│   │   └── regenerate_answers.py
│   ├── tests/
│   │   └── test_task4.py
│   └── README.md
│
├── .gitignore
└── requirements.txt
```

---

# 9. Installation and Setup

### Prerequisites

- Python 3.14.8 (the development environment used for this assessment)
- Git
- Ollama
- Required local Ollama models

### Clone the Repository

```powershell
git clone https://github.com/ajayharrieshtYT260949/policy-qa-assistant-assessment.git

cd policy-qa-assistant-assessment
```

### Create a Virtual Environment

```powershell
py -3.14 -m venv .venv

.\.venv\Scripts\Activate.ps1
```

### Install Dependencies

```powershell
python -m pip install --upgrade pip

pip install -r requirements.txt
```

### Prepare Ollama

Install and start Ollama, then pull the required models:

```powershell
ollama pull qwen2.5:1.5b

ollama pull nomic-embed-text:latest
```

Verify the models:

```powershell
ollama list
```

Ensure the Ollama service is running before executing the RAG pipeline.

---

# 10. Testing

The project uses Pytest to validate the individual tasks and the integrated implementation.

Run the complete test suite:

```powershell
python -m pytest -v
```

### Final Test Results

| Task | Tests Passed |
|---|---:|
| Task 1 — RAG Pipeline | 5 |
| Task 2 — Advanced Retrieval | 8 |
| Task 3 — Citations and API | 19 |
| Task 4 — Golden Evaluation | 10 |
| **Total** | **43** |

**Final result: 43 tests passed.**

---

# 11. Important Design Decisions

### Why Ollama?

Ollama allows local LLM and embedding inference without depending on paid external model APIs.

### Why Qdrant?

Qdrant provides vector storage and similarity search, making it suitable for retrieving semantically relevant policy chunks.

### Why Hybrid Retrieval?

BM25 handles exact keyword matching, while vector retrieval handles semantic similarity. Combining them improves retrieval coverage.

### Why Reranking?

Initial retrieval finds candidate documents. A Cross-Encoder provides a more detailed relevance assessment to improve the final ranking.

### Why Citation Validation?

A generated answer should not be trusted merely because it sounds correct. Citations connect the answer to retrieved evidence.

### Why a Golden Dataset?

A fixed dataset allows consistent evaluation and helps identify regressions after implementation changes.

### Why RAGAS?

RAGAS provides structured measurements of faithfulness, answer relevance, context precision, and context recall.

---

# 12. Limitations and Future Improvements

Potential improvements include:

- Expand the golden dataset with more real-world policy questions.
- Evaluate retrieval across larger document collections.
- Improve semantic grounding beyond lexical evidence coverage.
- Migrate deprecated LangChain and RAGAS integrations to their newer supported interfaces.
- Add authentication improvements, structured logging, and API monitoring.
- Add a user interface for employees.
- Benchmark latency and resource usage across different local models.
- Test policy versioning and conflicting policy documents.

---

# 13. Conclusion

This assessment demonstrates the development of a local-first Policy Q&A Assistant through four stages:

1. Building a complete RAG pipeline with retrieval fallback and context management.
2. Improving retrieval using BM25, vector search, hybrid fusion, reranking, and metadata filtering.
3. Implementing citation validation, evidence grounding, hallucination control, and a protected API.
4. Evaluating the system with a golden dataset and RAGAS, then improving multi-chunk grounding based on evaluation findings.

The final implementation passed 43 automated tests and achieved 84.72% faithfulness, 76.47% answer relevancy, 100% context precision, and 100% context recall on the answerable evaluation questions.

**Repository:** https://github.com/ajayharrieshtYT260949/policy-qa-assistant-assessment

**Author:** Ajay Harriesh T.