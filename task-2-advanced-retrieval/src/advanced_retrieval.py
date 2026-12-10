
import json
import re
import sys
import time
import uuid
from pathlib import Path

from rank_bm25 import BM25Okapi
from qdrant_client import models
from sentence_transformers import CrossEncoder

# Connect to the existing Task 1 implementation.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
TASK1_SRC = PROJECT_ROOT / "task-1-rag-pipeline-fallback" / "src"
sys.path.insert(0, str(TASK1_SRC))

from rag_pipeline import PolicyRAG, COLLECTION_NAME, VECTOR_SIZE


# Configuration
TASK2_COLLECTION = "company_policies_task2"
RESULTS_FILE = (
    PROJECT_ROOT
    / "task-2-advanced-retrieval"
    / "results"
    / "task2_results.json"
)

RERANKER_NAME = "cross-encoder/ms-marco-TinyBERT-L-2-v2"
RRF_K = 60
TOP_K = 10


def tokenize(text):
    """Convert text into lowercase word tokens."""
    return re.findall(r"[a-z0-9]+", text.lower())


def reciprocal_rank_fusion(*ranked_lists, limit=50):
    """Combine search rankings using the RRF formula."""
    scores = {}
    chunks_by_id = {}

    for results in ranked_lists:
        for rank, chunk in enumerate(results, start=1):
            chunk_id = chunk["id"]

            scores[chunk_id] = scores.get(chunk_id, 0) + (
                1 / (RRF_K + rank)
            )
            chunks_by_id[chunk_id] = chunk

    ranked_ids = sorted(
        scores,
        key=scores.get,
        reverse=True,
    )

    return [
        chunks_by_id[chunk_id]
        for chunk_id in ranked_ids[:limit]
    ]


# Six exact-term and six meaning-based questions.
QUESTIONS = [
    {
        "question": "How many casual leave days do employees receive?",
        "expected_section": "3. Casual Leave",
        "expected_source": "leave_policy.txt",
        "type": "exact",
    },
    {
        "question": "What are the remote work core hours?",
        "expected_section": "2. Working Hours",
        "expected_source": "remote_work_policy.txt",
        "type": "exact",
    },
    {
        "question": "What is the expense reimbursement submission deadline?",
        "expected_section": "2. Submission Deadline",
        "expected_source": "expense_reimbursement_policy.txt",
        "type": "exact",
    },
    {
        "question": "What does the remote work policy say about VPN?",
        "expected_section": "3. Security",
        "expected_source": "remote_work_policy.txt",
        "type": "exact",
    },
    {
        "question": "What are the acceptable use rules for company devices?",
        "expected_section": "1. Company Devices",
        "expected_source": "acceptable_use_policy.txt",
        "type": "exact",
    },
    {
        "question": "What should employees do before booking business travel?",
        "expected_section": "1. Travel Approval",
        "expected_source": "travel_policy.txt",
        "type": "exact",
    },
    {
        "question": "How much time off can an employee take when ill?",
        "expected_section": "2. Sick Leave",
        "expected_source": "leave_policy.txt",
        "type": "meaning",
    },
    {
        "question": "During which part of the day must remote employees be reachable?",
        "expected_section": "2. Working Hours",
        "expected_source": "remote_work_policy.txt",
        "type": "meaning",
    },
    {
        "question": "What proof must employees attach to every expense claim?",
        "expected_section": "3. Supporting Documents",
        "expected_source": "expense_reimbursement_policy.txt",
        "type": "meaning",
    },
    {
        "question": "How should staff protect their login credentials and accounts?",
        "expected_section": "1. Password Security",
        "expected_source": "information_security_policy.txt",
        "type": "meaning",
    },
    {
        "question": "Can staff install applications on their work computers without permission?",
        "expected_section": "2. Software Installation",
        "expected_source": "acceptable_use_policy.txt",
        "type": "meaning",
    },
    {
        "question": "What behavior is expected when interacting with colleagues?",
        "expected_section": "1. Professional Behaviour",
        "expected_source": "employee_conduct_policy.txt",
        "type": "meaning",
    },
]


class AdvancedRetriever:

    def __init__(self):
        # Reuse Task 1's local Qdrant connection and embedding model.
        self.rag = PolicyRAG()
        self.client = self.rag.client

        print("Loading Task 1 chunks...")

        records, _ = self.client.scroll(
            collection_name=COLLECTION_NAME,
            limit=1000,
            with_payload=True,
            with_vectors=True,
        )

        self.chunks = []

        for record in records:
            self.chunks.append({
                "id": str(record.id),
                "text": record.payload["text"],
                "source": record.payload["source"],
                "page": record.payload["page"],
                "department": record.payload["department"],
                "year": record.payload["year"],
            })

        if not self.chunks:
            raise RuntimeError(
                "No Task 1 chunks found. Run Task 1 ingestion first."
            )

        print("Loaded chunks:", len(self.chunks))

        # Build a separate Task 2 collection.
        self.create_task2_collection(records)

        # Build the BM25 keyword search index.
        tokenized_chunks = [
            tokenize(chunk["text"])
            for chunk in self.chunks
        ]
        self.bm25 = BM25Okapi(tokenized_chunks)

        # Load a lightweight cross-encoder on CPU.
        print("Loading CPU cross-encoder...")
        self.reranker = CrossEncoder(
            RERANKER_NAME,
            device="cpu",
        )

    def create_task2_collection(self, records):
        """Copy Task 1 vectors into a separate Task 2 collection."""

        if self.client.collection_exists(TASK2_COLLECTION):
            self.client.delete_collection(TASK2_COLLECTION)

        self.client.create_collection(
            collection_name=TASK2_COLLECTION,
            vectors_config=models.VectorParams(
                size=VECTOR_SIZE,
                distance=models.Distance.COSINE,
            ),
        )

        points = []

        for record in records:
            points.append(
                models.PointStruct(
                    id=record.id,
                    vector=record.vector,
                    payload=record.payload,
                )
            )

        # Add one old policy record to demonstrate year filtering.
        old_text = (
            "Remote work hours are from 9:00 AM to 5:00 PM. "
            "DEPARTMENT: HR YEAR: 2023"
        )

        old_point_id = str(
            uuid.uuid5(
                uuid.NAMESPACE_URL,
                "legacy_remote_work_2023",
            )
        )

        points.append(
            models.PointStruct(
                id=old_point_id,
                vector=self.rag.embed(old_text),
                payload={
                    "text": old_text,
                    "source": "legacy_remote_work_policy_2023.txt",
                    "page": 1,
                    "department": "HR",
                    "year": 2023,
                },
            )
        )

        self.client.upsert(
            collection_name=TASK2_COLLECTION,
            points=points,
            wait=True,
        )

        print("Task 2 collection points:", len(points))

    def vector_search(
        self,
        question,
        limit=TOP_K,
        department=None,
        year=None,
    ):
        """Search Qdrant using semantic embeddings."""

        conditions = []

        if department:
            conditions.append(
                models.FieldCondition(
                    key="department",
                    match=models.MatchValue(value=department),
                )
            )

        if year is not None:
            conditions.append(
                models.FieldCondition(
                    key="year",
                    match=models.MatchValue(value=year),
                )
            )

        query_filter = (
            models.Filter(must=conditions)
            if conditions
            else None
        )

        results = self.client.query_points(
            collection_name=TASK2_COLLECTION,
            query=self.rag.embed(question),
            query_filter=query_filter,
            limit=limit,
            with_payload=True,
        ).points

        return [
            {
                "id": str(result.id),
                "text": result.payload["text"],
                "source": result.payload["source"],
                "page": result.payload["page"],
                "department": result.payload["department"],
                "year": result.payload["year"],
                "score": float(result.score),
            }
            for result in results
        ]

    def bm25_search(
        self,
        question,
        limit=TOP_K,
        department=None,
        year=None,
    ):
        """Search documents using keyword matching."""

        query_tokens = tokenize(question)
        scores = self.bm25.get_scores(query_tokens)

        ranked_indices = sorted(
            range(len(scores)),
            key=lambda index: scores[index],
            reverse=True,
        )

        results = []

        for index in ranked_indices:
            # Ignore chunks with no positive keyword relevance.
            if scores[index] <= 0:
                break

            chunk = self.chunks[index]

            if department and chunk["department"] != department:
                continue

            if year is not None and chunk["year"] != year:
                continue

            item = dict(chunk)
            item["score"] = float(scores[index])
            results.append(item)

            if len(results) >= limit:
                break

        return results

    def hybrid_search(self, question, limit=TOP_K):
        """Combine BM25 and vector rankings using RRF."""

        keyword_results = self.bm25_search(
            question,
            limit=50,
        )

        vector_results = self.vector_search(
            question,
            limit=50,
        )

        return reciprocal_rank_fusion(
            keyword_results,
            vector_results,
            limit=limit,
        )

    def rewrite_queries(self, question):
        """Generate three simple alternative question phrasings."""

        return [
            question,
            f"What does company policy say about {question}",
            f"What are the employee rules regarding {question}",
            f"Explain the company requirements for {question}",
        ]

    def rewritten_search(self, question, limit=TOP_K):
        """Search using rewritten queries and combine their rankings."""

        all_results = []

        for rewritten_question in self.rewrite_queries(question):
            results = self.vector_search(
                rewritten_question,
                limit=TOP_K,
            )
            all_results.append(results)

        return reciprocal_rank_fusion(
            *all_results,
            limit=limit,
        )

    def rerank(self, question, candidates, limit=5):
        """Reorder retrieved chunks using cross-encoder scores."""

        if not candidates:
            return []

        pairs = [
            (question, chunk["text"])
            for chunk in candidates
        ]

        scores = self.reranker.predict(
            pairs,
            show_progress_bar=False,
        )

        ranked_results = []

        for chunk, score in zip(candidates, scores):
            item = dict(chunk)
            item["rerank_score"] = float(score)
            ranked_results.append(item)

        ranked_results.sort(
            key=lambda item: item["rerank_score"],
            reverse=True,
        )

        return ranked_results[:limit]

    @staticmethod
    def hit_at_k(results, expected_source, k=3):
        """Check whether the expected document appears in top K."""

        return any(
            chunk["source"] == expected_source
            for chunk in results[:k]
        )

    @staticmethod
    def correct_source_rank(results, expected_source):
        """Find the first rank belonging to the expected document."""

        for rank, chunk in enumerate(results, start=1):
            if chunk["source"] == expected_source:
                return rank

        return None

    def evaluate(self):
        """Compare BM25, vector, hybrid and rewritten retrieval."""

        methods = {
            "bm25": [],
            "vector": [],
            "hybrid": [],
            "rewritten": [],
        }

        reranking_results = []
        latency_results = []

        for number, item in enumerate(QUESTIONS, start=1):
            question = item["question"]
            expected = item["expected_source"]

            print("\n" + "=" * 65)
            print(f"{number:02d}. {question}")

            # BM25 search and latency.
            start = time.perf_counter()
            bm25_results = self.bm25_search(question, limit=TOP_K)
            bm25_ms = (time.perf_counter() - start) * 1000

            # Vector search and latency.
            start = time.perf_counter()
            vector_results = self.vector_search(question, limit=TOP_K)
            vector_ms = (time.perf_counter() - start) * 1000

            # Hybrid retrieval.
            hybrid_results = self.hybrid_search(question)

            # Query rewriting and latency.
            start = time.perf_counter()
            rewritten_results = self.rewritten_search(question)
            rewritten_ms = (time.perf_counter() - start) * 1000

            # Record Hit@3.
            methods["bm25"].append(
                self.hit_at_k(bm25_results, expected)
            )
            methods["vector"].append(
                self.hit_at_k(vector_results, expected)
            )
            methods["hybrid"].append(
                self.hit_at_k(hybrid_results, expected)
            )
            methods["rewritten"].append(
                self.hit_at_k(rewritten_results, expected)
            )

            # Cross-encoder: retrieve up to 50, rerank to top 5.
            candidates = self.vector_search(
                question,
                limit=50,
            )

            reranked = self.rerank(
                question,
                candidates,
                limit=5,
            )

            before_rank = self.correct_source_rank(
                candidates,
                expected,
            )

            after_rank = self.correct_source_rank(
                reranked,
                expected,
            )

            reranking_results.append({
                "question": question,
                "expected_source": expected,
                "candidate_count": len(candidates),
                "correct_source_rank_before": before_rank,
                "correct_source_rank_after": after_rank,
                "top_5_sources": [
                    chunk["source"]
                    for chunk in reranked
                ],
            })

            latency_results.append({
                "question": question,
                "bm25_ms": round(bm25_ms, 2),
                "vector_ms": round(vector_ms, 2),
                "rewritten_ms": round(rewritten_ms, 2),
            })

            print("BM25 Hit@3:", methods["bm25"][-1])
            print("Vector Hit@3:", methods["vector"][-1])
            print("Hybrid Hit@3:", methods["hybrid"][-1])
            print("Rewritten Hit@3:", methods["rewritten"][-1])
            print("Expected source rank before:", before_rank)
            print("Expected source rank after:", after_rank)

        metrics = {}

        for method, results in methods.items():
            hits = sum(results)

            metrics[method] = {
                "hits_at_3": hits,
                "total_questions": len(QUESTIONS),
                "hit_at_3": round(
                    hits / len(QUESTIONS),
                    4,
                ),
            }

        return {
            "task": "Task 2 - Advanced Retrieval",
            "corpus_chunks": len(self.chunks),
            "task2_collection": TASK2_COLLECTION,
            "questions": QUESTIONS,
            "metrics": metrics,
            "reranking": reranking_results,
            "latency": latency_results,
        }

    def metadata_filter_demo(self):
        """Show how department and year filters remove old policies."""

        question = "What are the remote work hours?"

        unfiltered = self.vector_search(
            question,
            limit=10,
        )

        filtered = self.vector_search(
            question,
            limit=10,
            department="HR",
            year=2026,
        )

        old_before = [
            chunk for chunk in unfiltered
            if chunk["year"] == 2023
        ]

        old_after = [
            chunk for chunk in filtered
            if chunk["year"] == 2023
        ]

        result = {
            "question": question,
            "filter": {
                "department": "HR",
                "year": 2026,
            },
            "unfiltered_sources": [
                chunk["source"]
                for chunk in unfiltered
            ],
            "filtered_sources": [
                chunk["source"]
                for chunk in filtered
            ],
            "outdated_policy_before_filter": bool(old_before),
            "outdated_policy_after_filter": bool(old_after),
        }

        print("\n========== METADATA FILTER DEMO ==========")
        print("Outdated policy before filter:", bool(old_before))
        print("Outdated policy after filter:", bool(old_after))
        print("Filtered sources:", result["filtered_sources"])

        return result

    def close(self):
        """Close the local Qdrant connection."""
        self.client.close()


def main():
    retriever = None

    try:
        retriever = AdvancedRetriever()

        results = retriever.evaluate()
        results["metadata_filter"] = retriever.metadata_filter_demo()

        RESULTS_FILE.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with open(RESULTS_FILE, "w", encoding="utf-8") as file:
            json.dump(
                results,
                file,
                indent=4,
            )

        print("\n========== TASK 2 SUMMARY ==========")

        for method, metrics in results["metrics"].items():
            print(
                f"{method}: "
                f"{metrics['hits_at_3']}/"
                f"{metrics['total_questions']} "
                f"({metrics['hit_at_3']})"
            )

        print("\nResults saved to:", RESULTS_FILE)

    finally:
        if retriever is not None:
            retriever.close()


if __name__ == "__main__":
    main()
