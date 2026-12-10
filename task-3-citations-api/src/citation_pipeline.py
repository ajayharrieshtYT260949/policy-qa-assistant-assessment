import re
import sys
from pathlib import Path

import requests


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TASK1_SRC = PROJECT_ROOT / "task-1-rag-pipeline-fallback" / "src"

if str(TASK1_SRC) not in sys.path:
    sys.path.insert(0, str(TASK1_SRC))

from rag_pipeline import (
    PolicyRAG,
    LLM_MODEL,
    OLLAMA_URL,
    MIN_SCORE,
    DEFAULT_K,
    DEFAULT_TOKEN_BUDGET,
)


UNKNOWN_ANSWER = "I don't have information on that"

CITATION_PATTERN = re.compile(
    r"\[Source:\s*([^,\]]+),\s*Page\s*(\d+)\]",
    re.IGNORECASE,
)

TOKEN_PATTERN = re.compile(r"[a-z0-9]+")

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can",
    "company", "do", "does", "for", "from", "how", "if", "in",
    "is", "it", "must", "of", "on", "or", "per", "that", "the",
    "their", "they", "this", "to", "what", "when", "which",
    "who", "with", "would", "employees", "employee",
}

UNKNOWN_PHRASES = (
    "i don't have information",
    "i do not have information",
    "the context does not provide",
    "context does not contain",
    "no specific information",
    "no information about",
    "does not specify",
    "does not state",
    "is not specified",
    "isn't specified",
    "not provided in the context",
    "not available in the context",
    "cannot be determined from the context",
)


class CitationPipeline:
    def __init__(self, rag=None):
        self.rag = rag if rag is not None else PolicyRAG()

    @staticmethod
    def parse_citations(answer):
        """Extract source filename and page number from an answer."""
        citations = []

        for match in CITATION_PATTERN.finditer(answer):
            citations.append({
                "source": match.group(1).strip(),
                "page": int(match.group(2)),
            })

        return citations

    @staticmethod
    def validate_citations(answer, retrieved_chunks):
        """Check whether cited source/page pairs exist in retrieved chunks."""
        citations = CitationPipeline.parse_citations(answer)

        retrieved_sources = {
            (chunk["source"], int(chunk["page"]))
            for chunk in retrieved_chunks
        }

        valid_citations = []
        invalid_citations = []

        for citation in citations:
            key = (citation["source"], citation["page"])

            if key in retrieved_sources:
                valid_citations.append(citation)
            else:
                invalid_citations.append(citation)

        normalized_answer = answer.strip().lower()
        is_unknown = normalized_answer == UNKNOWN_ANSWER.lower()

        missing_citation = (
            not is_unknown
            and len(citations) == 0
        )

        return {
            "citations": citations,
            "valid_citations": valid_citations,
            "invalid_citations": invalid_citations,
            "missing_citation": missing_citation,
            "all_citations_valid": (
                len(invalid_citations) == 0
                and not missing_citation
            ),
        }

    @staticmethod
    def is_unknown_answer(answer):
        """Recognize explicit unsupported-answer wording."""
        normalized = answer.strip().lower()

        if normalized == UNKNOWN_ANSWER.lower():
            return True

        return any(
            phrase in normalized
            for phrase in UNKNOWN_PHRASES
        )

    @staticmethod
    def answer_tokens(answer):
        """Return meaningful answer tokens, excluding citation text."""
        answer_without_citations = CITATION_PATTERN.sub("", answer)

        return {
            token
            for token in TOKEN_PATTERN.findall(
                answer_without_citations.lower()
            )
            if token not in STOPWORDS and len(token) > 1
        }

    @staticmethod
    def evidence_coverage(answer, chunk):
        """
        Estimate lexical evidence coverage.

        This is a conservative heuristic, not a semantic entailment model.
        Numerical claims must also occur in the evidence chunk.
        """
        answer_tokens = CitationPipeline.answer_tokens(answer)

        if not answer_tokens:
            return 0.0

        evidence_tokens = set(
            TOKEN_PATTERN.findall(chunk["text"].lower())
        )

        numbers = {
            token
            for token in answer_tokens
            if token.isdigit()
        }

        if not numbers.issubset(evidence_tokens):
            return 0.0

        matched = answer_tokens.intersection(evidence_tokens)

        return len(matched) / len(answer_tokens)

    @staticmethod
    def build_prompt(question, context, prompt_mode):
        if prompt_mode == "basic":
            return f"""Use the following company policy context to answer the question.

Context:
{context}

Question: {question}

Answer:"""

        if prompt_mode == "context_only":
            return f"""Answer ONLY using the information in the context.
Do not use outside knowledge.
If the context does not contain the answer, say:
{UNKNOWN_ANSWER}

Context:
{context}

Question: {question}

Answer:"""

        if prompt_mode == "strict_citations":
            return f"""You are a company policy question-answering assistant.

STRICT RULES:
1. Answer ONLY using facts explicitly stated in the supplied context.
2. Do not use outside knowledge or make assumptions.
3. If the context does not explicitly answer the question, respond with exactly:
{UNKNOWN_ANSWER}
4. Every factual answer must include a citation in this exact format:
[Source: filename.txt, Page 1]
5. Copy source filenames and page numbers exactly as shown in the context.
6. Never invent a document, filename, page number, policy, or fact.
7. Do not claim that a policy does not exist merely because it is absent from the supplied context.
8. Do not add a citation to a statement that the cited text does not support.
9. Keep the answer concise.
10. Return only the answer, without introductory commentary.

Context:
{context}

Question: {question}

Answer:"""

        raise ValueError(f"Unsupported prompt mode: {prompt_mode}")

    def retrieve(self, question, k=DEFAULT_K):
        chunks = self.rag.retrieve(question, k=k)

        return [
            chunk
            for chunk in chunks
            if float(chunk.get("score", 0)) >= MIN_SCORE
        ]

    def generate(self, question, chunks, prompt_mode):
        context = self.rag.fit_context(
            chunks,
            budget=DEFAULT_TOKEN_BUDGET,
        )

        if not context:
            return UNKNOWN_ANSWER

        prompt = self.build_prompt(
            question,
            context,
            prompt_mode,
        )

        response = requests.post(
            f"{OLLAMA_URL}/api/chat",
            json={
                "model": LLM_MODEL,
                "messages": [
                    {
                        "role": "user",
                        "content": prompt,
                    }
                ],
                "stream": False,
                "options": {
                    "temperature": 0,
                },
            },
            timeout=180,
        )

        response.raise_for_status()

        return response.json()["message"]["content"].strip()


    def enforce_grounding(self, answer, chunks):
        """
        Enforce safe production output.

        - Normalize unsupported/negative answers to the exact unknown string.
        - Reject citations that do not match retrieved source/page pairs.
        - Combine evidence chunks only when they share the same source and page.
        - Require lexical evidence coverage for the complete answer.
        - Add a citation only when retrieved evidence supports the answer.
        """

        if self.is_unknown_answer(answer):
            return UNKNOWN_ANSWER

        citation_report = self.validate_citations(answer, chunks)

        if citation_report["invalid_citations"]:
            return UNKNOWN_ANSWER

        # Group chunks by their source and page.
        # This allows multiple chunks from the same page to support
        # different parts of one answer without mixing unrelated sources.
        def group_chunks_by_source_page(selected_chunks):
            grouped = {}

            for chunk in selected_chunks:
                key = (
                    chunk["source"],
                    int(chunk["page"]),
                )

                grouped.setdefault(key, []).append(chunk["text"])

            combined_groups = []

            for (source, page), texts in grouped.items():
                combined_groups.append({
                    "source": source,
                    "page": page,
                    "text": " ".join(texts),
                })

            return combined_groups

        citations = citation_report["citations"]

        if citations:
            cited_groups = []

            for citation in citations:
                matching_chunks = [
                    chunk
                    for chunk in chunks
                    if (
                        citation["source"] == chunk["source"]
                        and citation["page"] == int(chunk["page"])
                    )
                ]

                cited_groups.extend(
                    group_chunks_by_source_page(matching_chunks)
                )

            if not cited_groups:
                return UNKNOWN_ANSWER

            best_coverage = max(
                self.evidence_coverage(answer, group)
                for group in cited_groups
            )

            if best_coverage < 0.50:
                return UNKNOWN_ANSWER

            return answer

        # The model omitted citations.
        # Find the strongest supporting source/page group.
        grouped_chunks = group_chunks_by_source_page(chunks)

        if not grouped_chunks:
            return UNKNOWN_ANSWER

        ranked_groups = sorted(
            grouped_chunks,
            key=lambda group: self.evidence_coverage(answer, group),
            reverse=True,
        )

        best_group = ranked_groups[0]
        best_coverage = self.evidence_coverage(answer, best_group)

        if best_coverage < 0.50:
            return UNKNOWN_ANSWER

        citation = (
            f"[Source: {best_group['source']}, "
            f"Page {best_group['page']}]"
        )

        return f"{answer.rstrip()} {citation}"

    def answer_with_mode(self, question, prompt_mode="strict_citations"):
        if not question or not question.strip():
            raise ValueError("Question cannot be empty.")

        chunks = self.retrieve(question)

        if not chunks:
            return {
                "question": question,
                "answer": UNKNOWN_ANSWER,
                "sources": [],
                "citations": [],
                "valid_citations": [],
                "invalid_citations": [],
                "missing_citation": False,
                "all_citations_valid": True,
                "no_results": True,
                "prompt_mode": prompt_mode,
            }

        answer = self.generate(
            question,
            chunks,
            prompt_mode,
        )

        citation_report = self.validate_citations(
            answer,
            chunks,
        )

        unique_sources = []
        seen_sources = set()

        for chunk in chunks:
            key = (chunk["source"], int(chunk["page"]))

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
            "question": question,
            "answer": answer,
            "sources": unique_sources,
            **citation_report,
            "no_results": False,
            "prompt_mode": prompt_mode,
        }

    def ask(self, question):
        """Generate a production answer using one retrieval pass."""

        if not question or not question.strip():
            raise ValueError("Question cannot be empty.")

        # Retrieve evidence only once.
        chunks = self.retrieve(question)

        if not chunks:
            return {
                "question": question,
                "answer": UNKNOWN_ANSWER,
                "sources": [],
                "citations": [],
                "valid_citations": [],
                "invalid_citations": [],
                "missing_citation": False,
                "all_citations_valid": True,
                "no_results": True,
                "prompt_mode": "strict_citations",
            }

        # Generate the raw answer using the retrieved evidence.
        raw_answer = self.generate(
            question,
            chunks,
            "strict_citations",
        )

        # Enforce grounding using the SAME retrieved chunks.
        final_answer = self.enforce_grounding(
            raw_answer,
            chunks,
        )

        # Validate citations against the SAME retrieved chunks.
        final_report = self.validate_citations(
            final_answer,
            chunks,
        )

        # Build unique source metadata.
        unique_sources = []
        seen_sources = set()

        for chunk in chunks:
            key = (chunk["source"], int(chunk["page"]))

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
            "question": question,
            "answer": final_answer,
            "sources": unique_sources,
            **final_report,
            "no_results": False,
            "prompt_mode": "strict_citations",
        }

    def close(self):
        if hasattr(self.rag, "client") and self.rag.client is not None:
            self.rag.client.close()
