import sys
from pathlib import Path
import tiktoken

sys.path.insert(
    0,
    str(Path(__file__).resolve().parent.parent / "src")
)

from rag_pipeline import PolicyRAG, MIN_SCORE, ENCODING


answerable = [
    "How many annual leave days are provided each year?",
    "How many sick leave days can employees take?",
    "How many casual leave days do employees receive?",
    "What are the core working hours for remote employees?",
    "How many days are allowed for expense claim submission?",
    "Who must approve software installation?",
]

unanswerable = [
    "Who won the 2024 Olympic men's football tournament?",
    "What is the capital city of France?",
    "What will the weather be tomorrow?",
    "Who invented the telephone?",
]

rag = PolicyRAG()

try:
    print("========== TEN-QUESTION RETRIEVAL EVALUATION ==========")
    print("Fallback threshold:", MIN_SCORE)

    for category, questions in [
        ("ANSWERABLE", answerable),
        ("UNANSWERABLE", unanswerable),
    ]:
        print(f"\n--- {category} QUESTIONS ---")

        for question in questions:
            results = rag.retrieve(question, k=4)
            score = results[0]["score"] if results else 0

            status = "PASS" if (
                results and score >= MIN_SCORE
            ) else "FALLBACK"

            print(f"\nQuestion: {question}")
            print(f"Top score: {score:.4f}")
            print(f"Expected category: {category}")
            print(f"Retrieval decision: {status}")

    print("\n========== CONTEXT TOKEN BUDGET TEST ==========")

    question = "What leave benefits do employees receive?"

    for k in [2, 5, 10]:
        chunks = rag.retrieve(question, k=k)
        context = rag.fit_context(chunks, budget=100)
        token_count = len(ENCODING.encode(context))

        print(
            f"k={k} | Retrieved={len(chunks)} | "
            f"Context tokens={token_count} | "
            f"Within budget={token_count <= 100}"
        )

finally:
    rag.client.close()
