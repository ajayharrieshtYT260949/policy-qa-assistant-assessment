import sys
from pathlib import Path

sys.path.insert(
    0,
    str(Path(__file__).resolve().parent.parent / "src")
)

from rag_pipeline import PolicyRAG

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
    print("========== ANSWERABLE QUESTIONS ==========")

    for question in answerable:
        print(f"\nQuestion: {question}")
        print("Answer:", rag.answer(question))

    print("\n========== UNANSWERABLE QUESTIONS ==========")

    for question in unanswerable:
        answer = rag.answer(question)

        print(f"\nQuestion: {question}")
        print("Answer:", answer)
        print(
            "Fallback:",
            answer.strip().lower() == "i don't have information on that"
        )

finally:
    rag.client.close()
