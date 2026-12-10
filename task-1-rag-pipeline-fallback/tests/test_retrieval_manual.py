import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from rag_pipeline import PolicyRAG


rag = PolicyRAG()

questions = [
    "How many casual leave days do employees receive?",
    "What are the core working hours for remote employees?",
    "How many days do employees have to submit expense claims?",
    "What security measures are required for company accounts?",
    "Who won the 2024 Olympic men's football tournament?",
]

try:
    print("========== SEMANTIC RETRIEVAL TESTS ==========")

    for question in questions:
        results = rag.retrieve(question, k=3)

        print(f"\nQuestion: {question}")
        if results:
            for index, item in enumerate(results, start=1):
                print(
                    f"{index}. {item['source']} | "
                    f"Score: {item['score']:.4f} | "
                    f"{item['text'][:100]}"
                )
        else:
            print("No results found.")

    print("\n========== ANSWER GENERATION TESTS ==========")

    for question in questions:
        print(f"\nQuestion: {question}")
        print("Answer:", rag.answer(question, k=4))

finally:
    rag.client.close()

