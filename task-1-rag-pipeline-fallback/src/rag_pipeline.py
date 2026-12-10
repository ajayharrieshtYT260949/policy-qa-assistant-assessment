import hashlib
import re
import uuid
from pathlib import Path

import requests
import tiktoken
from qdrant_client import QdrantClient, models


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DOCUMENTS_DIR = PROJECT_ROOT / "documents"
QDRANT_PATH = PROJECT_ROOT / ".qdrant"
COLLECTION_NAME = "company_policies"

OLLAMA_URL = "http://localhost:11434"
EMBED_MODEL = "nomic-embed-text:latest"
LLM_MODEL = "qwen2.5:1.5b"

VECTOR_SIZE = 768
DEFAULT_K = 4
MIN_SCORE = 0.60
DEFAULT_TOKEN_BUDGET = 1800

ENCODING = tiktoken.get_encoding("cl100k_base")


class PolicyRAG:
    def __init__(self):
        self.client = QdrantClient(path=str(QDRANT_PATH))

    def embed(self, text):
        response = requests.post(
            f"{OLLAMA_URL}/api/embed",
            json={"model": EMBED_MODEL, "input": text},
            timeout=120,
        )
        response.raise_for_status()
        return response.json()["embeddings"][0]

    def parse_metadata(self, text):
        department = re.search(r"^DEPARTMENT:\s*(.+)$", text, re.MULTILINE)
        year = re.search(r"^YEAR:\s*(\d{4})$", text, re.MULTILINE)

        return {
            "department": department.group(1).strip() if department else "GENERAL",
            "year": int(year.group(1)) if year else 0,
        }

    def split_chunks(self, text):
        paragraphs = [
            paragraph.strip()
            for paragraph in re.split(r"\n\s*\n", text)
            if paragraph.strip()
        ]

        return paragraphs

    def ingest(self):
        if not DOCUMENTS_DIR.exists():
            raise FileNotFoundError(f"Documents folder not found: {DOCUMENTS_DIR}")

        files = sorted(DOCUMENTS_DIR.glob("*.txt"))
        if not files:
            raise ValueError("No .txt policy documents found.")

        chunks = []

        for file_path in files:
            text = file_path.read_text(encoding="utf-8-sig")
            metadata = self.parse_metadata(text)

            for index, chunk_text in enumerate(self.split_chunks(text)):
                stable_key = f"{file_path.name}:{index}:{chunk_text}"
                point_id = str(uuid.uuid5(uuid.NAMESPACE_URL, stable_key))

                chunks.append({
                    "id": point_id,
                    "text": chunk_text,
                    "source": file_path.name,
                    "page": 1,
                    "department": metadata["department"],
                    "year": metadata["year"],
                    "chunk_index": index,
                })

        # Rebuild the collection so removed or edited documents cannot leave stale chunks.
        if self.client.collection_exists(COLLECTION_NAME):
            self.client.delete_collection(COLLECTION_NAME)

        self.client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=models.VectorParams(
                size=VECTOR_SIZE,
                distance=models.Distance.COSINE,
            ),
        )

        points = []
        for chunk in chunks:
            points.append(
                models.PointStruct(
                    id=chunk["id"],
                    vector=self.embed(chunk["text"]),
                    payload={
                        "text": chunk["text"],
                        "source": chunk["source"],
                        "page": chunk["page"],
                        "department": chunk["department"],
                        "year": chunk["year"],
                        "chunk_index": chunk["chunk_index"],
                    },
                )
            )

        self.client.upsert(
            collection_name=COLLECTION_NAME,
            points=points,
            wait=True,
        )

        stored_count = self.client.count(
            collection_name=COLLECTION_NAME,
            exact=True,
        ).count

        return {
            "documents": len(files),
            "chunks_created": len(chunks),
            "points_stored": stored_count,
        }

    def retrieve(self, question, k=DEFAULT_K, department=None, year=None):
        query_vector = self.embed(question)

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

        query_filter = models.Filter(must=conditions) if conditions else None

        results = self.client.query_points(
            collection_name=COLLECTION_NAME,
            query=query_vector,
            query_filter=query_filter,
            limit=k,
            with_payload=True,
        ).points

        return [
            {
                "text": result.payload["text"],
                "source": result.payload["source"],
                "page": result.payload["page"],
                "department": result.payload["department"],
                "year": result.payload["year"],
                "score": result.score,
            }
            for result in results
        ]

    def fit_context(self, chunks, budget=DEFAULT_TOKEN_BUDGET):
        selected = []
        used_tokens = 0

        for chunk in chunks:
            formatted = (
                f"[Source: {chunk['source']}, Page {chunk['page']}]\n"
                f"{chunk['text']}"
            )
            token_count = len(ENCODING.encode(formatted))

            if used_tokens + token_count <= budget:
                selected.append(formatted)
                used_tokens += token_count

        return "\n\n".join(selected)

    def answer(self, question, k=DEFAULT_K, budget=DEFAULT_TOKEN_BUDGET):
        chunks = self.retrieve(question, k=k)

        if not chunks or chunks[0]["score"] < MIN_SCORE:
            return "I don't have information on that"

        relevant_chunks = [
            chunk for chunk in chunks if chunk["score"] >= MIN_SCORE
        ]
        context = self.fit_context(relevant_chunks, budget=budget)

        if not context:
            return "I don't have information on that"

        prompt = f"""Answer ONLY using the context below.
If the context does not contain the answer, say:
I don't have information on that

Context:
{context}

Question: {question}

Answer:"""

        response = requests.post(
            f"{OLLAMA_URL}/api/chat",
            json={
                "model": LLM_MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "stream": False,
            },
            timeout=180,
        )
        response.raise_for_status()

        return response.json()["message"]["content"].strip()



if __name__ == "__main__":
    rag = PolicyRAG()
    try:
        result = rag.ingest()

        print("========== INGESTION COMPLETE ==========")
        for key, value in result.items():
            print(f"{key}: {value}")

        print("\n========== QDRANT VERIFICATION ==========")
        print("Stored points:", rag.client.count(
            collection_name=COLLECTION_NAME,
            exact=True,
        ).count)
    finally:
        rag.client.close()


