import os
import sys
from pathlib import Path

from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field
from contextlib import asynccontextmanager


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TASK3_SRC = PROJECT_ROOT / "task-3-citations-api" / "src"

if str(TASK3_SRC) not in sys.path:
    sys.path.insert(0, str(TASK3_SRC))

from citation_pipeline import CitationPipeline


class AskRequest(BaseModel):
    question: str = Field(
        min_length=3,
        max_length=1000,
        description="Question about company policies",
    )


class AskResponse(BaseModel):
    question: str
    answer: str
    sources: list[dict]
    citations: list[dict]
    valid_citations: list[dict]
    invalid_citations: list[dict]
    missing_citation: bool
    all_citations_valid: bool
    no_results: bool
    prompt_mode: str



def create_app(pipeline=None, api_key=None):

    @asynccontextmanager
    async def lifespan(application):
        yield

        active_pipeline = application.state.pipeline

        if active_pipeline is not None:
            close = getattr(active_pipeline, "close", None)

            if callable(close):
                close()

    application = FastAPI(
        title="Company Policy Citation API",
        description=(
            "Ask company policy questions and receive "
            "answers with validated source citations."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )

    # Do not initialize Qdrant during module import.
    application.state.pipeline = pipeline

    @application.get("/health")
    def health():
        return {
            "status": "healthy",
            "service": "company-policy-citation-api",
        }

    @application.post(
        "/ask",
        response_model=AskResponse,
    )
    def ask(
        request: AskRequest,
        x_api_key: str | None = Header(default=None),
    ):
        expected_key = (
            api_key
            if api_key is not None
            else os.getenv("POLICY_API_KEY")
        )

        if not expected_key:
            raise HTTPException(
                status_code=503,
                detail="API key is not configured on the server.",
            )

        if x_api_key != expected_key:
            raise HTTPException(
                status_code=401,
                detail="Invalid or missing API key.",
            )

        try:
            # Initialize the production pipeline only when needed.
            active_pipeline = application.state.pipeline

            if active_pipeline is None:
                active_pipeline = CitationPipeline()
                application.state.pipeline = active_pipeline

            result = active_pipeline.ask(request.question)

        except ValueError as exc:
            raise HTTPException(
                status_code=400,
                detail=str(exc),
            ) from exc

        except Exception as exc:
            raise HTTPException(
                status_code=502,
                detail=f"Policy answer generation failed: {exc}",
            ) from exc

        if result["no_results"]:
            raise HTTPException(
                status_code=404,
                detail={
                    "error": "no_relevant_policy_results",
                    "message": (
                        "No sufficiently relevant policy information "
                        "was found for this question."
                    ),
                    "answer": result["answer"],
                },
            )

        return result

    return application



app = create_app()
