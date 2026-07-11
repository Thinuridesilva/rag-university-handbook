"""
FastAPI backend for the University Handbook RAG Assistant.
Run locally with: uvicorn main:app --reload --port 8000
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
import os
import time
import logging

from rag_pipeline import answer_question, get_collection

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("rag_api")

app = FastAPI(title="University Handbook RAG Assistant")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class QuestionRequest(BaseModel):
    question: str


class Source(BaseModel):
    section: str
    title: str
    page: int


class AnswerResponse(BaseModel):
    answer: str
    sources: list[Source]
    latency_ms: int


@app.on_event("startup")
def startup_event():
    # Build/load the vector DB once at startup rather than on first request
    logger.info("Loading vector DB...")
    get_collection()
    logger.info("Vector DB ready.")


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.post("/ask", response_model=AnswerResponse)
def ask(request: QuestionRequest):
    if not request.question or not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    start = time.time()
    try:
        result = answer_question(request.question)
    except Exception as e:
        logger.exception("Error answering question")
        raise HTTPException(status_code=500, detail=str(e))
    latency_ms = int((time.time() - start) * 1000)

    logger.info(f"Q: {request.question} | latency={latency_ms}ms | sources={[s['section'] for s in result['sources']]}")

    return AnswerResponse(
        answer=result["answer"],
        sources=[Source(**s) for s in result["sources"]],
        latency_ms=latency_ms,
    )


# Serve the simple frontend
FRONTEND_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
if os.path.isdir(FRONTEND_DIR):
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")

    @app.get("/")
    def serve_frontend():
        return FileResponse(os.path.join(FRONTEND_DIR, "index.html"))
