"""
Core RAG pipeline: loads chunks, builds/loads a persistent vector DB,
and exposes retrieve() and answer_question() functions.

This consolidates Phases 1-4 (minus the PDF extraction step, which only
needs to run once - chunks.json is treated as a static asset here).
"""

import os
import json
import chromadb
from sentence_transformers import SentenceTransformer
from openai import OpenAI

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CHUNKS_PATH = os.path.join(BASE_DIR, "data", "chunks.json")
CHROMA_DB_PATH = os.path.join(BASE_DIR, "data", "chroma_db")

GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
LLM_MODEL = "llama-3.3-70b-versatile"
NO_MATCH_DISTANCE_THRESHOLD = 0.85

SYSTEM_PROMPT = """You are an assistant that answers questions about a university \
admissions handbook, using ONLY the context passages provided below.

Rules:
- Answer only using information present in the provided context.
- If the answer is not contained in the context, say clearly: \
"I don't have information on that in the handbook." Do not guess or use \
outside knowledge.
- When you do answer, mention which section number the information came from.
- Be concise and direct - this is a reference tool, not a conversation.
"""

_model = None
_collection = None
_llm_client = None


def _get_embedding_model():
    global _model
    if _model is None:
        _model = SentenceTransformer("BAAI/bge-small-en-v1.5")
    return _model


def _get_llm_client():
    global _llm_client
    if _llm_client is None:
        if not GROQ_API_KEY:
            raise RuntimeError("GROQ_API_KEY environment variable is not set")
        _llm_client = OpenAI(api_key=GROQ_API_KEY, base_url="https://api.groq.com/openai/v1")
    return _llm_client


def get_collection():
    """Build (first run) or load (subsequent runs) the persistent ChromaDB collection."""
    global _collection
    if _collection is not None:
        return _collection

    client = chromadb.PersistentClient(path=CHROMA_DB_PATH)

    try:
        _collection = client.get_collection("handbook")
        if _collection.count() > 0:
            return _collection
    except Exception:
        pass

    # First run (or empty collection): build it from chunks.json
    with open(CHUNKS_PATH, "r", encoding="utf-8") as f:
        chunks = json.load(f)

    model = _get_embedding_model()
    texts = [c["text"] for c in chunks]
    ids = [f"chunk_{i}" for i in range(len(chunks))]
    metadatas = [
        {
            "section": c["section"] or "intro",
            "title": c["title"] or "",
            "start_page": c["start_page"],
        }
        for c in chunks
    ]
    embeddings = model.encode(texts, show_progress_bar=False).tolist()

    _collection = client.get_or_create_collection("handbook")
    _collection.add(ids=ids, embeddings=embeddings, documents=texts, metadatas=metadatas)
    return _collection


def retrieve(query, n_results=3):
    model = _get_embedding_model()
    collection = get_collection()
    q_emb = model.encode([query]).tolist()
    results = collection.query(query_embeddings=q_emb, n_results=n_results)
    out = []
    for doc, meta, dist in zip(
        results["documents"][0], results["metadatas"][0], results["distances"][0]
    ):
        out.append({
            "text": doc,
            "section": meta["section"],
            "title": meta["title"],
            "page": meta["start_page"],
            "distance": dist,
        })
    return out


def build_context_block(retrieved_chunks, max_chars_per_chunk=1200):
    parts = []
    for r in retrieved_chunks:
        text = r["text"]
        if len(text) > max_chars_per_chunk:
            text = text[:max_chars_per_chunk] + "\n[...truncated...]"
        parts.append(f"[Section {r['section']} - {r['title']} (page {r['page']})]\n{text}")
    return "\n\n---\n\n".join(parts)


def answer_question(query, n_results=3):
    retrieved = retrieve(query, n_results=n_results)

    if not retrieved or retrieved[0]["distance"] > NO_MATCH_DISTANCE_THRESHOLD:
        return {
            "answer": "I don't have information on that in the handbook.",
            "sources": [],
            "skipped_llm_call": True,
        }

    context = build_context_block(retrieved)
    user_message = f"""Context passages from the handbook:

{context}

---

Question: {query}"""

    client = _get_llm_client()
    response = client.chat.completions.create(
        model=LLM_MODEL,
        max_tokens=500,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
    )

    answer_text = response.choices[0].message.content
    sources = [{"section": r["section"], "title": r["title"], "page": r["page"]} for r in retrieved]
    return {"answer": answer_text, "sources": sources, "skipped_llm_call": False}
