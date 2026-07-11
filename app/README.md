# University Handbook RAG Assistant

A Retrieval-Augmented Generation (RAG) system that answers questions about a
university admissions handbook using semantic search + an LLM, with source
citations and hallucination-resistant "I don't know" behavior.

**Live demo:** http://20.191.152.229:8001

## Running locally

1. Create a virtual environment and install dependencies:
   ```
   python3 -m venv venv
   source venv/bin/activate   # on Windows: venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

2. Set your Groq API key (get one free, no credit card, at console.groq.com):
   ```
   export GROQ_API_KEY=gsk_your_key_here      # on Windows: $env:GROQ_API_KEY="gsk_..."
   ```

3. Run the server:
   ```
   cd app
   uvicorn main:app --reload --port 8000
   ```

4. Open your browser to `http://localhost:8000` to use the chat interface,
   or `http://localhost:8000/docs` for the interactive API docs.

## Running with Docker

```
docker compose up --build -d
```

## Project structure

```
app/
  main.py             FastAPI app - HTTP endpoints
  rag_pipeline.py     Core RAG logic - retrieval + generation
  data/chunks.json    Pre-extracted, pre-chunked handbook sections
  static/index.html   Simple chat frontend
  requirements.txt
  Dockerfile
  docker-compose.yml
```

## Architecture

```
User query -> FastAPI /ask endpoint
    -> embed query (sentence-transformers, bge-small-en-v1.5)
    -> semantic search against ChromaDB (persistent vector store)
    -> if best match distance > threshold: return "not in handbook" directly
    -> otherwise: build context from retrieved chunks + system prompt
    -> generate answer via Llama 3.3 70B (Groq API)
    -> return answer with cited section numbers
```

## Evaluation

A 20-question evaluation set (`eval_questions.json`) covering factual
questions, out-of-scope "trick" questions, and one multi-hop question was
used to score the system (`phase5_evaluation.py`, results in
`eval_results.json`):

- **Retrieval accuracy: 100% (17/17)** - correct section retrieved as a
  top result for every answerable question
- **Refusal correctness: 3/3** - all out-of-scope questions correctly
  declined rather than hallucinated
- **Answer faithfulness: ~94% (16/17)** after manual review

The initial automated faithfulness score (using LLM-as-judge against a
reference answer set) came back at 9/17. Manual inspection showed this was
largely due to overly terse reference answers in the eval set being scored
against detailed, accurate generated answers - not actual hallucination.
After correcting for this, faithfulness was ~94%, with the one genuine
exception being a multi-hop question (see below).

## Known limitations

- **Multi-hop retrieval**: questions requiring information from two
  non-adjacent sections (e.g. combining eligibility criteria in Section 1.2
  with ineligibility rules in Section 1.7) are not always retrieved
  together. The system correctly declines to answer rather than
  hallucinating in this case, but does not yet retrieve across sections
  intelligently. A next iteration could use query decomposition or a
  second retrieval pass to address this.
- **Chunking of tabular content**: a few large sections (subject
  prerequisite tables, additional intake tables) were extracted as
  oversized single chunks due to lacking clear sub-headings. These are
  truncated at 1,200 characters before being passed to the LLM to avoid
  exceeding token budgets, meaning some content in those tables isn't
  fully searchable yet. A future improvement would parse these as
  structured tables rather than raw text.
