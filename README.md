# RAG Document Q&A

A Retrieval-Augmented Generation (RAG) API. It indexes your documents, finds the most relevant passages for a question, and asks an LLM to answer using only those passages.

## How it works
1. Documents in `docs/` are split into chunks (blank-line separated).
2. Each chunk is embedded with `all-MiniLM-L6-v2` and stored in Qdrant (in-memory).
3. `POST /ask` embeds the question, retrieves the top 3 chunks, and sends them to Claude as context.
4. Response contains the answer and the source files.

## Tech stack
Python, FastAPI, sentence-transformers, Qdrant, Anthropic API

## Setup
```bash
cd 01-rag-qa
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
export ANTHROPIC_API_KEY=your_key                  # optional; Windows: set ANTHROPIC_API_KEY=your_key
uvicorn app:app --reload
```

## Usage
```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Can I get my money back?"}'
```
Interactive docs: http://localhost:8000/docs

Without an API key, the endpoint returns the retrieved context only.

## Project structure
```
01-rag-qa/
├── app.py
├── docs/policy.txt
├── requirements.txt
└── README.md
```

## Roadmap
- PDF ingestion and smarter chunking
- Reranking and citation highlighting
- Next.js streaming chat UI
- Per-user access control
- Evaluation with RAGAS
- Docker + persistent Qdrant
