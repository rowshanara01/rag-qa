import os, glob
from fastapi import FastAPI
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct

app = FastAPI(title="RAG Q&A")
embedder = SentenceTransformer("all-MiniLM-L6-v2")
db = QdrantClient(":memory:")
db.create_collection("docs", vectors_config=VectorParams(size=384, distance=Distance.COSINE))

def load_docs():
    chunks = []
    for path in glob.glob("docs/*.txt"):
        for part in open(path, encoding="utf-8").read().split("\n\n"):
            if part.strip():
                chunks.append((os.path.basename(path), part.strip()))
    db.upsert("docs", [
        PointStruct(id=i, vector=embedder.encode(t).tolist(), payload={"text": t, "source": s})
        for i, (s, t) in enumerate(chunks)
    ])
load_docs()

class Q(BaseModel):
    question: str

@app.post("/ask")
def ask(q: Q):
    hits = db.query_points("docs", query=embedder.encode(q.question).tolist(), limit=3).points
    context = "\n".join(h.payload["text"] for h in hits)
    sources = [h.payload["source"] for h in hits]
    prompt = f"Answer using only this context. If not found, say so.\n\nContext:\n{context}\n\nQuestion: {q.question}"
    if os.getenv("ANTHROPIC_API_KEY"):
        import anthropic
        r = anthropic.Anthropic().messages.create(
            model="claude-sonnet-4-5", max_tokens=500,
            messages=[{"role": "user", "content": prompt}])
        answer = r.content[0].text
    else:
        answer = "(API key nei, tai shudhu context dekhachchi)\n" + context
    return {"answer": answer, "sources": sources}
