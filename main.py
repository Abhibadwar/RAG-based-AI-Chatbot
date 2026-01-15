from fastapi import FastAPI
from pydantic import BaseModel
from backend import agentic_rag

app = FastAPI(title="Agentic AI RAG API")

class ChatRequest(BaseModel):
    question: str

@app.post("/chat")
def chat(req: ChatRequest):
    result = agentic_rag(req.question)

    return {
        "answer": result["answer"],
        "context": result["context"]
    }
