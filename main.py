import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from frontend.app import app as shiny_app
from src.agents.coordinator_agent import agent_service
from src.tools.rag_tools import ingest_url, search_solutions


class AskRequest(BaseModel):
    question: str = Field(..., min_length=2)
    library_name: str = ""


class IngestRequest(BaseModel):
    url: str
    library_name: str = "unknown"


app = FastAPI(title="Autonomous Self-Correcting Coding and Repair Agent Gateway Cluster")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/v1/health")
def verify_system_health():
    return {"status": "operational", "active_nodes": ["rag", "research", "code", "execution", "repair"]}


@app.post("/api/v1/ask")
def ask(request: AskRequest):
    try:
        return agent_service.ask(query=request.question, library_name=request.library_name)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/v1/ingest")
def ingest(request: IngestRequest):
    try:
        return ingest_url(request.url, request.library_name)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/v1/memory/search")
def memory_search(query: str, k: int = 5):
    return {"results": search_solutions(query, k=k)}


app.mount("/", shiny_app)


if __name__ == "__main__":
    print("🚀 Mounting Autonomous Coding Framework Layer...")
    print("📝 API: http://127.0.0.1:8000/docs")
    print("📊 UI:  http://127.0.0.1:8000")
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=False)
