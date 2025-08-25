import os
import asyncio
from typing import List, Dict, Any
from dotenv import load_dotenv
load_dotenv(override=True)

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from agents.coordinator import ResearchCoordinator

app = FastAPI(title="AI Research Assistant", version="1.0.0")

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

coordinator = ResearchCoordinator()

class ResearchRequest(BaseModel):
    query: str

class ResearchResponse(BaseModel):
    query: str
    summary: str
    sources: List[Dict[str, Any]]
    follow_up_questions: List[str]
    metadata: Dict[str, Any]

@app.post("/research", response_model=ResearchResponse)
async def conduct_research(request: ResearchRequest):
    try:
        result = await coordinator.research(request.query)
        return ResearchResponse(
            query=result.query,
            summary=result.final_response,
            sources=[
                {
                    "title": src.get("title", ""),
                    "url": src.get("url", ""),
                    "content": (src.get("content", "") or "")[:200] + "...",
                }
                for src in (result.search_results or [])[:5]
            ],
            follow_up_questions=result.follow_up_questions or [],
            metadata=result.metadata or {},
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/")
async def root():
    return {"message": "AI Research Assistant API is running!"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
