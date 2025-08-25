# 🔍 AI Research Assistant

A multi-agent research assistant that orchestrates web search, summarization, and Q&A using LangGraph, served via a FastAPI backend and a Streamlit frontend.

## ✨ What it does
- Coordinator agent routes the workflow (search ➜ summarize ➜ Q&A)
- Search agent retrieves sources (Tavily by default; DuckDuckGo fallback)
- Summarizer agent builds a concise context
- Q&A agent answers and suggests follow‑ups
- REST API for programmatic use and a simple Streamlit UI for interactive research

## 🧱 Tech stack
- Python, AsyncIO
- LangGraph + LangChain OpenAI
- FastAPI + Uvicorn
- Streamlit
- Tavily Search API

## 📦 Project structure
```
agents/            # Agents: base, search, summarizer, QA, coordinator
frontend/          # Streamlit app
tests/             # Unit/integration tests
data/              # Mounted data (ignored in git)
main.py            # FastAPI entrypoint
requirements.txt   # Python dependencies
.env.example       # Environment template
```

## 🚀 Getting started (Windows PowerShell)
1) Create and activate a virtualenv
```
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2) Install dependencies
```
pip install -r requirements.txt
```

3) Configure environment variables
```
Copy-Item .env.example .env
# Edit .env and set your keys
# OPENAI_API_KEY=...
# TAVILY_API_KEY=...
```

## ▶️ Run
Start API (Uvicorn):
```
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

Start Frontend (new terminal):
```
cd frontend
streamlit run streamlit_app.py --server.address 127.0.0.1 --server.port 8501
```

API docs: http://127.0.0.1:8000/docs

Quick API check:
```
Invoke-RestMethod -Uri "http://127.0.0.1:8000/research" -Method Post -Body (@{ query="Latest developments in Graph RAG" } | ConvertTo-Json) -ContentType "application/json"
```

## ⚙️ Configuration (.env)
- OPENAI_API_KEY: required for summarizer/QA
- TAVILY_API_KEY: preferred for search (if missing, falls back to DuckDuckGo HTML)
- Optional: LANGCHAIN_TRACING_V2, LANGCHAIN_API_KEY

## ✅ Testing
```
pytest -q
```
Notes: integration test is skipped if API keys aren’t set.

## 🐳 Docker
Build/run both API and frontend:
```
docker-compose up --build
```

## 🧩 Architecture
```
User → FastAPI → ResearchCoordinator (LangGraph)
	search_agent → summarizer_agent → qa_agent → response
```

## 🔧 Troubleshooting
- 401/403 from APIs: verify keys in `.env` and that the shell has them loaded
- API won’t start: ensure dependencies installed and Python 3.10+
- Slow/empty search: try a simpler query; check network; confirm Tavily key
- CORS/Frontend can’t reach API: confirm API is on 127.0.0.1:8000 and not blocked by firewall

## 🗺️ Roadmap ideas
- PDF upload + citation extraction
- Vector store for deep RAG
- Session history and exports (Markdown/PDF)
- Redis caching and rate limiting
- Multi‑provider LLM switch

## 📄 Notes
- Do not commit `.env` or keys. `.gitignore` covers common secrets and artifacts.
- See `ai-research-assistant-guide.md` for a deeper, step‑by‑step build.
