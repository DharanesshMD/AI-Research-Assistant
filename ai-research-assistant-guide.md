# AI Research Assistant Agent - Complete Build Guide

## 🎯 Project Overview

Build a multi-agent AI research assistant that combines web search, document summarization, and intelligent Q&A capabilities using LangGraph orchestration.

**Final Product:** A web application where users can research any topic, get summarized results, and ask follow-up questions through coordinated AI agents.

---

## 📋 Prerequisites

### Technical Requirements
- Python 3.9+
- Basic understanding of async programming
- Familiarity with REST APIs
- Understanding of LLM concepts

### Required Accounts/APIs
- OpenAI API key (or Anthropic/other LLM provider)
- Tavily Search API key (or SerpAPI/Google Custom Search)
- GitHub account (for deployment)

---

## 🏗️ Architecture Overview

```
User Query → Coordinator Agent → [Search Agent | Summarizer Agent | Q&A Agent] → Response
```

**Agent Roles:**
- **Coordinator Agent**: Orchestrates workflow, decides which agents to call
- **Search Agent**: Performs web searches and retrieves relevant sources
- **Summarizer Agent**: Processes and summarizes retrieved content
- **Q&A Agent**: Handles follow-up questions and clarifications

---

## 🛠️ Step-by-Step Implementation

### Phase 1: Environment Setup (30 minutes)

#### Step 1.1: Project Structure
```bash
# Create project directory
mkdir ai-research-assistant
cd ai-research-assistant

# Create directory structure
mkdir -p {agents,utils,data,tests,frontend}
touch {requirements.txt,.env,README.md}
```

#### Step 1.2: Virtual Environment
```bash
# Create and activate virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install core dependencies
pip install langchain langgraph langchain-openai
pip install tavily-python requests beautifulsoup4
pip install fastapi uvicorn streamlit
pip install python-dotenv pydantic
pip install llama-index chromadb
```

#### Step 1.3: Environment Variables
Create `.env` file:
```env
OPENAI_API_KEY=your_openai_api_key
TAVILY_API_KEY=your_tavily_api_key
LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=your_langchain_api_key  # Optional for debugging
```

### Phase 2: Core Agent Implementation (2-3 hours)

#### Step 2.1: Base Agent Class
Create `agents/base_agent.py`:
```python
from abc import ABC, abstractmethod
from typing import Dict, Any, List
from pydantic import BaseModel

class AgentState(BaseModel):
    query: str
    search_results: List[Dict] = []
    summaries: List[str] = []
    context: str = ""
    follow_up_questions: List[str] = []
    final_response: str = ""
    metadata: Dict[str, Any] = {}

class BaseAgent(ABC):
    def __init__(self, name: str):
        self.name = name
    
    @abstractmethod
    async def execute(self, state: AgentState) -> AgentState:
        pass
```

#### Step 2.2: Search Agent
Create `agents/search_agent.py`:
```python
import asyncio
from tavily import TavilyClient
from agents.base_agent import BaseAgent, AgentState
from typing import List, Dict

class SearchAgent(BaseAgent):
    def __init__(self, api_key: str):
        super().__init__("SearchAgent")
        self.client = TavilyClient(api_key=api_key)
    
    async def execute(self, state: AgentState) -> AgentState:
        try:
            # Perform web search
            search_results = self.client.search(
                query=state.query,
                search_depth="advanced",
                max_results=10,
                include_domains=["arxiv.org", "scholar.google.com", "researchgate.net"]
            )
            
            # Process and structure results
            processed_results = []
            for result in search_results.get("results", []):
                processed_results.append({
                    "title": result.get("title", ""),
                    "url": result.get("url", ""),
                    "content": result.get("content", "")[:2000],  # Limit content
                    "score": result.get("score", 0)
                })
            
            state.search_results = processed_results
            state.metadata["search_count"] = len(processed_results)
            
            return state
            
        except Exception as e:
            state.metadata["search_error"] = str(e)
            return state
```

#### Step 2.3: Summarizer Agent
Create `agents/summarizer_agent.py`:
```python
from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate
from agents.base_agent import BaseAgent, AgentState

class SummarizerAgent(BaseAgent):
    def __init__(self, api_key: str):
        super().__init__("SummarizerAgent")
        self.llm = ChatOpenAI(
            api_key=api_key,
            model="gpt-4o-mini",
            temperature=0.3
        )
        
        self.prompt = ChatPromptTemplate.from_template("""
        You are an expert research summarizer. Analyze the following search results for the query: "{query}"
        
        Search Results:
        {search_results}
        
        Tasks:
        1. Create a comprehensive summary of the key findings
        2. Identify main themes and patterns
        3. Highlight any conflicting information
        4. Note the credibility of sources
        
        Format your response as:
        ## Summary
        [Main findings and themes]
        
        ## Key Insights
        [3-5 bullet points of important insights]
        
        ## Source Quality
        [Brief assessment of source reliability]
        """)
    
    async def execute(self, state: AgentState) -> AgentState:
        if not state.search_results:
            state.summaries = ["No search results to summarize"]
            return state
        
        # Format search results for summarization
        formatted_results = "\n\n".join([
            f"Title: {result['title']}\nURL: {result['url']}\nContent: {result['content']}"
            for result in state.search_results[:5]  # Limit to top 5 results
        ])
        
        try:
            # Generate summary
            response = await self.llm.ainvoke(
                self.prompt.format(
                    query=state.query,
                    search_results=formatted_results
                )
            )
            
            state.summaries.append(response.content)
            state.context = response.content
            
        except Exception as e:
            state.metadata["summarization_error"] = str(e)
            state.summaries.append("Error generating summary")
        
        return state
```

#### Step 2.4: Q&A Agent
Create `agents/qa_agent.py`:
```python
from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate
from agents.base_agent import BaseAgent, AgentState

class QAAgent(BaseAgent):
    def __init__(self, api_key: str):
        super().__init__("QAAgent")
        self.llm = ChatOpenAI(
            api_key=api_key,
            model="gpt-4o-mini",
            temperature=0.2
        )
        
        self.prompt = ChatPromptTemplate.from_template("""
        You are an expert research assistant. Based on the context provided, answer the user's question accurately and comprehensively.
        
        Context from Research:
        {context}
        
        Original Query: {original_query}
        Current Question: {current_question}
        
        Instructions:
        1. Answer based primarily on the provided context
        2. If information is insufficient, clearly state this
        3. Provide specific citations when possible
        4. Suggest follow-up questions if relevant
        
        Answer:
        """)
    
    async def execute(self, state: AgentState) -> AgentState:
        try:
            response = await self.llm.ainvoke(
                self.prompt.format(
                    context=state.context,
                    original_query=state.query,
                    current_question=state.query  # Can be modified for follow-ups
                )
            )
            
            state.final_response = response.content
            
            # Generate follow-up questions
            follow_up_prompt = ChatPromptTemplate.from_template("""
            Based on this research summary, suggest 3 relevant follow-up questions:
            {context}
            
            Questions should be:
            1. Specific and actionable
            2. Building on the current knowledge
            3. Suitable for further research
            
            Format as a simple list.
            """)
            
            follow_up_response = await self.llm.ainvoke(
                follow_up_prompt.format(context=state.context)
            )
            
            # Parse follow-up questions (simple approach)
            questions = [q.strip("- ").strip() for q in follow_up_response.content.split("\n") if q.strip()]
            state.follow_up_questions = questions[:3]
            
        except Exception as e:
            state.metadata["qa_error"] = str(e)
            state.final_response = "Error generating response"
        
        return state
```

### Phase 3: Coordinator Implementation (1-2 hours)

#### Step 3.1: LangGraph Coordinator
Create `agents/coordinator.py`:
```python
from langgraph.graph import Graph, END
from agents.base_agent import AgentState
from agents.search_agent import SearchAgent
from agents.summarizer_agent import SummarizerAgent
from agents.qa_agent import QAAgent
import os

class ResearchCoordinator:
    def __init__(self):
        self.search_agent = SearchAgent(os.getenv("TAVILY_API_KEY"))
        self.summarizer_agent = SummarizerAgent(os.getenv("OPENAI_API_KEY"))
        self.qa_agent = QAAgent(os.getenv("OPENAI_API_KEY"))
        
        # Build the workflow graph
        self.workflow = self._build_workflow()
    
    def _build_workflow(self):
        graph = Graph()
        
        # Add nodes
        graph.add_node("search", self._search_node)
        graph.add_node("summarize", self._summarize_node)
        graph.add_node("qa", self._qa_node)
        
        # Define the flow
        graph.set_entry_point("search")
        graph.add_edge("search", "summarize")
        graph.add_edge("summarize", "qa")
        graph.add_edge("qa", END)
        
        return graph.compile()
    
    async def _search_node(self, state: AgentState):
        return await self.search_agent.execute(state)
    
    async def _summarize_node(self, state: AgentState):
        return await self.summarizer_agent.execute(state)
    
    async def _qa_node(self, state: AgentState):
        return await self.qa_agent.execute(state)
    
    async def research(self, query: str) -> AgentState:
        initial_state = AgentState(query=query)
        result = await self.workflow.ainvoke(initial_state)
        return result
```

### Phase 4: API Backend (1 hour)

#### Step 4.1: FastAPI Backend
Create `main.py`:
```python
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from agents.coordinator import ResearchCoordinator
from agents.base_agent import AgentState
import asyncio
from typing import List, Dict, Any

app = FastAPI(title="AI Research Assistant", version="1.0.0")

# Enable CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize coordinator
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
                    "title": source["title"],
                    "url": source["url"],
                    "content": source["content"][:200] + "..."
                }
                for source in result.search_results[:5]
            ],
            follow_up_questions=result.follow_up_questions,
            metadata=result.metadata
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/")
async def root():
    return {"message": "AI Research Assistant API is running!"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
```

### Phase 5: Frontend Interface (1-2 hours)

#### Step 5.1: Streamlit Frontend
Create `frontend/streamlit_app.py`:
```python
import streamlit as st
import requests
import json
from typing import Dict, Any

# Configuration
API_BASE_URL = "http://localhost:8000"

st.set_page_config(
    page_title="AI Research Assistant",
    page_icon="🔍",
    layout="wide"
)

def call_research_api(query: str) -> Dict[str, Any]:
    """Call the research API and return results."""
    try:
        response = requests.post(
            f"{API_BASE_URL}/research",
            json={"query": query},
            timeout=60
        )
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        st.error(f"API Error: {str(e)}")
        return None

def main():
    st.title("🔍 AI Research Assistant")
    st.subtitle("Multi-Agent Research with Web Search, Summarization, and Q&A")
    
    # Sidebar
    with st.sidebar:
        st.header("How it works")
        st.markdown("""
        1. **Search Agent** finds relevant sources
        2. **Summarizer Agent** processes content
        3. **Q&A Agent** provides answers
        4. **Coordinator** orchestrates the workflow
        """)
        
        st.header("Example Queries")
        example_queries = [
            "Latest developments in Graph RAG",
            "Recent advances in quantum computing",
            "Current state of autonomous vehicles",
            "Climate change impact on agriculture"
        ]
        
        for query in example_queries:
            if st.button(query, key=f"example_{query}"):
                st.session_state.query = query
    
    # Main interface
    query = st.text_input(
        "Enter your research query:",
        value=st.session_state.get('query', ''),
        placeholder="e.g., What are the latest papers on Graph RAG?"
    )
    
    if st.button("🔍 Research", type="primary"):
        if query:
            with st.spinner("Researching... This may take a moment."):
                result = call_research_api(query)
                
                if result:
                    st.session_state.last_result = result
                    
                    # Display results
                    st.header("📋 Research Summary")
                    st.write(result["summary"])
                    
                    # Sources
                    st.header("📚 Sources")
                    for i, source in enumerate(result["sources"], 1):
                        with st.expander(f"Source {i}: {source['title']}"):
                            st.write(f"**URL:** {source['url']}")
                            st.write(f"**Content:** {source['content']}")
                    
                    # Follow-up questions
                    if result.get("follow_up_questions"):
                        st.header("💡 Follow-up Questions")
                        for question in result["follow_up_questions"]:
                            if st.button(question, key=f"followup_{question}"):
                                st.session_state.query = question
                                st.experimental_rerun()
                    
                    # Metadata
                    with st.expander("🔧 Technical Details"):
                        st.json(result["metadata"])
        else:
            st.warning("Please enter a research query.")
    
    # Display previous results if available
    if "last_result" in st.session_state and not query:
        st.header("📋 Previous Research")
        result = st.session_state.last_result
        st.write(result["summary"])

if __name__ == "__main__":
    main()
```

### Phase 6: Testing and Validation (1 hour)

#### Step 6.1: Unit Tests
Create `tests/test_agents.py`:
```python
import pytest
import asyncio
from agents.base_agent import AgentState
from agents.search_agent import SearchAgent
from agents.summarizer_agent import SummarizerAgent
from agents.qa_agent import QAAgent
import os

@pytest.mark.asyncio
async def test_search_agent():
    agent = SearchAgent(os.getenv("TAVILY_API_KEY"))
    state = AgentState(query="machine learning papers")
    
    result = await agent.execute(state)
    
    assert len(result.search_results) > 0
    assert result.metadata.get("search_count", 0) > 0

@pytest.mark.asyncio
async def test_coordinator_workflow():
    from agents.coordinator import ResearchCoordinator
    
    coordinator = ResearchCoordinator()
    result = await coordinator.research("What is artificial intelligence?")
    
    assert result.query == "What is artificial intelligence?"
    assert len(result.final_response) > 0
    assert len(result.search_results) > 0
```

#### Step 6.2: Integration Test
Create `tests/test_integration.py`:
```python
import requests
import time
import subprocess
import pytest

@pytest.fixture(scope="session")
def api_server():
    # Start the FastAPI server
    process = subprocess.Popen(["python", "main.py"])
    time.sleep(5)  # Wait for server to start
    
    yield "http://localhost:8000"
    
    process.terminate()

def test_research_endpoint(api_server):
    response = requests.post(
        f"{api_server}/research",
        json={"query": "test query"},
        timeout=30
    )
    
    assert response.status_code == 200
    data = response.json()
    assert "summary" in data
    assert "sources" in data
```

### Phase 7: Deployment (1 hour)

#### Step 7.1: Docker Configuration
Create `Dockerfile`:
```dockerfile
FROM python:3.9-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
```

Create `docker-compose.yml`:
```yaml
version: '3.8'

services:
  api:
    build: .
    ports:
      - "8000:8000"
    environment:
      - OPENAI_API_KEY=${OPENAI_API_KEY}
      - TAVILY_API_KEY=${TAVILY_API_KEY}
    volumes:
      - ./data:/app/data

  frontend:
    build: 
      context: .
      dockerfile: Dockerfile.streamlit
    ports:
      - "8501:8501"
    depends_on:
      - api
    environment:
      - API_BASE_URL=http://api:8000
```

#### Step 7.2: Requirements File
Update `requirements.txt`:
```text
langchain==0.1.0
langgraph==0.0.26
langchain-openai==0.0.5
tavily-python==0.3.0
fastapi==0.104.1
uvicorn==0.24.0
streamlit==1.28.0
pydantic==2.5.0
requests==2.31.0
beautifulsoup4==4.12.2
python-dotenv==1.0.0
llama-index==0.9.0
chromadb==0.4.18
pytest==7.4.3
pytest-asyncio==0.21.1
```

---

## 🚀 Running the Application

### Development Mode
```bash
# Terminal 1: Start API
python main.py

# Terminal 2: Start Frontend
cd frontend
streamlit run streamlit_app.py
```

### Production Mode
```bash
# Using Docker
docker-compose up --build

# Or manually
uvicorn main:app --host 0.0.0.0 --port 8000 --workers 4
```

---

## 🧪 Testing Your Implementation

### Test Scenarios
1. **Basic Research**: "What is machine learning?"
2. **Academic Query**: "Latest papers on transformer architecture"
3. **Follow-up Questions**: Use the generated follow-up questions
4. **Error Handling**: Invalid queries, API failures

### Performance Metrics
- Response time < 30 seconds
- Relevant source retrieval (>80% relevance)
- Coherent summaries
- Useful follow-up questions

---

## 📈 Enhancement Ideas

### Advanced Features to Add
1. **Document Upload**: Allow users to upload PDFs for analysis
2. **Citation Tracking**: Maintain proper academic citations
3. **Export Options**: PDF, Word, or Markdown export
4. **User History**: Save and organize research sessions
5. **Collaborative Features**: Share research with team members
6. **Real-time Updates**: WebSocket for live research progress

### Technical Improvements
1. **Caching Layer**: Redis for repeated queries
2. **Vector Database**: Better document similarity search
3. **Rate Limiting**: Protect against abuse
4. **Monitoring**: Add logging and metrics
5. **A/B Testing**: Compare different summarization strategies

---

## 🔧 Troubleshooting Guide

### Common Issues
1. **API Key Errors**: Verify all environment variables
2. **Timeout Issues**: Increase timeout values for complex queries
3. **Memory Issues**: Implement content chunking for large documents
4. **Rate Limits**: Add retry logic with exponential backoff

### Debug Mode
```python
# Add to main.py for debugging
import logging
logging.basicConfig(level=logging.DEBUG)
```

---

## 📚 Additional Resources

### Documentation
- [LangChain Documentation](https://python.langchain.com/)
- [LangGraph Guide](https://langchain-ai.github.io/langgraph/)
- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [Streamlit Documentation](https://docs.streamlit.io/)

### Example Extensions
- Add support for different LLM providers
- Implement custom search engines
- Create specialized agents for different domains
- Add voice interface capabilities

---

## 🎯 Success Metrics

Your implementation is successful when:
- ✅ Multi-agent coordination works seamlessly
- ✅ Search results are relevant and current
- ✅ Summaries are coherent and comprehensive
- ✅ Follow-up questions enhance user experience
- ✅ API responses are under 30 seconds
- ✅ Frontend is intuitive and responsive
- ✅ Error handling is robust

**Estimated Total Time: 6-10 hours**

This project demonstrates advanced AI agent coordination, RAG implementation, and full-stack development skills - perfect for showcasing in interviews and portfolios!