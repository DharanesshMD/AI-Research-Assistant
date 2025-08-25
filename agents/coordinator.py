from langgraph.graph import StateGraph, END
from agents.base_agent import AgentState
from agents.search_agent import SearchAgent
from agents.summarizer_agent import SummarizerAgent
from agents.qa_agent import QAAgent
from utils.env import get_env

class ResearchCoordinator:
    def __init__(self):
        self.search_agent = SearchAgent(get_env("TAVILY_API_KEY"))
        self.summarizer_agent = SummarizerAgent(get_env("OPENAI_API_KEY"))
        self.qa_agent = QAAgent(get_env("OPENAI_API_KEY"))
        self.workflow = self._build_workflow()
    
    def _build_workflow(self):
        # Use dict schema for compatibility; convert to/from AgentState in nodes
        graph = StateGraph(dict)
        graph.add_node("search", self._search_node)
        graph.add_node("summarize", self._summarize_node)
        graph.add_node("qa", self._qa_node)
        graph.set_entry_point("search")
        graph.add_edge("search", "summarize")
        graph.add_edge("summarize", "qa")
        graph.add_edge("qa", END)
        return graph.compile()

    async def _search_node(self, state: dict) -> dict:
        agent_state = AgentState(**state)
        updated = await self.search_agent.execute(agent_state)
        return updated.model_dump()

    async def _summarize_node(self, state: dict) -> dict:
        agent_state = AgentState(**state)
        updated = await self.summarizer_agent.execute(agent_state)
        return updated.model_dump()

    async def _qa_node(self, state: dict) -> dict:
        agent_state = AgentState(**state)
        updated = await self.qa_agent.execute(agent_state)
        return updated.model_dump()

    async def research(self, query: str) -> AgentState:
        initial_state = AgentState(query=query)
        result_dict = await self.workflow.ainvoke(initial_state.model_dump())
        return AgentState(**result_dict)
