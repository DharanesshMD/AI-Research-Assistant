from typing import List
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
from agents.base_agent import BaseAgent, AgentState

class SummarizerAgent(BaseAgent):
    def __init__(self, api_key: str | None):
        super().__init__("SummarizerAgent")
        if not api_key:
            # Defer error until first use; clearer error path when API starts before env
            api_key = None
        self.llm = ChatOpenAI(
            api_key=api_key,
            model="gpt-4o-mini",
            temperature=0.3,
        )

    async def execute(self, state: AgentState) -> AgentState:
        if not state.search_results:
            state.summaries = ["No search results to summarize"]
            return state

        # Format search results for summarization (limit to top 5)
        parts: List[str] = []
        for result in state.search_results[:5]:
            parts.append(
                f"Title: {result.get('title','')}\nURL: {result.get('url','')}\nContent: {result.get('content','')}"
            )
        formatted_results = "\n\n".join(parts)

        prompt = (
            "You are an expert research summarizer. Analyze the following search results for the query: "
            f"\"{state.query}\"\n\n"
            f"Search Results:\n{formatted_results}\n\n"
            "Tasks:\n"
            "1. Create a comprehensive summary of the key findings\n"
            "2. Identify main themes and patterns\n"
            "3. Highlight any conflicting information\n"
            "4. Note the credibility of sources\n\n"
            "Format your response as:\n"
            "## Summary\n[Main findings and themes]\n\n"
            "## Key Insights\n[3-5 bullet points of important insights]\n\n"
            "## Source Quality\n[Brief assessment of source reliability]\n"
        )

        try:
            response = await self.llm.ainvoke([HumanMessage(content=prompt)])
            content = response.content if hasattr(response, "content") else str(response)
            state.summaries.append(content)
            state.context = content
        except Exception as e:
            state.metadata["summarization_error"] = str(e)
            state.summaries.append("Error generating summary")
        return state
