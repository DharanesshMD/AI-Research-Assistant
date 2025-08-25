from typing import List
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
from agents.base_agent import BaseAgent, AgentState

class QAAgent(BaseAgent):
    def __init__(self, api_key: str | None):
        super().__init__("QAAgent")
        if not api_key:
            api_key = None
        self.llm = ChatOpenAI(
            api_key=api_key,
            model="gpt-4o-mini",
            temperature=0.2,
        )

    async def execute(self, state: AgentState) -> AgentState:
        qa_prompt = (
            "You are an expert research assistant. Based on the context provided, answer the user's question accurately and comprehensively.\n\n"
            f"Context from Research:\n{state.context}\n\n"
            f"Original Query: {state.query}\n"
            f"Current Question: {state.query}\n\n"
            "Instructions:\n"
            "1. Answer based primarily on the provided context\n"
            "2. If information is insufficient, clearly state this\n"
            "3. Provide specific citations when possible\n"
            "4. Suggest follow-up questions if relevant\n\n"
            "Answer:"
        )
        try:
            response = await self.llm.ainvoke([HumanMessage(content=qa_prompt)])
            state.final_response = response.content if hasattr(response, "content") else str(response)

            # Follow-up questions
            follow_prompt = (
                "Based on this research summary, suggest 3 relevant follow-up questions as a simple list (one per line):\n\n"
                f"{state.context}"
            )
            follow_resp = await self.llm.ainvoke([HumanMessage(content=follow_prompt)])
            text = follow_resp.content if hasattr(follow_resp, "content") else str(follow_resp)
            questions = [q.strip("- • ").strip() for q in text.splitlines() if q.strip()]
            state.follow_up_questions = questions[:3]
        except Exception as e:
            state.metadata["qa_error"] = str(e)
            state.final_response = "Error generating response"
        return state
