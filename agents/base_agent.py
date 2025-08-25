from abc import ABC, abstractmethod
from typing import Dict, Any, List
from pydantic import BaseModel, Field

class AgentState(BaseModel):
    query: str
    search_results: List[Dict[str, Any]] = Field(default_factory=list)
    summaries: List[str] = Field(default_factory=list)
    context: str = ""
    follow_up_questions: List[str] = Field(default_factory=list)
    final_response: str = ""
    metadata: Dict[str, Any] = Field(default_factory=dict)

class BaseAgent(ABC):
    def __init__(self, name: str):
        self.name = name
    
    @abstractmethod
    async def execute(self, state: AgentState) -> AgentState:
        raise NotImplementedError()
