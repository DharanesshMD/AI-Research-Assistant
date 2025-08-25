import os
import pytest
from agents.base_agent import AgentState
from agents.search_agent import SearchAgent
from agents.summarizer_agent import SummarizerAgent
from agents.qa_agent import QAAgent

pytestmark = pytest.mark.asyncio

async def test_search_agent_env_missing():
    with pytest.raises(ValueError):
        SearchAgent(api_key=None)

async def test_summarizer_agent_env_missing():
    with pytest.raises(ValueError):
        SummarizerAgent(api_key=None)

async def test_qa_agent_env_missing():
    with pytest.raises(ValueError):
        QAAgent(api_key=None)
