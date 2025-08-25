import asyncio
from typing import List, Dict, Any
from tavily import TavilyClient
import requests
from bs4 import BeautifulSoup
from agents.base_agent import BaseAgent, AgentState


class SearchAgent(BaseAgent):
    def __init__(self, api_key: str | None):
        super().__init__("SearchAgent")
        self._use_tavily = bool(api_key)
        self.client = TavilyClient(api_key=api_key) if self._use_tavily else None

    async def execute(self, state: AgentState) -> AgentState:
        try:
            if self._use_tavily and self.client is not None:
                def _search() -> Dict[str, Any]:
                    return self.client.search(
                        query=state.query,
                        search_depth="advanced",
                        max_results=10,
                        include_domains=[
                            "arxiv.org",
                            "scholar.google.com",
                            "researchgate.net",
                        ],
                    )
                results = await asyncio.to_thread(_search)
                items = results.get("results", [])
            else:
                def _ddg() -> List[Dict[str, str]]:
                    q = f"{state.query} site:arxiv.org OR site:scholar.google.com OR site:researchgate.net"
                    url = "https://duckduckgo.com/html/"
                    resp = requests.post(url, data={"q": q, "kl": "us-en"}, timeout=20)
                    resp.raise_for_status()
                    soup = BeautifulSoup(resp.text, "html.parser")
                    res: List[Dict[str, str]] = []
                    for node in soup.select(".result__body"):
                        a = node.select_one("a.result__a")
                        if not a:
                            continue
                        href = a.get("href") or ""
                        title = a.get_text(strip=True) or ""
                        snippet_el = node.select_one(".result__snippet")
                        snippet = snippet_el.get_text(" ", strip=True) if snippet_el else ""
                        res.append({"title": title, "url": href, "content": snippet, "score": 0})
                    return res
                items = await asyncio.to_thread(_ddg)

            processed: List[Dict[str, Any]] = []
            for r in items:
                processed.append({
                    "title": r.get("title", ""),
                    "url": r.get("url", ""),
                    "content": (r.get("content", "") or "")[:2000],
                    "score": r.get("score", 0),
                })
            state.search_results = processed
            state.metadata["search_count"] = len(processed)
            state.metadata["search_provider"] = "tavily" if self._use_tavily else "duckduckgo"
            return state
        except Exception as e:
            state.metadata["search_error"] = str(e)
            return state
