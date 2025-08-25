import time
import subprocess
import requests
import pytest
import os

@pytest.fixture(scope="session")
def api_server():
    if not (os.getenv("OPENAI_API_KEY") and os.getenv("TAVILY_API_KEY")):
        pytest.skip("Skipping integration test; missing OPENAI_API_KEY or TAVILY_API_KEY")
    proc = subprocess.Popen(["python", "main.py"])  # assumes deps installed
    time.sleep(5)
    yield "http://localhost:8000"
    proc.terminate()


def test_research_endpoint(api_server):
    r = requests.post(f"{api_server}/research", json={"query": "test query"}, timeout=30)
    assert r.status_code == 200
    data = r.json()
    assert "summary" in data
    assert "sources" in data
