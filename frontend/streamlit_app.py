import streamlit as st
import requests
from typing import Dict, Any

API_BASE_URL = "http://localhost:8000"

st.set_page_config(page_title="AI Research Assistant", page_icon="🔍", layout="wide")

st.title("🔍 AI Research Assistant")
st.caption("Multi-Agent Research with Web Search, Summarization, and Q&A")


def call_research_api(query: str) -> Dict[str, Any] | None:
    try:
        resp = requests.post(f"{API_BASE_URL}/research", json={"query": query}, timeout=120)
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        st.error(f"API Error: {e}")
        return None


with st.sidebar:
    st.header("How it works")
    st.markdown(
        "1. Search Agent finds relevant sources\n\n"
        "2. Summarizer Agent processes content\n\n"
        "3. Q&A Agent provides answers\n\n"
        "4. Coordinator orchestrates the workflow"
    )
    st.header("Example Queries")
    for q in [
        "Latest developments in Graph RAG",
        "Recent advances in quantum computing",
        "Current state of autonomous vehicles",
        "Climate change impact on agriculture",
    ]:
        if st.button(q, key=f"example_{q}"):
            st.session_state.query = q

query = st.text_input(
    "Enter your research query:",
    value=st.session_state.get("query", ""),
    placeholder="e.g., What are the latest papers on Graph RAG?",
)

if st.button("🔍 Research", type="primary"):
    if query.strip():
        with st.spinner("Researching... This may take a moment."):
            result = call_research_api(query.strip())
        if result:
            st.session_state.last_result = result
            st.header("📋 Research Summary")
            st.write(result.get("summary", ""))

            st.header("📚 Sources")
            for i, src in enumerate(result.get("sources", []), start=1):
                with st.expander(f"Source {i}: {src.get('title','')}"):
                    st.write(f"**URL:** {src.get('url','')}")
                    st.write(f"**Content:** {src.get('content','')}")

            if result.get("follow_up_questions"):
                st.header("💡 Follow-up Questions")
                for q in result["follow_up_questions"]:
                    if st.button(q, key=f"followup_{q}"):
                        st.session_state.query = q
                        st.rerun()

            with st.expander("🔧 Technical Details"):
                st.json(result.get("metadata", {}))
    else:
        st.warning("Please enter a research query.")

if "last_result" in st.session_state and not query:
    st.header("📋 Previous Research")
    st.write(st.session_state["last_result"].get("summary", ""))
