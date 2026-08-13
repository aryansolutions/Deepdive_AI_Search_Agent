"""Streamlit UI for DeepDive.

Streams the LangGraph execution live: shows the plan as soon as it's ready,
each sub-question's findings as they land (they run in parallel), and then
the final cited report - plus whether the fact-checker requested a revision.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import streamlit as st

from deepdive.graph import build_graph
from deepdive.config import settings

st.set_page_config(page_title="DeepDive - Autonomous Research Agent", page_icon="🔎", layout="wide")

st.title("🔎 DeepDive")
st.caption("An autonomous multi-agent research system: plans, researches in parallel, "
           "writes a cited report, and fact-checks itself before answering.")

with st.sidebar:
    st.subheader("Configuration")
    st.text(f"Model: {settings.openai_model}")
    st.text(f"Search: {'Tavily' if settings.tavily_api_key else 'DuckDuckGo (no key)'}")
    st.text(f"Max sub-questions: {settings.max_sub_questions}")
    st.text(f"Max revision loops: {settings.max_revisions}")
    if not settings.openai_api_key:
        st.error("OPENAI_API_KEY is not set. Add it to a .env file or your environment.")
    st.markdown("---")
    st.markdown(
        "**Architecture**\n\n"
        "`planner` → `researcher` (parallel, one per sub-question) → "
        "`synthesizer` → `critic` → loop back to `synthesizer` if unverified, "
        "else `finalize`."
    )

query = st.text_input("Research question", placeholder="e.g. How does LangGraph handle parallel agent execution?")
run_clicked = st.button("Run research", type="primary", disabled=not settings.openai_api_key)

plan_box = st.container()
findings_box = st.container()
critic_box = st.container()
report_box = st.container()

if run_clicked and query:
    graph = build_graph()
    inputs = {"query": query, "revision_count": 0}

    seen_plan = False
    finding_placeholders = {}
    revision_pass = 0

    with st.spinner("Researching..."):
        for update in graph.stream(inputs, stream_mode="updates"):
            for node_name, node_output in update.items():

                if node_name == "planner" and not seen_plan:
                    seen_plan = True
                    with plan_box:
                        st.subheader("📋 Research plan")
                        for i, sq in enumerate(node_output["sub_questions"], start=1):
                            st.markdown(f"{i}. {sq}")

                elif node_name == "researcher":
                    finding = node_output["findings"][0]
                    with findings_box:
                        with st.expander(f"🔍 {finding.sub_question}", expanded=False):
                            st.write(finding.summary)
                            for s in finding.sources:
                                st.markdown(f"- [{s.title}]({s.url})")

                elif node_name == "critic":
                    revision_pass += 1
                    verified = node_output["verification"].overall_verified
                    with critic_box:
                        if verified:
                            st.success(f"✅ Fact-check passed (pass {revision_pass})")
                        else:
                            notes = node_output["verification"].revision_notes
                            st.warning(f"⚠️ Fact-check requested a revision (pass {revision_pass}): {notes}")

                elif node_name == "finalize":
                    with report_box:
                        st.subheader("📄 Final report")
                        st.markdown(node_output["final_report"])

elif run_clicked and not query:
    st.warning("Enter a research question first.")
