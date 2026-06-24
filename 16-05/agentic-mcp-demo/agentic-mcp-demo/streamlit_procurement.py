"""
Streamlit app for Enterprise Procurement MCP Agent.

Run:
streamlit run streamlit_procurement_app.py
"""

import os
import asyncio
import streamlit as st
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain.agents import create_agent
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_core.messages import HumanMessage

load_dotenv()


SYSTEM_PROMPT = """
You are an enterprise procurement approval agent.

Your job:
1. Extract purchase request details.
2. Check vendor risk using MCP tools.
3. Check department budget using MCP tools.
4. Evaluate procurement policy using MCP tools.
5. Decide recommendation:
   - APPROVE if budget is available, vendor is low/medium risk, vendor is approved, and policy passes.
   - ESCALATE if budget is available but vendor/policy needs review.
   - REJECT if budget is not available.
6. Create an approval case using MCP tools.
7. Return a clear audit-friendly explanation.

Always use MCP tools for vendor, budget, policy, and case creation.
"""


SAMPLE_REQUESTS = {
    "Low-risk approved vendor": """
Requester: Neha Sharma
Department: Engineering
Vendor: Acme Cloud Services
Amount: 18000
Item: Annual cloud monitoring platform subscription
""",
    "Medium-risk hardware purchase": """
Requester: Rahul Verma
Department: Engineering
Vendor: Global Hardware Ltd
Amount: 72000
Item: GPU servers for AI model training
""",
    "High-risk new AI vendor": """
Requester: Priya Mehta
Department: Sales
Vendor: Unknown AI Tools Inc
Amount: 15000
Item: AI sales automation software subscription
""",
    "Budget not available": """
Requester: Amit Kumar
Department: HR
Vendor: Rapid Consulting Group
Amount: 60000
Item: Leadership training workshop
""",
    "Unknown department": """
Requester: Sara Khan
Department: Innovation Lab
Vendor: Acme Cloud Services
Amount: 12000
Item: Prototype cloud environment
""",
}


@st.cache_resource
def get_event_loop():
    """
    Streamlit reruns the script often.
    This helper gives a reusable event loop.
    """
    loop = asyncio.new_event_loop()
    return loop


async def build_agent():
    """
    Build LangChain ReAct agent with MCP tools.
    """

    script_dir = os.path.dirname(os.path.abspath(__file__))
    mcp_server_path = os.path.join(script_dir, "mcp_procurement_server.py")

    client = MultiServerMCPClient(
        {
            "procurement_mcp": {
                "command": "python",
                "args": [mcp_server_path],
                "transport": "stdio",
            }
        }
    )

    tools = await client.get_tools()

    llm = ChatOpenAI(
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        temperature=0,
    )

    agent = create_agent(
        model=llm,
        tools=tools,
        system_prompt=SYSTEM_PROMPT,
    )

    return agent, tools


async def run_agent(user_input: str):
    """
    Run procurement agent.
    """

    agent, tools = await build_agent()

    result = await agent.ainvoke(
        {
            "messages": [
                HumanMessage(content=user_input)
            ]
        }
    )

    return result["messages"][-1].content, tools


def run_async(user_input: str):
    """
    Run async LangChain code from Streamlit.
    """

    loop = get_event_loop()

    if loop.is_running():
        return asyncio.run(run_agent(user_input))

    return loop.run_until_complete(run_agent(user_input))


# ---------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------

st.set_page_config(
    page_title="Enterprise Procurement MCP Agent",
    page_icon="🏢",
    layout="wide",
)

st.title("🏢 Enterprise Procurement Approval Agent")
st.caption("Industry-style Agentic AI demo using MCP + LangChain + OpenAI")

with st.sidebar:
    st.header("Demo Controls")

    st.write("**MCP Server**")
    st.code("mcp_procurement_server.py")

    st.write("**Model**")
    st.code(os.getenv("OPENAI_MODEL", "gpt-4o-mini"))

    st.divider()

    selected_sample = st.selectbox(
        "Choose sample purchase request",
        list(SAMPLE_REQUESTS.keys()),
    )

    if st.button("Load Sample"):
        st.session_state.purchase_request = SAMPLE_REQUESTS[selected_sample]

    if st.button("Clear"):
        st.session_state.purchase_request = ""
        st.session_state.agent_response = ""
        st.rerun()


if "purchase_request" not in st.session_state:
    st.session_state.purchase_request = SAMPLE_REQUESTS["Low-risk approved vendor"]

if "agent_response" not in st.session_state:
    st.session_state.agent_response = ""


left_col, right_col = st.columns([1, 1])


with left_col:
    st.subheader("Purchase Request")

    purchase_request = st.text_area(
        "Edit request",
        value=st.session_state.purchase_request,
        height=300,
    )

    run_button = st.button("Run Procurement Agent", type="primary")


with right_col:
    st.subheader("Agent Decision")

    if run_button:
        with st.status("Agent is checking vendor risk, budget, policy, and creating case...", expanded=True):
            try:
                response, tools = run_async(purchase_request)

                st.write("MCP tools connected:")
                for tool in tools:
                    st.write(f"- `{tool.name}`")

                st.session_state.agent_response = response

            except Exception as e:
                st.session_state.agent_response = f"Error: {e}"

    if st.session_state.agent_response:
        st.markdown(st.session_state.agent_response)


st.divider()

with st.expander("Sample input format"):
    st.code(
        """
Requester: Neha Sharma
Department: Engineering
Vendor: Acme Cloud Services
Amount: 18000
Item: Annual cloud monitoring platform subscription
""",
        language="text",
    )