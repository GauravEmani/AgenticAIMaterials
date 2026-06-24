import os
import asyncio
import streamlit as st
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain.agents import create_agent
from langchain_mcp_adapters.client import MultiServerMCPClient

load_dotenv()

SYSTEM_PROMPT = """
You are an enterprise IT incident commander agent.

Steps:
1. Extract service name and incident description.
2. Check service health using MCP.
3. Search runbook using MCP.
4. Recommend incident action using MCP.
5. Create incident ticket using MCP.
6. Return executive incident summary:
   - severity
   - likely cause
   - immediate actions
   - ticket id
   - business impact
"""

SAMPLES = {
    "Payment latency spike": """
Service: payment-api
Incident: Customers are reporting payment failures and checkout latency.
Business impact: Revenue-impacting checkout failures.
""",
    "Order service outage": """
Service: order-service
Incident: Orders are failing after today's deployment.
Business impact: Customers cannot place orders.
""",
    "Auth service check": """
Service: auth-service
Incident: Some users reported slow login.
Business impact: Limited login complaints.
""",
}


async def run_agent(user_input: str):
    client = MultiServerMCPClient(
        {
            "itops_mcp": {
                "command": "python",
                "args": ["itops_mcp_server.py"],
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

    result = await agent.ainvoke(
        {
            "messages": [
                {"role": "user", "content": user_input}
            ]
        }
    )

    return result["messages"][-1].content, tools


def run_async(user_input: str):
    return asyncio.run(run_agent(user_input))


st.set_page_config(page_title="IT Ops MCP Agent", page_icon="🚨", layout="wide")
st.title("🚨 IT Operations Incident Commander Agent")

with st.sidebar:
    selected = st.selectbox("Sample incident", list(SAMPLES.keys()))
    if st.button("Load Sample"):
        st.session_state.input_text = SAMPLES[selected]

if "input_text" not in st.session_state:
    st.session_state.input_text = SAMPLES["Payment latency spike"]

left, right = st.columns(2)

with left:
    incident = st.text_area("Incident Input", st.session_state.input_text, height=280)
    run = st.button("Run IT Ops Agent", type="primary")

with right:
    st.subheader("Incident Command Output")
    if run:
        with st.status("Checking service health, runbook, actions and ticket creation..."):
            response, tools = run_async(incident)
            st.write("MCP tools:")
            for tool in tools:
                st.write(f"- `{tool.name}`")
        st.markdown(response)