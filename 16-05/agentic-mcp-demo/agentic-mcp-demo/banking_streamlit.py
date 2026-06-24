import os
import asyncio
import streamlit as st
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain.agents import create_agent
from langchain_mcp_adapters.client import MultiServerMCPClient

load_dotenv()

SYSTEM_PROMPT = """
You are a senior banking credit approval agent.

Steps:
1. Extract customer_id and requested loan amount.
2. Use MCP tools to fetch customer profile.
3. Calculate debt service ratio.
4. Evaluate credit policy.
5. Create credit case.
6. Return final decision: APPROVE, ESCALATE, or REJECT.
Keep response audit-friendly and executive-readable.
"""

SAMPLES = {
    "Strong SME borrower": """
Customer ID: CUST1001
Requested loan amount: 10000000
Purpose: Expand production line for export orders
""",
    "KYC pending borrower": """
Customer ID: CUST1002
Requested loan amount: 5000000
Purpose: Working capital for retail expansion
""",
    "Debt-heavy logistics borrower": """
Customer ID: CUST1003
Requested loan amount: 12000000
Purpose: Add new delivery fleet
""",
}


async def run_agent(user_input: str):
    client = MultiServerMCPClient(
        {
            "banking_mcp": {
                "command": "python",
                "args": ["mcp_banking_server.py"],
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


st.set_page_config(page_title="Banking MCP Agent", page_icon="🏦", layout="wide")
st.title("🏦 Banking SME Loan Approval Agent")

with st.sidebar:
    selected = st.selectbox("Sample loan request", list(SAMPLES.keys()))
    if st.button("Load Sample"):
        st.session_state.input_text = SAMPLES[selected]

if "input_text" not in st.session_state:
    st.session_state.input_text = SAMPLES["Strong SME borrower"]

left, right = st.columns(2)

with left:
    request = st.text_area("Loan Request", st.session_state.input_text, height=280)
    run = st.button("Run Banking Agent", type="primary")

with right:
    st.subheader("Credit Decision")
    if run:
        with st.status("Checking customer, credit risk, policy and creating case..."):
            response, tools = run_async(request)
            st.write("MCP tools:")
            for tool in tools:
                st.write(f"- `{tool.name}`")
        st.markdown(response)