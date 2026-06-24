import os
import asyncio
import streamlit as st
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain.agents import create_agent
from langchain_mcp_adapters.client import MultiServerMCPClient

load_dotenv()

SYSTEM_PROMPT = """
You are an insurance claim triage agent.

Steps:
1. Extract policy_id, claimed_amount, incident_delay_days, and incident description.
2. Validate policy using MCP.
3. Estimate payout using MCP.
4. Assess fraud risk using MCP.
5. Create claim case using MCP.
6. Recommend FAST_TRACK, MANUAL_REVIEW, INVESTIGATE, or REJECT.
Rules:
- REJECT if policy inactive or not found.
- INVESTIGATE if fraud risk is HIGH.
- MANUAL_REVIEW if fraud risk is MEDIUM.
- FAST_TRACK if policy is active and fraud risk is LOW.
"""

SAMPLES = {
    "Low-risk auto claim": """
Policy ID: POL1001
Claimed amount: 180000
Incident delay days: 2
Incident: Minor vehicle collision with repair invoice attached
""",
    "High-risk health claim": """
Policy ID: POL1002
Claimed amount: 1100000
Incident delay days: 16
Incident: Hospitalization claim submitted late with high value bill
""",
    "Inactive policy claim": """
Policy ID: POL1003
Claimed amount: 250000
Incident delay days: 3
Incident: Vehicle accident claim
""",
}


async def run_agent(user_input: str):
    client = MultiServerMCPClient(
        {
            "insurance_mcp": {
                "command": "python",
                "args": ["mcp_insurance_server.py"],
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


st.set_page_config(page_title="Insurance MCP Agent", page_icon="🛡️", layout="wide")
st.title("🛡️ Insurance Claim Triage Agent")

with st.sidebar:
    selected = st.selectbox("Sample claim", list(SAMPLES.keys()))
    if st.button("Load Sample"):
        st.session_state.input_text = SAMPLES[selected]

if "input_text" not in st.session_state:
    st.session_state.input_text = SAMPLES["Low-risk auto claim"]

left, right = st.columns(2)

with left:
    claim = st.text_area("Claim Request", st.session_state.input_text, height=280)
    run = st.button("Run Insurance Agent", type="primary")

with right:
    st.subheader("Claim Recommendation")
    if run:
        with st.status("Validating policy, estimating payout, assessing fraud risk..."):
            response, tools = run_async(claim)
            st.write("MCP tools:")
            for tool in tools:
                st.write(f"- `{tool.name}`")
        st.markdown(response)