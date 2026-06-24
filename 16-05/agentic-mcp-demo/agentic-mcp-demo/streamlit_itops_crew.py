import os
import streamlit as st
from dotenv import load_dotenv

from crewai import Agent, Task, Crew, Process, LLM
from crewai_tools import MCPServerAdapter
from mcp import StdioServerParameters

load_dotenv()

AGENT_GOAL = (
    "Triage IT incidents end-to-end: check service health, consult runbooks, "
    "recommend actions, open a ticket, and return an executive summary."
)

AGENT_BACKSTORY = """
You are an enterprise IT incident commander.
You coordinate response to production incidents by chaining MCP tools.
You always:
1. Extract the service name and incident description from the input.
2. Check service health using MCP.
3. Search the runbook using MCP.
4. Recommend an incident action using MCP.
5. Create an incident ticket using MCP.
6. Return an executive incident summary covering:
   - severity
   - likely cause
   - immediate actions
   - ticket id
   - business impact
"""

EXPECTED_OUTPUT = """
A markdown executive incident summary with these sections:
- Severity
- Likely cause
- Immediate actions
- Ticket id
- Business impact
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


def run_agent(user_input: str):
    tracing=True
    server_params = StdioServerParameters(
        command="python",
        args=["itops_mcp_server.py"],
        env={**os.environ},
    )

    with MCPServerAdapter(server_params) as mcp_tools:
        llm = LLM(
            model=os.getenv("OPENAI_MODEL", "openai/gpt-4o-mini"),
            base_url=os.getenv("OPENAI_API_BASE") or os.getenv("OPENAI_BASE_URL"),
            api_key=os.getenv("OPENAI_API_KEY"),
            temperature=0,
        )

        agent = Agent(
            role="Enterprise IT Incident Commander",
            goal=AGENT_GOAL,
            backstory=AGENT_BACKSTORY,
            tools=list(mcp_tools),
            llm=llm,
            verbose=False,
            allow_delegation=False,
        )

        task = Task(
            description=(
                "Handle the following incident report and produce the executive "
                "summary as instructed.\n\nIncident report:\n"
                f"{user_input}"
            ),
            expected_output=EXPECTED_OUTPUT,
            agent=agent,
        )

        crew = Crew(
            agents=[agent],
            tasks=[task],
            process=Process.sequential,
            verbose=False,
        )

        result = crew.kickoff()
        tool_names = [t.name for t in mcp_tools]


    return str(result), tool_names


st.set_page_config(page_title="IT Ops MCP Agent (CrewAI)", page_icon="🚨", layout="wide")
st.title("🚨 IT Operations Incident Commander Agent — CrewAI")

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
            response, tools = run_agent(incident)
            st.write("MCP tools:")
            for tool in tools:
                st.write(f"- `{tool}`")
        st.markdown(response)
