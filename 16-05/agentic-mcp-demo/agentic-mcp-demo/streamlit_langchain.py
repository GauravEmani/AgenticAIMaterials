"""
Streamlit UI for LangChain + MCP Agent.

Before running:
1. Keep mcp_server.py in the same folder.
2. Add OPENAI_API_KEY and OPENAI_MODEL in .env.
3. Run:
   streamlit run streamlit_langchain_agent.py
"""

import os
import asyncio
import streamlit as st
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain.agents import create_agent

from langchain_mcp_adapters.client import MultiServerMCPClient

load_dotenv()

st.set_page_config(
    page_title="Agentic AI MCP Demo",
    page_icon="🤖",
    layout="wide",
)

SAMPLE_INPUTS = [
    "What is our leave policy?",
    "Explain the travel policy for employees.",
    "Calculate training budget for 25 employees with 1500 per employee.",
    "What is the expense policy and calculate budget for 40 employees with 2000 per employee?",
    "Which company policies are available?",
]


async def run_agent(user_input: str):
    """
    Create MCP client, load tools, create LangChain agent,
    and execute user query.
    """

    # Connect to local MCP server
    client = MultiServerMCPClient(
        {
            "training_mcp": {
                "command": "python",
                "args": ["mcp_server.py"],
                "transport": "stdio",
            }
        }
    )

    # Convert MCP tools into LangChain-compatible tools
    tools = await client.get_tools()

    # OpenAI model from .env
    llm = ChatOpenAI(
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        temperature=0,
    )

    # Create LangGraph ReAct agent
    agent = create_agent(llm, tools)

    # Run agent
    result = await agent.ainvoke(
        {
            "messages": [
                (
                    "system",
                    "You are an enterprise assistant. Use MCP tools whenever required.",
                ),
                ("user", user_input),
            ]
        }
    )

    return result["messages"][-1].content, tools


def run_async_agent(user_input: str):
    """
    Streamlit runs synchronously, so this helper runs async agent code.
    """
    return asyncio.run(run_agent(user_input))


# ---------------- UI ----------------

st.title("🤖 Agentic AI with MCP + LangChain + OpenAI")
st.caption("Simple Streamlit app where LangChain agent calls tools from local MCP server.")

with st.sidebar:
    st.header("⚙️ Configuration")

    st.write("**MCP Server**")
    st.code("mcp_server.py", language="bash")

    st.write("**LLM Model**")
    st.code(os.getenv("OPENAI_MODEL", "gpt-4o-mini"))

    st.divider()

    st.subheader("🧪 Sample Inputs")

    selected_sample = st.radio(
        "Choose one sample:",
        SAMPLE_INPUTS,
        index=0,
    )

    use_sample = st.button("Use Selected Sample")

    st.divider()

    if st.button("Clear Chat"):
        st.session_state.messages = []
        st.rerun()


# Store chat history
if "messages" not in st.session_state:
    st.session_state.messages = []


# Show old messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# Input can come from sidebar sample or chat box
prompt = None

if use_sample:
    prompt = selected_sample

chat_prompt = st.chat_input("Ask about policy or training budget...")

if chat_prompt:
    prompt = chat_prompt


if prompt:
    # Show user message
    st.session_state.messages.append(
        {
            "role": "user",
            "content": prompt,
        }
    )

    with st.chat_message("user"):
        st.markdown(prompt)

    # Run agent
    with st.chat_message("assistant"):
        with st.status("Calling LangChain agent and MCP tools...", expanded=True):
            try:
                response, tools = run_async_agent(prompt)

                st.write("Connected MCP tools:")
                for tool in tools:
                    st.write(f"- `{tool.name}`")

            except Exception as e:
                response = f"Error: {e}"

        st.markdown(response)

    # Save assistant response
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": response,
        }
    )