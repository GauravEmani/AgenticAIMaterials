"""
LangChain agent calling MCP tools.

The agent gets tools from the MCP server and decides when to call them.
"""

import asyncio
import os
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain.agents import create_agent
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_core.messages import HumanMessage

load_dotenv()


async def main():
    # Connect LangChain to local MCP server
    script_dir = os.path.dirname(os.path.abspath(__file__))
    mcp_server_path = os.path.join(script_dir, "mcp_server.py")
    
    client = MultiServerMCPClient(
        {
            "training_mcp": {
                "command": "python",
                "args": [mcp_server_path],
                "transport": "stdio",
            }
        }
    )

    # Load MCP tools as LangChain tools
    try:
        tools = await client.get_tools()
    except Exception as e:
        print(f"Error loading tools from MCP server: {e}")
        print("Make sure mcp_server.py is properly configured and accessible.")
        raise

    # OpenAI LLM from .env
    llm = ChatOpenAI(
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        temperature=0,
    )

    # Create a ReAct agent
    agent = create_agent(
        model=llm,
        tools=tools,
    )

    # Ask question that requires MCP tool
    result = await agent.ainvoke(
        {
            "messages": [
                HumanMessage(content="What is our leave policy? Also calculate training budget for 25 employees with 1500 per employee.I am from japan")
            ]
        }
    )
    

    # Print final answer
    print(result["messages"][-1].content)


if __name__ == "__main__":
    asyncio.run(main())