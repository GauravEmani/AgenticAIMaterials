"""
LangChain Agent for Enterprise Procurement Approval using MCP.

The agent:
1. Receives a purchase request.
2. Calls MCP tools.
3. Checks vendor risk.
4. Checks budget.
5. Checks policy.
6. Creates approval case.
7. Gives final recommendation.
"""

import os
import asyncio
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


async def main():
    # Connect to MCP server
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

    user_request = """
    Requester: Neha Sharma
    Department: Engineering
    Vendor: Acme Cloud Services
    Amount: 18000
    Item: Annual cloud monitoring platform subscription
    """

    result = await agent.ainvoke(
        {
            "messages": [
                HumanMessage(content=user_request)
            ]
        }
    )

    print(result["messages"][-1].content)


if __name__ == "__main__":
    asyncio.run(main())