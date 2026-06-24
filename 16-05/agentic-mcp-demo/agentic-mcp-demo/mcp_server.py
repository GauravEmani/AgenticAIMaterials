"""
Simple MCP Server for Agentic AI.This server exposes tools that agents can call.
Think of this as an enterprise tool/API layer.
"""

from mcp.server.fastmcp import FastMCP

# Create MCP server
mcp = FastMCP("Agentic Training MCP Server")


# Fake enterprise knowledge base
POLICIES = {
    "leave_policy": "Employees get 24 paid leaves per year. Approval is required from manager.",
    "travel_policy": "Domestic travel needs manager approval. International travel needs VP approval.",
    "expense_policy": "Expenses must be submitted within 30 days with valid receipts.",
}


@mcp.tool()
def get_company_policy(policy_name: str) -> str:
    """
    Return company policy by name.

    Example input:
    - leave_policy
    - travel_policy
    - expense_policy
    """
    return POLICIES.get(
        policy_name,
        "Policy not found. Available policies: leave_policy, travel_policy, expense_policy."
    )


@mcp.tool()
def calculate_training_budget(employee_count: int, budget_per_employee: float) -> float:
    """
    Calculate total training budget.

    Example:
    employee_count=50
    budget_per_employee=1000
    """
    return employee_count * budget_per_employee


# Run server over stdio
if __name__ == "__main__":
    mcp.run()