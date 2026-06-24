"""
Advanced Industry MCP Server: Enterprise Procurement Approval

This MCP server mimics real enterprise systems:
1. Vendor Risk System
2. Budget System
3. Procurement Policy System
4. Approval Workflow System

In real companies, these tools would connect to ERP, finance,
vendor management, GRC, or workflow platforms.
"""

from typing import Dict, Any
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("Enterprise Procurement MCP Server")


# ---------------------------------------------------------------------
# Mock enterprise data
# ---------------------------------------------------------------------

VENDOR_RISK_DB = {
    "Acme Cloud Services": {
        "risk_score": 25,
        "risk_level": "LOW",
        "approved_vendor": True,
        "notes": "Existing approved cloud vendor.",
    },
    "Global Hardware Ltd": {
        "risk_score": 55,
        "risk_level": "MEDIUM",
        "approved_vendor": True,
        "notes": "Approved vendor but requires finance review for large orders.",
    },
    "Unknown AI Tools Inc": {
        "risk_score": 82,
        "risk_level": "HIGH",
        "approved_vendor": False,
        "notes": "New vendor. Security and legal review required.",
    },
    "Rapid Consulting Group": {
        "risk_score": 68,
        "risk_level": "MEDIUM",
        "approved_vendor": False,
        "notes": "Consulting vendor not yet onboarded.",
    },
}


DEPARTMENT_BUDGET_DB = {
    "Engineering": {
        "annual_budget": 500000,
        "spent": 375000,
    },
    "HR": {
        "annual_budget": 120000,
        "spent": 90000,
    },
    "Sales": {
        "annual_budget": 300000,
        "spent": 250000,
    },
    "Finance": {
        "annual_budget": 180000,
        "spent": 120000,
    },
}


POLICY_RULES = {
    "auto_approval_limit": 5000,
    "manager_approval_limit": 25000,
    "finance_approval_limit": 100000,
    "high_risk_vendor_requires_security_review": True,
    "new_vendor_requires_legal_review": True,
}


APPROVAL_LOG = []


# ---------------------------------------------------------------------
# MCP Tool 1: Vendor risk check
# ---------------------------------------------------------------------

@mcp.tool()
def check_vendor_risk(vendor_name: str) -> Dict[str, Any]:
    """
    Check vendor risk information.

    Args:
        vendor_name: Name of the vendor.

    Returns:
        Vendor risk profile.
    """

    vendor = VENDOR_RISK_DB.get(vendor_name)

    if not vendor:
        return {
            "vendor_name": vendor_name,
            "risk_score": 90,
            "risk_level": "UNKNOWN",
            "approved_vendor": False,
            "notes": "Vendor not found in vendor master. Treat as high risk.",
        }

    return {
        "vendor_name": vendor_name,
        **vendor,
    }


# ---------------------------------------------------------------------
# MCP Tool 2: Budget check
# ---------------------------------------------------------------------

@mcp.tool()
def check_department_budget(department: str, requested_amount: float) -> Dict[str, Any]:
    """
    Check whether department has enough remaining budget.

    Args:
        department: Department name.
        requested_amount: Purchase request amount.

    Returns:
        Budget status.
    """

    budget = DEPARTMENT_BUDGET_DB.get(department)

    if not budget:
        return {
            "department": department,
            "budget_found": False,
            "message": "Department budget not found.",
            "can_afford": False,
        }

    remaining_budget = budget["annual_budget"] - budget["spent"]
    can_afford = requested_amount <= remaining_budget

    return {
        "department": department,
        "budget_found": True,
        "annual_budget": budget["annual_budget"],
        "spent": budget["spent"],
        "remaining_budget": remaining_budget,
        "requested_amount": requested_amount,
        "can_afford": can_afford,
    }


# ---------------------------------------------------------------------
# MCP Tool 3: Procurement policy check
# ---------------------------------------------------------------------

@mcp.tool()
def evaluate_procurement_policy(
    amount: float,
    risk_level: str,
    approved_vendor: bool,
) -> Dict[str, Any]:
    """
    Evaluate procurement approval policy.

    Args:
        amount: Purchase amount.
        risk_level: Vendor risk level.
        approved_vendor: Whether vendor is already approved.

    Returns:
        Required approval route and policy flags.
    """

    required_reviews = []

    # Amount-based approval route
    if amount <= POLICY_RULES["auto_approval_limit"]:
        approval_route = "AUTO_APPROVAL"
    elif amount <= POLICY_RULES["manager_approval_limit"]:
        approval_route = "MANAGER_APPROVAL"
    elif amount <= POLICY_RULES["finance_approval_limit"]:
        approval_route = "FINANCE_APPROVAL"
    else:
        approval_route = "EXECUTIVE_APPROVAL"

    # Risk-based controls
    if risk_level in ["HIGH", "UNKNOWN"]:
        required_reviews.append("SECURITY_REVIEW")

    # Vendor onboarding control
    if not approved_vendor:
        required_reviews.append("LEGAL_VENDOR_ONBOARDING_REVIEW")

    return {
        "amount": amount,
        "risk_level": risk_level,
        "approved_vendor": approved_vendor,
        "approval_route": approval_route,
        "required_reviews": required_reviews,
        "policy_passed": len(required_reviews) == 0,
    }


# ---------------------------------------------------------------------
# MCP Tool 4: Create approval case
# ---------------------------------------------------------------------

@mcp.tool()
def create_approval_case(
    requester: str,
    department: str,
    vendor_name: str,
    amount: float,
    item_description: str,
    recommendation: str,
    reason: str,
) -> Dict[str, Any]:
    """
    Create an approval case.

    Args:
        requester: Employee requesting purchase.
        department: Department name.
        vendor_name: Vendor name.
        amount: Purchase amount.
        item_description: What is being purchased.
        recommendation: APPROVE, REJECT, or ESCALATE.
        reason: Explanation for recommendation.

    Returns:
        Created approval case.
    """

    case_id = f"PROC-{1000 + len(APPROVAL_LOG) + 1}"

    case = {
        "case_id": case_id,
        "requester": requester,
        "department": department,
        "vendor_name": vendor_name,
        "amount": amount,
        "item_description": item_description,
        "recommendation": recommendation,
        "reason": reason,
        "status": "CREATED",
    }

    APPROVAL_LOG.append(case)

    return case


# ---------------------------------------------------------------------
# MCP Tool 5: List approval cases
# ---------------------------------------------------------------------

@mcp.tool()
def list_approval_cases() -> Dict[str, Any]:
    """
    Return all approval cases created during this server session.
    """

    return {
        "total_cases": len(APPROVAL_LOG),
        "cases": APPROVAL_LOG,
    }


if __name__ == "__main__":
    mcp.run()