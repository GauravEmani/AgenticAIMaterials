from typing import Dict, Any
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("Banking SME Loan MCP Server")

CUSTOMER_DB = {
    "CUST1001": {
        "name": "Aarav Manufacturing Pvt Ltd",
        "kyc_status": "VERIFIED",
        "credit_score": 782,
        "annual_revenue": 85000000,
        "existing_debt": 18000000,
        "industry": "Manufacturing",
        "fraud_flags": [],
    },
    "CUST1002": {
        "name": "Nova Retail Traders",
        "kyc_status": "PENDING",
        "credit_score": 640,
        "annual_revenue": 22000000,
        "existing_debt": 9000000,
        "industry": "Retail",
        "fraud_flags": ["recent_address_change"],
    },
    "CUST1003": {
        "name": "BluePeak Logistics",
        "kyc_status": "VERIFIED",
        "credit_score": 705,
        "annual_revenue": 54000000,
        "existing_debt": 24000000,
        "industry": "Logistics",
        "fraud_flags": [],
    },
}


@mcp.tool()
def get_customer_profile(customer_id: str) -> Dict[str, Any]:
    """Fetch customer profile from core banking system."""
    customer = CUSTOMER_DB.get(customer_id)

    if not customer:
        return {
            "customer_found": False,
            "customer_id": customer_id,
            "message": "Customer not found in core banking system.",
        }

    return {
        "customer_found": True,
        "customer_id": customer_id,
        **customer,
    }


@mcp.tool()
def calculate_debt_service_ratio(
    annual_revenue: float,
    existing_debt: float,
    requested_loan_amount: float,
) -> Dict[str, Any]:
    """Calculate simple debt exposure ratio."""
    total_debt = existing_debt + requested_loan_amount
    debt_ratio = round(total_debt / annual_revenue, 2)

    return {
        "annual_revenue": annual_revenue,
        "existing_debt": existing_debt,
        "requested_loan_amount": requested_loan_amount,
        "total_debt_after_loan": total_debt,
        "debt_ratio": debt_ratio,
        "risk_band": (
            "LOW" if debt_ratio <= 0.35
            else "MEDIUM" if debt_ratio <= 0.55
            else "HIGH"
        ),
    }


@mcp.tool()
def evaluate_loan_policy(
    kyc_status: str,
    credit_score: int,
    debt_ratio: float,
    fraud_flag_count: int,
) -> Dict[str, Any]:
    """Apply simplified credit policy rules."""
    blockers = []
    conditions = []

    if kyc_status != "VERIFIED":
        blockers.append("KYC_NOT_VERIFIED")

    if credit_score < 650:
        blockers.append("LOW_CREDIT_SCORE")
    elif credit_score < 720:
        conditions.append("MANUAL_CREDIT_REVIEW")

    if debt_ratio > 0.55:
        blockers.append("HIGH_DEBT_EXPOSURE")
    elif debt_ratio > 0.35:
        conditions.append("COLLATERAL_REVIEW")

    if fraud_flag_count > 0:
        conditions.append("FRAUD_OPS_REVIEW")

    if blockers:
        decision = "REJECT"
    elif conditions:
        decision = "ESCALATE"
    else:
        decision = "APPROVE"

    return {
        "decision": decision,
        "blockers": blockers,
        "conditions": conditions,
    }


@mcp.tool()
def create_credit_case(
    customer_id: str,
    requested_amount: float,
    decision: str,
    reason: str,
) -> Dict[str, Any]:
    """Create credit workflow case."""
    return {
        "case_id": f"LOAN-{customer_id}-{int(requested_amount)}",
        "customer_id": customer_id,
        "requested_amount": requested_amount,
        "decision": decision,
        "reason": reason,
        "status": "CREATED",
    }


if __name__ == "__main__":
    mcp.run()