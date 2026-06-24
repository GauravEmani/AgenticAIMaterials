from typing import Dict, Any
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("Insurance Claim MCP Server")

POLICY_DB = {
    "POL1001": {
        "customer": "Meera Iyer",
        "policy_type": "Auto",
        "active": True,
        "coverage_limit": 800000,
        "deductible": 20000,
        "prior_claims": 1,
    },
    "POL1002": {
        "customer": "Rohan Malhotra",
        "policy_type": "Health",
        "active": True,
        "coverage_limit": 1200000,
        "deductible": 50000,
        "prior_claims": 4,
    },
    "POL1003": {
        "customer": "Anika Rao",
        "policy_type": "Auto",
        "active": False,
        "coverage_limit": 600000,
        "deductible": 15000,
        "prior_claims": 2,
    },
}


@mcp.tool()
def validate_policy(policy_id: str) -> Dict[str, Any]:
    """Validate policy status and coverage."""
    policy = POLICY_DB.get(policy_id)

    if not policy:
        return {
            "policy_found": False,
            "policy_id": policy_id,
            "message": "Policy not found.",
        }

    return {
        "policy_found": True,
        "policy_id": policy_id,
        **policy,
    }


@mcp.tool()
def estimate_claim_payout(
    claimed_amount: float,
    coverage_limit: float,
    deductible: float,
) -> Dict[str, Any]:
    """Estimate payable claim amount."""
    payable = max(0, min(claimed_amount, coverage_limit) - deductible)

    return {
        "claimed_amount": claimed_amount,
        "coverage_limit": coverage_limit,
        "deductible": deductible,
        "estimated_payout": payable,
    }


@mcp.tool()
def assess_fraud_risk(
    prior_claims: int,
    claimed_amount: float,
    coverage_limit: float,
    incident_delay_days: int,
) -> Dict[str, Any]:
    """Calculate simplified fraud risk score."""
    score = 0

    if prior_claims >= 3:
        score += 30

    if claimed_amount > coverage_limit * 0.8:
        score += 30

    if incident_delay_days > 10:
        score += 25

    risk_level = "LOW" if score < 30 else "MEDIUM" if score < 60 else "HIGH"

    return {
        "fraud_score": score,
        "fraud_risk_level": risk_level,
        "flags": {
            "high_prior_claims": prior_claims >= 3,
            "near_limit_claim": claimed_amount > coverage_limit * 0.8,
            "late_reporting": incident_delay_days > 10,
        },
    }


@mcp.tool()
def create_claim_case(
    policy_id: str,
    claimed_amount: float,
    recommendation: str,
    reason: str,
) -> Dict[str, Any]:
    """Create claim case."""
    return {
        "case_id": f"CLM-{policy_id}-{int(claimed_amount)}",
        "policy_id": policy_id,
        "claimed_amount": claimed_amount,
        "recommendation": recommendation,
        "reason": reason,
        "status": "CREATED",
    }


if __name__ == "__main__":
    mcp.run()