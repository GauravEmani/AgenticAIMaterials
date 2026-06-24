from typing import Dict, Any
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("IT Operations Incident MCP Server")

SERVICE_STATUS = {
    "payment-api": {
        "status": "DEGRADED",
        "cpu": 87,
        "memory": 78,
        "error_rate": 7.8,
        "latency_ms": 950,
        "last_deploy": "2026-05-16 09:30",
    },
    "auth-service": {
        "status": "HEALTHY",
        "cpu": 42,
        "memory": 61,
        "error_rate": 0.3,
        "latency_ms": 120,
        "last_deploy": "2026-05-15 18:10",
    },
    "order-service": {
        "status": "DOWN",
        "cpu": 96,
        "memory": 91,
        "error_rate": 18.5,
        "latency_ms": 3000,
        "last_deploy": "2026-05-16 10:00",
    },
}

RUNBOOKS = {
    "payment-api": [
        "Check recent deployment.",
        "Review payment gateway timeout logs.",
        "Scale replicas if CPU > 80%.",
        "Rollback last deploy if error rate > 5% after release.",
    ],
    "order-service": [
        "Check database connection pool.",
        "Restart service if memory > 90%.",
        "Rollback last deployment if outage started after release.",
        "Notify commerce on-call.",
    ],
}


@mcp.tool()
def check_service_health(service_name: str) -> Dict[str, Any]:
    """Check service health metrics."""
    service = SERVICE_STATUS.get(service_name)

    if not service:
        return {
            "service_found": False,
            "service_name": service_name,
            "message": "Service not found.",
        }

    return {
        "service_found": True,
        "service_name": service_name,
        **service,
    }


@mcp.tool()
def search_runbook(service_name: str) -> Dict[str, Any]:
    """Fetch runbook steps for service."""
    return {
        "service_name": service_name,
        "runbook_steps": RUNBOOKS.get(
            service_name,
            ["No runbook found. Escalate to platform team."]
        ),
    }


@mcp.tool()
def recommend_incident_action(
    status: str,
    cpu: float,
    memory: float,
    error_rate: float,
    latency_ms: float,
) -> Dict[str, Any]:
    """Recommend incident response action."""
    actions = []

    if status == "DOWN":
        severity = "SEV1"
        actions.append("OPEN_MAJOR_INCIDENT")
    elif status == "DEGRADED":
        severity = "SEV2"
        actions.append("OPEN_INCIDENT")
    else:
        severity = "SEV3"

    if cpu > 80:
        actions.append("SCALE_SERVICE")

    if memory > 90:
        actions.append("RESTART_SERVICE")

    if error_rate > 5:
        actions.append("CHECK_RECENT_DEPLOYMENT_OR_ROLLBACK")

    if latency_ms > 1000:
        actions.append("CHECK_DEPENDENCY_TIMEOUTS")

    return {
        "severity": severity,
        "recommended_actions": actions,
    }


@mcp.tool()
def create_incident_ticket(
    service_name: str,
    severity: str,
    summary: str,
    actions: str,
) -> Dict[str, Any]:
    """Create incident ticket."""
    return {
        "ticket_id": f"INC-{service_name.upper()}-{severity}",
        "service_name": service_name,
        "severity": severity,
        "summary": summary,
        "actions": actions,
        "status": "OPEN",
    }


if __name__ == "__main__":
    mcp.run()