import json
import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

load_dotenv()

llm = ChatOpenAI(
    model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
    temperature=0.2
)

DB_FILE = "mock_db.json"


def load_db():
    with open(DB_FILE, "r") as file:
        return json.load(file)


def save_db(db):
    with open(DB_FILE, "w") as file:
        json.dump(db, file, indent=4)


def find_similar_cases(new_case, historical_cases):
    similar = []

    for case in historical_cases:
        score = 0

        if case["issue_type"] == new_case["issue_type"]:
            score += 3
        if case["region"] == new_case["region"]:
            score += 2
        if case["priority"] == new_case["priority"]:
            score += 2
        if case["customer_tier"] == new_case["customer_tier"]:
            score += 2

        if score >= 5:
            similar.append({
                "case_id": case["case_id"],
                "score": score,
                "resolution": case["resolution"],
                "outcome": case["outcome"]
            })

    return sorted(similar, key=lambda x: x["score"], reverse=True)


def build_memory_context(similar_cases):
    if not similar_cases:
        return "No strong historical pattern found."

    context = "Similar successful historical cases:\n"

    for case in similar_cases:
        context += (
            f"- Case ID: {case['case_id']}, "
            f"Score: {case['score']}, "
            f"Resolution: {case['resolution']}, "
            f"Outcome: {case['outcome']}\n"
        )

    return context


def get_agent_recommendation(new_case, memory_context):
    messages = [
        SystemMessage(
            content="""
You are a senior enterprise supply chain AI agent.
You specialize in adaptive decision-making using operational memory.
"""
        ),
        HumanMessage(
            content=f"""
New Supply Chain Exception:
{json.dumps(new_case, indent=2)}

Adaptive Memory:
{memory_context}

Task:
Recommend the best operational action.

Rules:
1. Use similar successful historical cases if available.
2. If no strong memory exists, reason from business policy.
3. Keep recommendation practical and enterprise-ready.
4. Return answer in the exact format below:

Recommended Action:
Reason:
Learning Signal:
Risk:
"""
        )
    ]

    response = llm.invoke(messages)
    return response.content


def store_feedback(db, new_case, recommendation, actual_outcome):
    feedback_record = {
        "case_id": new_case["case_id"],
        "issue_type": new_case["issue_type"],
        "region": new_case["region"],
        "priority": new_case["priority"],
        "customer_tier": new_case["customer_tier"],
        "agent_recommendation": recommendation,
        "actual_outcome": actual_outcome
    }

    db["learning_feedback"].append(feedback_record)

    if actual_outcome.lower() == "successful":
        recommended_action = recommendation.split("Recommended Action:")[-1].split("Reason:")[0].strip()

        db["historical_cases"].append({
            "case_id": new_case["case_id"],
            "issue_type": new_case["issue_type"],
            "region": new_case["region"],
            "priority": new_case["priority"],
            "customer_tier": new_case["customer_tier"],
            "resolution": recommended_action,
            "outcome": actual_outcome
        })

    save_db(db)


def run_agent(new_case, actual_outcome=None):
    db = load_db()

    similar_cases = find_similar_cases(
        new_case,
        db["historical_cases"]
    )

    memory_context = build_memory_context(similar_cases)

    recommendation = get_agent_recommendation(
        new_case,
        memory_context
    )

    print("\n==============================")
    print("NEW CASE")
    print("==============================")
    print(json.dumps(new_case, indent=2))

    print("\n==============================")
    print("SIMILAR CASES FOUND")
    print("==============================")
    print(json.dumps(similar_cases, indent=2))

    print("\n==============================")
    print("AGENT RECOMMENDATION")
    print("==============================")
    print(recommendation)

    if actual_outcome:
        store_feedback(db, new_case, recommendation, actual_outcome)
        print("\n✅ Learning feedback saved into mock_db.json")


if __name__ == "__main__":

    test_case_1 = {
        "case_id": "CASE-2001",
        "issue_type": "vendor_delay",
        "region": "North",
        "priority": "high",
        "customer_tier": "gold",
        "order_value": 250000,
        "sla_breach_risk": "high"
    }

    run_agent(test_case_1, actual_outcome="successful")

    test_case_2 = {
        "case_id": "CASE-2002",
        "issue_type": "inventory_shortage",
        "region": "South",
        "priority": "high",
        "customer_tier": "platinum",
        "order_value": 500000,
        "sla_breach_risk": "critical"
    }

    run_agent(test_case_2, actual_outcome="successful")