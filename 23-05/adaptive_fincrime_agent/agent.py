import json
import os
from datetime import datetime
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage


load_dotenv()

DB_FILE = "mock_db.json"

llm = ChatOpenAI(
    model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
    temperature=0.2
)


# --------------------------------------------------
# Load mock JSON DB
# --------------------------------------------------
def load_db():
    with open(DB_FILE, "r") as file:
        return json.load(file)


# --------------------------------------------------
# Save mock JSON DB
# --------------------------------------------------
def save_db(db):
    with open(DB_FILE, "w") as file:
        json.dump(db, file, indent=4)


# --------------------------------------------------
# Similarity logic for financial crime cases
# --------------------------------------------------
def find_similar_investigations(new_alert, memory):
    similar_cases = []

    for case in memory:
        score = 0
        match_reason = []

        if case["alert_type"] == new_alert["alert_type"]:
            score += 3
            match_reason.append("same alert type")

        if case["country_risk"] == new_alert["country_risk"]:
            score += 2
            match_reason.append("same country risk")

        if case["device_change"] == new_alert["device_change"]:
            score += 2
            match_reason.append("same device-change pattern")

        if case["new_beneficiary"] == new_alert["new_beneficiary"]:
            score += 2
            match_reason.append("same beneficiary pattern")

        if case["velocity_risk"] == new_alert["velocity_risk"]:
            score += 2
            match_reason.append("same velocity risk")

        amount_difference = abs(case["transaction_amount"] - new_alert["transaction_amount"])

        if amount_difference <= 50000:
            score += 1
            match_reason.append("similar transaction amount band")

        if score >= 6:
            similar_cases.append({
                "case_id": case["case_id"],
                "score": score,
                "analyst_disposition": case["analyst_disposition"],
                "final_action": case["final_action"],
                "match_reason": ", ".join(match_reason)
            })

    return sorted(similar_cases, key=lambda x: x["score"], reverse=True)


# --------------------------------------------------
# Build adaptive investigation memory
# --------------------------------------------------
def build_investigation_memory_context(similar_cases):
    if not similar_cases:
        return "No strong prior investigation pattern found."

    context = "Similar prior investigation outcomes:\n"

    for case in similar_cases:
        context += (
            f"- Case ID: {case['case_id']}, "
            f"Similarity Score: {case['score']}, "
            f"Disposition: {case['analyst_disposition']}, "
            f"Final Action: {case['final_action']}, "
            f"Match Reason: {case['match_reason']}\n"
        )

    return context


# --------------------------------------------------
# LLM decision using llm.invoke()
# --------------------------------------------------
def get_fincrime_recommendation(new_alert, memory_context):
    messages = [
        SystemMessage(
            content="""
You are a senior financial crime investigation AI agent.

You support banking fraud and AML analysts.

You must reason carefully and avoid overclaiming.
You do not make final legal decisions.
You recommend triage classification and next investigation steps.

Use adaptive memory from prior analyst dispositions when available.
"""
        ),
        HumanMessage(
            content=f"""
New Financial Crime Alert:
{json.dumps(new_alert, indent=2)}

Adaptive Investigation Memory:
{memory_context}

Task:
Recommend triage decision for the analyst.

Return exactly in this format:

Risk Classification:
Recommended Analyst Action:
Reason:
Learning Signal:
Confidence:
Controls / Caution:
"""
        )
    ]

    response = llm.invoke(messages)
    return response.content


# --------------------------------------------------
# Store analyst feedback
# --------------------------------------------------
def store_analyst_feedback(db, new_alert, recommendation, analyst_disposition, final_action):
    feedback_record = {
        "timestamp": datetime.now().isoformat(),
        "case_id": new_alert["case_id"],
        "alert_type": new_alert["alert_type"],
        "transaction_amount": new_alert["transaction_amount"],
        "country_risk": new_alert["country_risk"],
        "device_change": new_alert["device_change"],
        "new_beneficiary": new_alert["new_beneficiary"],
        "velocity_risk": new_alert["velocity_risk"],
        "agent_recommendation": recommendation,
        "analyst_disposition": analyst_disposition,
        "final_action": final_action
    }

    db["analyst_feedback"].append(feedback_record)

    # Only promote analyst-confirmed outcomes into reusable investigation memory
    if analyst_disposition in ["confirmed_suspicious", "false_positive"]:
        db["investigation_memory"].append({
            "case_id": new_alert["case_id"],
            "alert_type": new_alert["alert_type"],
            "transaction_amount": new_alert["transaction_amount"],
            "country_risk": new_alert["country_risk"],
            "device_change": new_alert["device_change"],
            "new_beneficiary": new_alert["new_beneficiary"],
            "velocity_risk": new_alert["velocity_risk"],
            "analyst_disposition": analyst_disposition,
            "final_action": final_action
        })

    save_db(db)


# --------------------------------------------------
# Main runner
# --------------------------------------------------
def run_fincrime_agent(new_alert, analyst_disposition=None, final_action=None):
    db = load_db()

    similar_cases = find_similar_investigations(
        new_alert,
        db["investigation_memory"]
    )

    memory_context = build_investigation_memory_context(similar_cases)

    recommendation = get_fincrime_recommendation(
        new_alert,
        memory_context
    )

    print("\n==============================")
    print("NEW FINANCIAL CRIME ALERT")
    print("==============================")
    print(json.dumps(new_alert, indent=2))

    print("\n==============================")
    print("SIMILAR INVESTIGATION MEMORY")
    print("==============================")
    print(json.dumps(similar_cases, indent=2))

    print("\n==============================")
    print("AGENT TRIAGE RECOMMENDATION")
    print("==============================")
    print(recommendation)

    if analyst_disposition and final_action:
        store_analyst_feedback(
            db=db,
            new_alert=new_alert,
            recommendation=recommendation,
            analyst_disposition=analyst_disposition,
            final_action=final_action
        )

        print("\nAnalyst feedback saved. Investigation memory updated.")


if __name__ == "__main__":

    test_alert = {
        "case_id": "FC-2001",
        "alert_type": "account_takeover",
        "transaction_amount": 210000,
        "country_risk": "high",
        "device_change": True,
        "new_beneficiary": True,
        "velocity_risk": "high",
        "customer_segment": "private_banking",
        "account_age_months": 48
    }

    run_fincrime_agent(
        new_alert=test_alert,
        analyst_disposition="confirmed_suspicious",
        final_action="Freeze account and escalate to fraud investigation team"
    )