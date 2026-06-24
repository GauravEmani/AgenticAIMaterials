import json
import os
from datetime import datetime
from dotenv import load_dotenv

import streamlit as st
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage


# --------------------------------------------------
# Setup
# --------------------------------------------------
load_dotenv()

DB_FILE = "mock_db.json"

llm = ChatOpenAI(
    model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
    temperature=0.2
)


# --------------------------------------------------
# DB functions
# --------------------------------------------------
def load_db():
    with open(DB_FILE, "r") as file:
        return json.load(file)


def save_db(db):
    with open(DB_FILE, "w") as file:
        json.dump(db, file, indent=4)


# --------------------------------------------------
# Similarity logic
# --------------------------------------------------
def find_similar_cases(new_case, historical_cases):
    similar = []

    for case in historical_cases:
        score = 0
        reasons = []

        if case["issue_type"] == new_case["issue_type"]:
            score += 3
            reasons.append("same issue type")

        if case["region"] == new_case["region"]:
            score += 2
            reasons.append("same region")

        if case["priority"] == new_case["priority"]:
            score += 2
            reasons.append("same priority")

        if case["customer_tier"] == new_case["customer_tier"]:
            score += 2
            reasons.append("same customer tier")

        if score >= 5:
            similar.append({
                "case_id": case["case_id"],
                "score": score,
                "resolution": case["resolution"],
                "outcome": case["outcome"],
                "match_reason": ", ".join(reasons)
            })

    return sorted(similar, key=lambda x: x["score"], reverse=True)


# --------------------------------------------------
# Memory context
# --------------------------------------------------
def build_memory_context(similar_cases):
    if not similar_cases:
        return "No strong historical pattern found."

    context = "Similar successful historical cases:\n"

    for case in similar_cases:
        context += (
            f"- Case ID: {case['case_id']}, "
            f"Score: {case['score']}, "
            f"Resolution: {case['resolution']}, "
            f"Outcome: {case['outcome']}, "
            f"Match Reason: {case['match_reason']}\n"
        )

    return context


# --------------------------------------------------
# LLM recommendation
# --------------------------------------------------
def get_agent_recommendation(new_case, memory_context):
    messages = [
        SystemMessage(
            content="""
You are a senior enterprise supply chain exception management agent.

You make adaptive operational decisions by combining:
1. Historical memory
2. Similar case learning
3. SLA risk
4. Customer priority
5. Business impact

Avoid generic answers. Give practical enterprise action.
"""
        ),
        HumanMessage(
            content=f"""
New Supply Chain Case:
{json.dumps(new_case, indent=2)}

Adaptive Memory:
{memory_context}

Task:
Recommend the best operational action.

Return exactly in this format:

Recommended Action:
Reason:
Learning Signal:
Risk:
Next Best Step:
"""
        )
    ]

    response = llm.invoke(messages)
    return response.content


# --------------------------------------------------
# Feedback learning
# --------------------------------------------------
def store_feedback(db, new_case, recommendation, actual_outcome, business_impact):
    feedback_record = {
        "timestamp": datetime.now().isoformat(),
        "case_id": new_case["case_id"],
        "issue_type": new_case["issue_type"],
        "region": new_case["region"],
        "priority": new_case["priority"],
        "customer_tier": new_case["customer_tier"],
        "agent_recommendation": recommendation,
        "actual_outcome": actual_outcome,
        "business_impact": business_impact
    }

    db["learning_feedback"].append(feedback_record)

    if actual_outcome == "successful":
        recommended_action = (
            recommendation
            .split("Recommended Action:")[-1]
            .split("Reason:")[0]
            .strip()
        )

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


# --------------------------------------------------
# Sample scenarios
# --------------------------------------------------
sample_cases = {
    "High Value Vendor Delay - Gold Customer": {
        "case_id": "CASE-3001",
        "issue_type": "vendor_delay",
        "region": "North",
        "priority": "high",
        "customer_tier": "gold",
        "order_value": 350000,
        "sla_breach_risk": "high",
        "days_to_sla_breach": 1
    },
    "Critical Inventory Shortage - Platinum Customer": {
        "case_id": "CASE-3002",
        "issue_type": "inventory_shortage",
        "region": "South",
        "priority": "high",
        "customer_tier": "platinum",
        "order_value": 750000,
        "sla_breach_risk": "critical",
        "days_to_sla_breach": 0
    },
    "Medium Delay - Silver Customer": {
        "case_id": "CASE-3003",
        "issue_type": "vendor_delay",
        "region": "West",
        "priority": "medium",
        "customer_tier": "silver",
        "order_value": 90000,
        "sla_breach_risk": "medium",
        "days_to_sla_breach": 4
    }
}


# --------------------------------------------------
# Streamlit UI
# --------------------------------------------------
st.set_page_config(
    page_title="Adaptive Supply Chain Agent",
    layout="wide"
)

st.title("Learning & Adaptation in Agents")
st.caption("Industry use case: Adaptive Supply Chain Exception Management")

db = load_db()

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Historical Cases", len(db["historical_cases"]))

with col2:
    st.metric("Learning Feedback Records", len(db["learning_feedback"]))

with col3:
    st.metric("LLM Model", os.getenv("OPENAI_MODEL", "gpt-4o-mini"))


st.divider()

left, right = st.columns([1, 2])

with left:
    st.subheader("Create New Exception Case")

    scenario = st.selectbox(
        "Select sample scenario",
        list(sample_cases.keys())
    )

    selected_case = sample_cases[scenario].copy()

    case_id = st.text_input("Case ID", selected_case["case_id"])
    issue_type = st.selectbox(
        "Issue Type",
        ["vendor_delay", "inventory_shortage", "transport_delay", "quality_hold"],
        index=["vendor_delay", "inventory_shortage", "transport_delay", "quality_hold"].index(
            selected_case["issue_type"]
        )
    )

    region = st.selectbox(
        "Region",
        ["North", "South", "East", "West"],
        index=["North", "South", "East", "West"].index(selected_case["region"])
    )

    priority = st.selectbox(
        "Priority",
        ["low", "medium", "high"],
        index=["low", "medium", "high"].index(selected_case["priority"])
    )

    customer_tier = st.selectbox(
        "Customer Tier",
        ["bronze", "silver", "gold", "platinum"],
        index=["bronze", "silver", "gold", "platinum"].index(selected_case["customer_tier"])
    )

    order_value = st.number_input(
        "Order Value",
        min_value=1000,
        value=selected_case["order_value"],
        step=10000
    )

    sla_breach_risk = st.selectbox(
        "SLA Breach Risk",
        ["low", "medium", "high", "critical"],
        index=["low", "medium", "high", "critical"].index(selected_case["sla_breach_risk"])
    )

    days_to_sla_breach = st.number_input(
        "Days to SLA Breach",
        min_value=0,
        value=selected_case["days_to_sla_breach"]
    )

    new_case = {
        "case_id": case_id,
        "issue_type": issue_type,
        "region": region,
        "priority": priority,
        "customer_tier": customer_tier,
        "order_value": order_value,
        "sla_breach_risk": sla_breach_risk,
        "days_to_sla_breach": days_to_sla_breach
    }

    run_button = st.button("Run Adaptive Agent", type="primary")


with right:
    st.subheader("Agent Decision Workspace")

    if run_button:
        similar_cases = find_similar_cases(
            new_case,
            db["historical_cases"]
        )

        memory_context = build_memory_context(similar_cases)

        with st.spinner("Agent is reasoning using adaptive memory..."):
            recommendation = get_agent_recommendation(
                new_case,
                memory_context
            )

        st.session_state["new_case"] = new_case
        st.session_state["similar_cases"] = similar_cases
        st.session_state["recommendation"] = recommendation

    if "recommendation" in st.session_state:
        st.markdown("### New Case")
        st.json(st.session_state["new_case"])

        st.markdown("### Similar Memory Retrieved")
        if st.session_state["similar_cases"]:
            st.dataframe(st.session_state["similar_cases"], use_container_width=True)
        else:
            st.warning("No strong similar historical case found. Agent used first-principle reasoning.")

        st.markdown("### Agent Recommendation")
        st.success(st.session_state["recommendation"])

        st.divider()

        st.markdown("### Human Feedback Loop")

        actual_outcome = st.selectbox(
            "Was the recommendation successful?",
            ["successful", "failed"]
        )

        business_impact = st.selectbox(
            "Business Impact",
            [
                "SLA protected",
                "Customer escalation avoided",
                "Partial recovery",
                "Revenue risk reduced",
                "No measurable impact"
            ]
        )

        if st.button("Save Feedback & Teach Agent"):
            db = load_db()

            store_feedback(
                db=db,
                new_case=st.session_state["new_case"],
                recommendation=st.session_state["recommendation"],
                actual_outcome=actual_outcome,
                business_impact=business_impact
            )

            st.success("Feedback saved. Agent memory has been updated.")


st.divider()

st.subheader("Current Adaptive Memory")

tab1, tab2 = st.tabs(["Historical Cases", "Learning Feedback"])

with tab1:
    st.dataframe(db["historical_cases"], use_container_width=True)

with tab2:
    st.dataframe(db["learning_feedback"], use_container_width=True)