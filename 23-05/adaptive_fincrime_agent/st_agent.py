import json
import os
from datetime import datetime
from dotenv import load_dotenv

import streamlit as st
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage


load_dotenv()

DB_FILE = "mock_db.json"

llm = ChatOpenAI(
    model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
    temperature=0.2
)


def load_db():
    with open(DB_FILE, "r") as file:
        return json.load(file)


def save_db(db):
    with open(DB_FILE, "w") as file:
        json.dump(db, file, indent=4)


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
            match_reason.append("similar amount band")

        if score >= 6:
            similar_cases.append({
                "case_id": case["case_id"],
                "score": score,
                "analyst_disposition": case["analyst_disposition"],
                "final_action": case["final_action"],
                "match_reason": ", ".join(match_reason)
            })

    return sorted(similar_cases, key=lambda x: x["score"], reverse=True)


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


def get_fincrime_recommendation(new_alert, memory_context):
    messages = [
        SystemMessage(
            content="""
You are a senior financial crime investigation AI agent.

You support banking fraud and AML analysts.

You recommend risk classification and next analyst action.
You do not make final legal decisions.
Use adaptive memory from prior analyst dispositions when available.
"""
        ),
        HumanMessage(
            content=f"""
New Financial Crime Alert:
{json.dumps(new_alert, indent=2)}

Adaptive Investigation Memory:
{memory_context}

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


sample_alerts = {
    "Account Takeover - High Risk": {
        "case_id": "FC-3001",
        "alert_type": "account_takeover",
        "transaction_amount": 230000,
        "country_risk": "high",
        "device_change": True,
        "new_beneficiary": True,
        "velocity_risk": "high",
        "customer_segment": "private_banking",
        "account_age_months": 60
    },
    "Cross Border Transfer - Likely False Positive": {
        "case_id": "FC-3002",
        "alert_type": "cross_border_transfer",
        "transaction_amount": 28000,
        "country_risk": "medium",
        "device_change": False,
        "new_beneficiary": False,
        "velocity_risk": "low",
        "customer_segment": "corporate",
        "account_age_months": 84
    },
    "New Beneficiary Spike - Needs Review": {
        "case_id": "FC-3003",
        "alert_type": "new_beneficiary_spike",
        "transaction_amount": 95000,
        "country_risk": "medium",
        "device_change": True,
        "new_beneficiary": True,
        "velocity_risk": "medium",
        "customer_segment": "retail",
        "account_age_months": 18
    }
}


st.set_page_config(
    page_title="Adaptive Financial Crime Agent",
    layout="wide"
)

st.title("Adaptive Financial Crime Investigation Agent")
st.caption("Learning & Adaptation in Agents — Banking / FinTech Use Case")

db = load_db()

c1, c2, c3 = st.columns(3)

with c1:
    st.metric("Investigation Memory", len(db["investigation_memory"]))

with c2:
    st.metric("Analyst Feedback Records", len(db["analyst_feedback"]))

with c3:
    st.metric("LLM Model", os.getenv("OPENAI_MODEL", "gpt-4o-mini"))

st.divider()

left, right = st.columns([1, 2])

with left:
    st.subheader("New Alert")

    scenario = st.selectbox(
        "Select sample alert",
        list(sample_alerts.keys())
    )

    selected_alert = sample_alerts[scenario].copy()

    case_id = st.text_input("Case ID", selected_alert["case_id"])

    alert_type = st.selectbox(
        "Alert Type",
        [
            "account_takeover",
            "cross_border_transfer",
            "new_beneficiary_spike",
            "merchant_anomaly",
            "mule_account_pattern"
        ],
        index=[
            "account_takeover",
            "cross_border_transfer",
            "new_beneficiary_spike",
            "merchant_anomaly",
            "mule_account_pattern"
        ].index(selected_alert["alert_type"])
    )

    transaction_amount = st.number_input(
        "Transaction Amount",
        min_value=1000,
        value=selected_alert["transaction_amount"],
        step=5000
    )

    country_risk = st.selectbox(
        "Country Risk",
        ["low", "medium", "high"],
        index=["low", "medium", "high"].index(selected_alert["country_risk"])
    )

    device_change = st.checkbox(
        "Device Change Detected",
        value=selected_alert["device_change"]
    )

    new_beneficiary = st.checkbox(
        "New Beneficiary",
        value=selected_alert["new_beneficiary"]
    )

    velocity_risk = st.selectbox(
        "Velocity Risk",
        ["low", "medium", "high"],
        index=["low", "medium", "high"].index(selected_alert["velocity_risk"])
    )

    customer_segment = st.selectbox(
        "Customer Segment",
        ["retail", "corporate", "private_banking"],
        index=["retail", "corporate", "private_banking"].index(selected_alert["customer_segment"])
    )

    account_age_months = st.number_input(
        "Account Age in Months",
        min_value=1,
        value=selected_alert["account_age_months"]
    )

    new_alert = {
        "case_id": case_id,
        "alert_type": alert_type,
        "transaction_amount": transaction_amount,
        "country_risk": country_risk,
        "device_change": device_change,
        "new_beneficiary": new_beneficiary,
        "velocity_risk": velocity_risk,
        "customer_segment": customer_segment,
        "account_age_months": account_age_months
    }

    run_button = st.button("Run Investigation Agent", type="primary")


with right:
    st.subheader("Investigation Workspace")

    if run_button:
        similar_cases = find_similar_investigations(
            new_alert,
            db["investigation_memory"]
        )

        memory_context = build_investigation_memory_context(similar_cases)

        with st.spinner("Agent is reviewing prior analyst decisions..."):
            recommendation = get_fincrime_recommendation(
                new_alert,
                memory_context
            )

        st.session_state["new_alert"] = new_alert
        st.session_state["similar_cases"] = similar_cases
        st.session_state["recommendation"] = recommendation

    if "recommendation" in st.session_state:
        st.markdown("### New Alert")
        st.json(st.session_state["new_alert"])

        st.markdown("### Similar Investigation Memory")
        if st.session_state["similar_cases"]:
            st.dataframe(st.session_state["similar_cases"], use_container_width=True)
        else:
            st.warning("No strong prior investigation pattern found.")

        st.markdown("### Agent Triage Recommendation")
        st.info(st.session_state["recommendation"])

        st.divider()

        st.markdown("### Analyst Feedback")

        analyst_disposition = st.selectbox(
            "Final Analyst Disposition",
            [
                "confirmed_suspicious",
                "false_positive",
                "needs_more_review"
            ]
        )

        final_action = st.text_area(
            "Final Action Taken",
            value="Freeze account and escalate to fraud investigation team"
        )

        if st.button("Save Analyst Feedback & Adapt Agent"):
            db = load_db()

            store_analyst_feedback(
                db=db,
                new_alert=st.session_state["new_alert"],
                recommendation=st.session_state["recommendation"],
                analyst_disposition=analyst_disposition,
                final_action=final_action
            )

            st.success("Analyst feedback saved. Agent memory updated.")


st.divider()

st.subheader("Adaptive Investigation Memory")

tab1, tab2 = st.tabs(["Investigation Memory", "Analyst Feedback"])

with tab1:
    st.dataframe(db["investigation_memory"], use_container_width=True)

with tab2:
    st.dataframe(db["analyst_feedback"], use_container_width=True)