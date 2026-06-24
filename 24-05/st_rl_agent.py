import json
import os
import random
from datetime import datetime
from dotenv import load_dotenv

import streamlit as st
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage


load_dotenv()

DB_FILE = "rl_policy_db.json"

ACTIONS = [
    "keep_running",
    "scale_down",
    "move_to_spot",
    "schedule_shutdown",
    "resize_instance"
]

ALPHA = 0.4
GAMMA = 0.8
EPSILON = 0.25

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


def get_state(workload):
    return (
        f"{workload['workload_type']}|"
        f"{workload['cpu_utilization_band']}|"
        f"{workload['business_criticality']}|"
        f"{workload['sla_risk']}|"
        f"{workload['usage_pattern']}"
    )


def initialize_state(q_table, state):
    if state not in q_table:
        q_table[state] = {action: 0.0 for action in ACTIONS}


def choose_action(q_table, state, epsilon):
    initialize_state(q_table, state)

    if random.random() < epsilon:
        return random.choice(ACTIONS), "exploration"

    best_action = max(q_table[state], key=q_table[state].get)
    return best_action, "exploitation"


def calculate_reward(workload, action):
    reward = 0

    if action == "scale_down":
        reward += 25
    elif action == "move_to_spot":
        reward += 35
    elif action == "schedule_shutdown":
        reward += 45
    elif action == "resize_instance":
        reward += 30
    elif action == "keep_running":
        reward += 5

    if workload["sla_risk"] == "high":
        if action in ["scale_down", "move_to_spot", "schedule_shutdown"]:
            reward -= 50
        elif action in ["keep_running", "resize_instance"]:
            reward += 20

    if workload["sla_risk"] == "low":
        if action in ["scale_down", "move_to_spot", "schedule_shutdown"]:
            reward += 20

    if workload["business_criticality"] == "critical":
        if action in ["move_to_spot", "schedule_shutdown"]:
            reward -= 40
        if action == "resize_instance":
            reward += 15

    if workload["usage_pattern"] == "night_idle":
        if action == "schedule_shutdown":
            reward += 40

    if workload["usage_pattern"] == "steady":
        if action == "keep_running":
            reward += 20

    if workload["cpu_utilization_band"] == "low":
        if action in ["scale_down", "resize_instance", "schedule_shutdown"]:
            reward += 20

    if workload["cpu_utilization_band"] == "high":
        if action in ["scale_down", "schedule_shutdown"]:
            reward -= 30
        if action == "resize_instance":
            reward += 25

    return reward


def update_q_value(q_table, state, action, reward, alpha, gamma):
    initialize_state(q_table, state)

    old_value = q_table[state][action]
    max_future_value = max(q_table[state].values())

    new_value = old_value + alpha * (
        reward + gamma * max_future_value - old_value
    )

    q_table[state][action] = round(new_value, 2)


def get_llm_explanation(workload, state, action, reward, q_values, decision_mode):
    messages = [
        SystemMessage(
            content="""
You are a senior cloud optimization agent.
Explain reinforcement-learning-based cloud optimization decisions.
Keep it executive-friendly and technically credible.
"""
        ),
        HumanMessage(
            content=f"""
Workload:
{json.dumps(workload, indent=2)}

RL State:
{state}

Selected Action:
{action}

Decision Mode:
{decision_mode}

Reward Received:
{reward}

Current Q Values:
{json.dumps(q_values, indent=2)}

Return exactly in this format:

Decision:
Reward Interpretation:
Learning Update:
Business Risk:
Governance Note:
"""
        )
    ]

    response = llm.invoke(messages)
    return response.content


def run_episode(workload, alpha, gamma, epsilon):
    db = load_db()

    state = get_state(workload)
    initialize_state(db["q_table"], state)

    action, decision_mode = choose_action(
        db["q_table"],
        state,
        epsilon
    )

    reward = calculate_reward(workload, action)

    update_q_value(
        db["q_table"],
        state,
        action,
        reward,
        alpha,
        gamma
    )

    explanation = get_llm_explanation(
        workload,
        state,
        action,
        reward,
        db["q_table"][state],
        decision_mode
    )

    history_record = {
        "timestamp": datetime.now().isoformat(),
        "workload_id": workload["workload_id"],
        "state": state,
        "action": action,
        "decision_mode": decision_mode,
        "reward": reward,
        "q_values_after_update": db["q_table"][state]
    }

    db["reward_history"].append(history_record)

    save_db(db)

    return {
        "state": state,
        "action": action,
        "decision_mode": decision_mode,
        "reward": reward,
        "q_values": db["q_table"][state],
        "explanation": explanation
    }


def reset_learning_db():
    empty_db = {
        "q_table": {},
        "reward_history": []
    }

    save_db(empty_db)


sample_workloads = {
    "Night Idle CRM API": {
        "workload_id": "APP-CRM-001",
        "workload_type": "api_service",
        "cpu_utilization_band": "low",
        "business_criticality": "medium",
        "sla_risk": "low",
        "usage_pattern": "night_idle",
        "monthly_cost": 18000
    },
    "Critical Payment Service": {
        "workload_id": "APP-PAY-001",
        "workload_type": "payment_service",
        "cpu_utilization_band": "high",
        "business_criticality": "critical",
        "sla_risk": "high",
        "usage_pattern": "steady",
        "monthly_cost": 65000
    },
    "Batch Analytics Job": {
        "workload_id": "APP-ANL-001",
        "workload_type": "batch_job",
        "cpu_utilization_band": "medium",
        "business_criticality": "low",
        "sla_risk": "low",
        "usage_pattern": "scheduled",
        "monthly_cost": 32000
    }
}


st.set_page_config(
    page_title="RL Cloud Optimization Agent",
    layout="wide"
)

st.title("Reinforcement Learning Agent")
st.caption("Industry use case: Adaptive Cloud Cost Optimization")

db = load_db()

c1, c2, c3, c4 = st.columns(4)

with c1:
    st.metric("Learned States", len(db["q_table"]))

with c2:
    st.metric("Episodes Run", len(db["reward_history"]))

with c3:
    st.metric("Exploration Rate", EPSILON)

with c4:
    st.metric("LLM Model", os.getenv("OPENAI_MODEL", "gpt-4o-mini"))

st.divider()

left, right = st.columns([1, 2])

with left:
    st.subheader("Workload Environment")

    scenario = st.selectbox(
        "Select workload scenario",
        list(sample_workloads.keys())
    )

    workload_template = sample_workloads[scenario]

    workload_id = st.text_input(
        "Workload ID",
        workload_template["workload_id"]
    )

    workload_type = st.selectbox(
        "Workload Type",
        ["api_service", "payment_service", "batch_job", "reporting_job"],
        index=["api_service", "payment_service", "batch_job", "reporting_job"].index(
            workload_template["workload_type"]
        )
    )

    cpu_utilization_band = st.selectbox(
        "CPU Utilization Band",
        ["low", "medium", "high"],
        index=["low", "medium", "high"].index(
            workload_template["cpu_utilization_band"]
        )
    )

    business_criticality = st.selectbox(
        "Business Criticality",
        ["low", "medium", "critical"],
        index=["low", "medium", "critical"].index(
            workload_template["business_criticality"]
        )
    )

    sla_risk = st.selectbox(
        "SLA Risk",
        ["low", "medium", "high"],
        index=["low", "medium", "high"].index(
            workload_template["sla_risk"]
        )
    )

    usage_pattern = st.selectbox(
        "Usage Pattern",
        ["night_idle", "steady", "scheduled"],
        index=["night_idle", "steady", "scheduled"].index(
            workload_template["usage_pattern"]
        )
    )

    monthly_cost = st.number_input(
        "Monthly Cost",
        min_value=1000,
        value=workload_template["monthly_cost"],
        step=1000
    )

    st.markdown("### RL Parameters")

    alpha = st.slider(
        "Learning Rate Alpha",
        min_value=0.1,
        max_value=1.0,
        value=ALPHA,
        step=0.1
    )

    gamma = st.slider(
        "Future Reward Gamma",
        min_value=0.0,
        max_value=1.0,
        value=GAMMA,
        step=0.1
    )

    epsilon = st.slider(
        "Exploration Rate Epsilon",
        min_value=0.0,
        max_value=1.0,
        value=EPSILON,
        step=0.05
    )

    workload = {
        "workload_id": workload_id,
        "workload_type": workload_type,
        "cpu_utilization_band": cpu_utilization_band,
        "business_criticality": business_criticality,
        "sla_risk": sla_risk,
        "usage_pattern": usage_pattern,
        "monthly_cost": monthly_cost
    }

    run_one = st.button("Run 1 Episode", type="primary")
    run_five = st.button("Run 5 Episodes")
    reset = st.button("Reset Learning Memory")


with right:
    st.subheader("Agent Learning Workspace")

    if reset:
        reset_learning_db()
        st.success("Learning memory reset. Refresh or run a new episode.")

    if run_one:
        result = run_episode(workload, alpha, gamma, epsilon)
        st.session_state["last_result"] = result

    if run_five:
        results = []

        for _ in range(5):
            result = run_episode(workload, alpha, gamma, epsilon)
            results.append(result)

        st.session_state["last_result"] = results[-1]
        st.session_state["batch_results"] = results

    if "last_result" in st.session_state:
        result = st.session_state["last_result"]

        st.markdown("### Current RL State")
        st.code(result["state"])

        m1, m2, m3 = st.columns(3)

        with m1:
            st.metric("Selected Action", result["action"])

        with m2:
            st.metric("Decision Mode", result["decision_mode"])

        with m3:
            st.metric("Reward", result["reward"])

        st.markdown("### Updated Q Values")
        q_table_display = [
            {"Action": action, "Q Value": value}
            for action, value in result["q_values"].items()
        ]
        st.dataframe(q_table_display, use_container_width=True)

        best_action = max(result["q_values"], key=result["q_values"].get)
        st.success(f"Current learned best action for this state: {best_action}")

        st.markdown("### LLM Explanation")
        st.info(result["explanation"])

    if "batch_results" in st.session_state:
        st.markdown("### Last 5 Episode Results")

        batch_display = [
            {
                "Episode": index + 1,
                "Action": item["action"],
                "Decision Mode": item["decision_mode"],
                "Reward": item["reward"]
            }
            for index, item in enumerate(st.session_state["batch_results"])
        ]

        st.dataframe(batch_display, use_container_width=True)


st.divider()

db = load_db()

st.subheader("Learning Memory")

tab1, tab2 = st.tabs(["Q Table", "Reward History"])

with tab1:
    st.json(db["q_table"])

with tab2:
    if db["reward_history"]:
        history_display = []

        for item in db["reward_history"]:
            history_display.append({
                "Timestamp": item["timestamp"],
                "Workload": item["workload_id"],
                "Action": item["action"],
                "Mode": item["decision_mode"],
                "Reward": item["reward"],
                "State": item["state"]
            })

        st.dataframe(history_display, use_container_width=True)
    else:
        st.warning("No reward history yet.")