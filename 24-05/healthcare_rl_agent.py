import json
import os
import random
from datetime import datetime
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage


# ============================================================
# STEP 1: Load Environment and LLM
# ============================================================

load_dotenv()

DB_FILE = "healthcare_rl_db.json"

llm = ChatOpenAI(
    model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
    temperature=0.2
)


# ============================================================
# STEP 2: Define Agent Actions
# ============================================================

ACTIONS = [
    "send_sms",
    "send_whatsapp",
    "make_call",
    "send_email",
    "no_action"
]


# ============================================================
# STEP 3: RL Parameters
# ============================================================

ALPHA = 0.4      # how fast agent learns
GAMMA = 0.8      # future reward importance
EPSILON = 0.25   # exploration percentage


# ============================================================
# STEP 4: JSON DB Functions
# ============================================================

def load_db():
    with open(DB_FILE, "r") as file:
        return json.load(file)


def save_db(db):
    with open(DB_FILE, "w") as file:
        json.dump(db, file, indent=4)


# ============================================================
# STEP 5: Convert Patient Context into RL State
# ============================================================

def get_state(patient_case):
    """
    State represents the situation the agent is facing.

    Example:
    follow_up|high|previous_no_show|elderly|morning
    """

    return (
        f"{patient_case['appointment_type']}|"
        f"{patient_case['no_show_risk']}|"
        f"{patient_case['attendance_history']}|"
        f"{patient_case['patient_segment']}|"
        f"{patient_case['appointment_slot']}"
    )


# ============================================================
# STEP 6: Initialize Q-Table for New State
# ============================================================

def initialize_state(q_table, state):
    if state not in q_table:
        q_table[state] = {
            action: 0.0 for action in ACTIONS
        }


# ============================================================
# STEP 7: Agent Chooses Action
# Epsilon-greedy:
# - Explore sometimes
# - Exploit best action mostly
# ============================================================

def choose_action(q_table, state):
    initialize_state(q_table, state)

    if random.random() < EPSILON:
        return random.choice(ACTIONS), "exploration"

    best_action = max(q_table[state], key=q_table[state].get)
    return best_action, "exploitation"


# ============================================================
# STEP 8: Simulated Real-World Outcome
# This simulates whether patient attended after action
# ============================================================

def simulate_patient_outcome(patient_case, action):
    """
    In real industry setup, this outcome comes later from hospital system.
    For demo, we simulate attendance probability.
    """

    base_attendance_probability = 0.50

    if patient_case["no_show_risk"] == "low":
        base_attendance_probability += 0.25

    if patient_case["no_show_risk"] == "high":
        base_attendance_probability -= 0.20

    if patient_case["attendance_history"] == "previous_no_show":
        base_attendance_probability -= 0.15

    if patient_case["patient_segment"] == "elderly":
        if action == "make_call":
            base_attendance_probability += 0.30
        elif action in ["send_sms", "send_whatsapp"]:
            base_attendance_probability += 0.10

    if patient_case["patient_segment"] == "working_professional":
        if action in ["send_whatsapp", "send_sms"]:
            base_attendance_probability += 0.25
        elif action == "make_call":
            base_attendance_probability += 0.05

    if patient_case["patient_segment"] == "student":
        if action == "send_whatsapp":
            base_attendance_probability += 0.30
        elif action == "send_email":
            base_attendance_probability += 0.05

    if action == "no_action":
        base_attendance_probability -= 0.20

    base_attendance_probability = max(
        0.05,
        min(base_attendance_probability, 0.95)
    )

    attended = random.random() < base_attendance_probability

    return "attended" if attended else "missed"


# ============================================================
# STEP 9: Reward Function
# This is business outcome scoring
# ============================================================

def calculate_reward(patient_case, action, outcome):
    reward = 0

    # Positive outcome
    if outcome == "attended":
        reward += 50
    else:
        reward -= 50

    # Extra reward for saving high-risk appointment
    if patient_case["no_show_risk"] == "high" and outcome == "attended":
        reward += 30

    # Outreach cost penalty
    if action == "make_call":
        reward -= 10
    elif action == "send_whatsapp":
        reward -= 4
    elif action == "send_sms":
        reward -= 3
    elif action == "send_email":
        reward -= 2
    elif action == "no_action":
        reward -= 0

    # Important appointment type
    if patient_case["appointment_type"] == "critical_follow_up":
        if outcome == "attended":
            reward += 20
        else:
            reward -= 20

    return reward


# ============================================================
# STEP 10: Q-Learning Update
# ============================================================

def update_q_value(q_table, state, action, reward):
    old_value = q_table[state][action]
    best_future_value = max(q_table[state].values())

    new_value = old_value + ALPHA * (
        reward + GAMMA * best_future_value - old_value
    )

    q_table[state][action] = round(new_value, 3)


# ============================================================
# STEP 11: LLM Explanation Layer
# LLM does not do Q-learning.
# LLM explains the RL decision like an agentic assistant.
# ============================================================

def explain_with_llm(patient_case, state, action, mode, outcome, reward, q_values):
    messages = [
        SystemMessage(
            content="""
You are a healthcare operations AI agent.

You explain reinforcement learning decisions for appointment no-show reduction.

Important:
- Do not give medical advice.
- Focus only on scheduling operations and patient engagement.
- Explain in simple business language.
"""
        ),
        HumanMessage(
            content=f"""
Patient Appointment Case:
{json.dumps(patient_case, indent=2)}

RL State:
{state}

Selected Action:
{action}

Decision Mode:
{mode}

Observed Outcome:
{outcome}

Reward:
{reward}

Updated Q Values:
{json.dumps(q_values, indent=2)}

Explain this RL agent decision in this format:

Decision:
Why This Action:
Reward Meaning:
Learning Update:
What Agent May Do Next Time:
Business Governance Note:
"""
        )
    ]

    response = llm.invoke(messages)
    return response.content


# ============================================================
# STEP 12: Run One RL Episode
# ============================================================

def run_episode(patient_case):
    db = load_db()

    state = get_state(patient_case)

    initialize_state(db["q_table"], state)

    action, mode = choose_action(db["q_table"], state)

    outcome = simulate_patient_outcome(patient_case, action)

    reward = calculate_reward(
        patient_case=patient_case,
        action=action,
        outcome=outcome
    )

    update_q_value(
        q_table=db["q_table"],
        state=state,
        action=action,
        reward=reward
    )

    explanation = explain_with_llm(
        patient_case=patient_case,
        state=state,
        action=action,
        mode=mode,
        outcome=outcome,
        reward=reward,
        q_values=db["q_table"][state]
    )

    db["episode_history"].append({
        "timestamp": datetime.now().isoformat(),
        "patient_id": patient_case["patient_id"],
        "state": state,
        "action": action,
        "decision_mode": mode,
        "outcome": outcome,
        "reward": reward,
        "q_values_after_update": db["q_table"][state]
    })

    save_db(db)

    print("\n==============================")
    print("PATIENT CASE")
    print("==============================")
    print(json.dumps(patient_case, indent=2))

    print("\n==============================")
    print("RL STATE")
    print("==============================")
    print(state)

    print("\n==============================")
    print("ACTION SELECTED")
    print("==============================")
    print(action)

    print("\n==============================")
    print("OUTCOME")
    print("==============================")
    print(outcome)

    print("\n==============================")
    print("REWARD")
    print("==============================")
    print(reward)

    print("\n==============================")
    print("UPDATED Q VALUES")
    print("==============================")
    print(json.dumps(db["q_table"][state], indent=2))

    print("\n==============================")
    print("LLM AGENT EXPLANATION")
    print("==============================")
    print(explanation)


# ============================================================
# STEP 13: Test Multiple Episodes
# ============================================================

if __name__ == "__main__":

    patient_case = {
        "patient_id": "PAT-1001",
        "appointment_type": "critical_follow_up",
        "no_show_risk": "high",
        "attendance_history": "previous_no_show",
        "patient_segment": "elderly",
        "appointment_slot": "morning"
    }

    for episode in range(1, 8):
        print(f"\n\n######## EPISODE {episode} ########")
        run_episode(patient_case)