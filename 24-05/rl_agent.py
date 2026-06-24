import json
import os
import random
from datetime import datetime
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage


load_dotenv()

DB_FILE = "rl_policy_db.json"

llm = ChatOpenAI(
    model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
    temperature=0.2
)


ACTIONS = [
    "keep_running",
    "scale_down",
    "move_to_spot",
    "schedule_shutdown",
    "resize_instance"
]


ALPHA = 0.4          # learning rate
GAMMA = 0.8          # future reward importance
EPSILON = 0.25       # exploration rate


def load_db():
    with open(DB_FILE, "r") as file:
        return json.load(file)


def save_db(db):
    with open(DB_FILE, "w") as file:
        json.dump(db, file, indent=4)


def get_state(workload):
    """
    Convert workload condition into a simple RL state.
    """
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


def choose_action(q_table, state):
    """
    Epsilon-greedy policy:
    - Sometimes explore random action
    - Usually exploit best known action
    """
    initialize_state(q_table, state)

    if random.random() < EPSILON:
        return random.choice(ACTIONS), "exploration"

    best_action = max(q_table[state], key=q_table[state].get)
    return best_action, "exploitation"


def calculate_reward(workload, action):
    """
    Simulated business reward function.
    Higher reward means better decision.
    """

    reward = 0

    # Cost saving reward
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

    # SLA protection / penalty
    if workload["sla_risk"] == "high":
        if action in ["scale_down", "move_to_spot", "schedule_shutdown"]:
            reward -= 50
        elif action in ["keep_running", "resize_instance"]:
            reward += 20

    if workload["sla_risk"] == "low":
        if action in ["scale_down", "move_to_spot", "schedule_shutdown"]:
            reward += 20

    # Business criticality penalty
    if workload["business_criticality"] == "critical":
        if action in ["move_to_spot", "schedule_shutdown"]:
            reward -= 40
        if action == "resize_instance":
            reward += 15

    # Usage pattern reward
    if workload["usage_pattern"] == "night_idle":
        if action == "schedule_shutdown":
            reward += 40

    if workload["usage_pattern"] == "steady":
        if action == "keep_running":
            reward += 20

    # CPU utilization rule
    if workload["cpu_utilization_band"] == "low":
        if action in ["scale_down", "resize_instance", "schedule_shutdown"]:
            reward += 20

    if workload["cpu_utilization_band"] == "high":
        if action in ["scale_down", "schedule_shutdown"]:
            reward -= 30
        if action == "resize_instance":
            reward += 25

    return reward


def update_q_value(q_table, state, action, reward):
    """
    Q-learning update:
    Q(s,a) = old + alpha * (reward + gamma * max_future - old)
    """

    initialize_state(q_table, state)

    old_value = q_table[state][action]
    max_future_value = max(q_table[state].values())

    new_value = old_value + ALPHA * (
        reward + GAMMA * max_future_value - old_value
    )

    q_table[state][action] = round(new_value, 2)


def get_llm_explanation(workload, state, action, reward, q_values, decision_mode):
    messages = [
        SystemMessage(
            content="""
You are a senior cloud optimization agent.

You explain reinforcement-learning-based infrastructure decisions.
Keep the explanation executive-friendly but technically credible.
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

Explain:
1. Why this action was selected
2. What reward signal means
3. How the agent will adapt next time
4. Business risk
5. Governance control needed

Return in this format:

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


def run_rl_agent(workload):
    db = load_db()

    state = get_state(workload)
    initialize_state(db["q_table"], state)

    action, decision_mode = choose_action(db["q_table"], state)

    reward = calculate_reward(workload, action)

    update_q_value(
        q_table=db["q_table"],
        state=state,
        action=action,
        reward=reward
    )

    explanation = get_llm_explanation(
        workload=workload,
        state=state,
        action=action,
        reward=reward,
        q_values=db["q_table"][state],
        decision_mode=decision_mode
    )

    db["reward_history"].append({
        "timestamp": datetime.now().isoformat(),
        "workload_id": workload["workload_id"],
        "state": state,
        "action": action,
        "decision_mode": decision_mode,
        "reward": reward,
        "q_values_after_update": db["q_table"][state]
    })

    save_db(db)

    print("\n==============================")
    print("WORKLOAD")
    print("==============================")
    print(json.dumps(workload, indent=2))

    print("\n==============================")
    print("RL STATE")
    print("==============================")
    print(state)

    print("\n==============================")
    print("ACTION SELECTED")
    print("==============================")
    print(action)

    print("\n==============================")
    print("REWARD")
    print("==============================")
    print(reward)

    print("\n==============================")
    print("UPDATED Q VALUES")
    print("==============================")
    print(json.dumps(db["q_table"][state], indent=2))

    print("\n==============================")
    print("LLM EXPLANATION")
    print("==============================")
    print(explanation)


if __name__ == "__main__":

    workload = {
        "workload_id": "APP-CRM-001",
        "workload_type": "api_service",
        "cpu_utilization_band": "low",
        "business_criticality": "medium",
        "sla_risk": "low",
        "usage_pattern": "night_idle",
        "monthly_cost": 18000
    }

    for episode in range(1, 8):
        print(f"\n\n######## EPISODE {episode} ########")
        run_rl_agent(workload)