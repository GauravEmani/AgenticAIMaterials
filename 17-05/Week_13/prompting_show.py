import os
import streamlit as st
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

# ----------------------------------------------------
# Load environment variables
# ----------------------------------------------------
load_dotenv()

# ----------------------------------------------------
# LLM Setup - Your Style
# ----------------------------------------------------
llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0
)

# ----------------------------------------------------
# Streamlit Page Config
# ----------------------------------------------------
st.set_page_config(
    page_title="Advanced Prompt Engineering Lab",
    page_icon="🧠",
    layout="wide"
)

st.title("🧠 Advanced Prompt Engineering Lab")
st.caption("Compare advanced prompting techniques on the same business problem.")

# ----------------------------------------------------
# Sample Business Scenarios
# ----------------------------------------------------
sample_scenarios = {
    "Data Migration Strategy": """
A bank wants to migrate 800 legacy Oracle tables and 120 ETL jobs to Snowflake.
There are unknown dependencies, duplicate pipelines, compliance-sensitive customer data,
and a target timeline of 6 months.
""",
    "Customer Support Automation": """
An insurance company receives 1 million customer queries per month.
80% are simple policy questions, 15% need document lookup, and 5% need human escalation.
Design an AI support assistant strategy.
""",
    "AI Governance": """
A company is deploying GenAI across HR, Finance, and Customer Service.
They need controls for hallucination, data privacy, model monitoring, and human approval.
Create an AI governance approach.
""",
    "Enterprise Agentic AI": """
A retail company wants to build an agentic AI system for demand forecasting,
inventory alerts, supplier follow-up, and automated reporting.
Design the agent workflow.
"""
}

# ----------------------------------------------------
# Prompt Technique Templates
# ----------------------------------------------------
def build_prompt(technique, user_problem):
    if technique == "Adaptive Prompting":
        return f"""
You are an enterprise AI advisor.

Use adaptive prompting behavior:
- If the problem is simple, answer directly.
- If the problem is complex, structure the answer.
- If information is missing, state assumptions clearly.
- If risk exists, highlight risk and mitigation.
- If action is needed, suggest next steps.

Business Problem:
{user_problem}

Output:
1. Problem Understanding
2. Recommended Approach
3. Risks
4. Next Steps
"""

    elif technique == "Chain of Thought Style":
        return f"""
You are a senior enterprise strategy assistant.

Analyze the problem using structured reasoning.
Do not expose unnecessary internal reasoning.
Show only concise business reasoning.

Business Problem:
{user_problem}

Output:
1. Key Context
2. Step-by-Step Analysis
3. Final Recommendation
4. Assumptions
5. Confidence Score
"""

    elif technique == "Tree of Thought":
        return f"""
You are an enterprise architecture decision advisor.

Explore multiple solution paths before recommending one.

Business Problem:
{user_problem}

Evaluate 3 possible approaches:
1. Conservative approach
2. Balanced approach
3. Transformational approach

For each approach, compare:
- Business value
- Cost
- Risk
- Speed
- Scalability

Then recommend the best option.

Output:
1. Option Comparison
2. Recommended Option
3. Why This Option
4. Risks
5. Execution Roadmap
"""

    elif technique == "ReAct Prompting":
        return f"""
You are an agentic AI planning assistant.

Use Reason + Act style.
For this demo, do not call real tools.
Instead, clearly identify where tools would be used.

Business Problem:
{user_problem}

Output:
1. User Goal
2. Reasoning Summary
3. Required Tools or Systems
4. Action Flow
5. Final Recommendation

Example tool categories:
- Database lookup
- Document search
- API call
- Validation engine
- Human approval workflow
"""

    elif technique == "Prompt Chaining":
        return f"""
You are a workflow design assistant.

Break the problem into multiple prompt-chain stages.

Business Problem:
{user_problem}

Design a prompt chain with:
1. Input understanding
2. Data extraction
3. Classification
4. Risk analysis
5. Recommendation generation
6. Validation
7. Final report generation

Output:
- Chain Stage
- Purpose
- Input
- Output
- Validation Check
"""

    elif technique == "Self-Reflection":
        return f"""
You are a quality-focused AI advisor.

First create a recommendation.
Then review it for gaps, risks, and missing assumptions.
Then provide an improved final version.

Business Problem:
{user_problem}

Output:
1. Initial Recommendation
2. Self-Review
3. Improved Final Recommendation
4. Remaining Open Questions
"""

    elif technique == "Constraint-Based Prompting":
        return f"""
You are a governed enterprise AI assistant.

Follow these constraints:
1. Do not assume missing facts.
2. Clearly mark unknown information.
3. Do not overpromise business outcomes.
4. Highlight compliance, privacy, and operational risks.
5. Provide only practical and auditable recommendations.

Business Problem:
{user_problem}

Output:
1. Safe Recommendation
2. Known Facts
3. Unknowns
4. Risk Controls
5. Human Review Needed
"""

    elif technique == "Meta-Prompting":
        return f"""
You are a prompt engineering expert.

Create an optimized reusable prompt for solving the business problem below.

Business Problem:
{user_problem}

Output:
1. Optimized Prompt
2. Prompt Structure Explanation
3. Where This Prompt Can Be Used
4. Expected Output Format
5. Guardrails to Add
"""

    else:
        return user_problem


# ----------------------------------------------------
# LLM Call Using LangChain
# ----------------------------------------------------
def call_llm(prompt):
    response = llm.invoke(
        [
            SystemMessage(
                content="You are a precise enterprise AI assistant. Respond clearly and professionally."
            ),
            HumanMessage(content=prompt)
        ]
    )

    return response.content


# ----------------------------------------------------
# Sidebar
# ----------------------------------------------------
st.sidebar.header("⚙️ Configuration")

selected_scenario = st.sidebar.selectbox(
    "Choose sample business scenario",
    list(sample_scenarios.keys())
)

techniques = [
    "Adaptive Prompting",
    "Chain of Thought Style",
    "Tree of Thought",
    "ReAct Prompting",
    "Prompt Chaining",
    "Self-Reflection",
    "Constraint-Based Prompting",
    "Meta-Prompting"
]

selected_techniques = st.sidebar.multiselect(
    "Select prompting techniques to compare",
    techniques,
    default=["Chain of Thought Style", "Tree of Thought", "Prompt Chaining"]
)

st.sidebar.markdown("---")
st.sidebar.write("Model: gpt-4o-mini")
st.sidebar.write("Temperature: 0")

# ----------------------------------------------------
# Main Input
# ----------------------------------------------------
st.subheader("Business Problem")

user_problem = st.text_area(
    "Edit or write your own business problem",
    value=sample_scenarios[selected_scenario],
    height=180
)

col1, col2 = st.columns([1, 1])

with col1:
    run_button = st.button("🚀 Run Prompt Comparison", use_container_width=True)

with col2:
    show_prompts = st.checkbox("Show generated prompts", value=False)

# ----------------------------------------------------
# Run App
# ----------------------------------------------------
if run_button:
    if not os.getenv("OPENAI_API_KEY"):
        st.error("OPENAI_API_KEY not found. Please add it in your .env file.")
    elif not selected_techniques:
        st.warning("Please select at least one prompting technique.")
    else:
        st.markdown("## Results")

        for technique in selected_techniques:
            with st.expander(f"🔹 {technique}", expanded=True):
                prompt = build_prompt(technique, user_problem)

                if show_prompts:
                    st.markdown("### Generated Prompt")
                    st.code(prompt, language="text")

                with st.spinner(f"Running {technique}..."):
                    try:
                        output = call_llm(prompt)
                        st.markdown("### AI Output")
                        st.write(output)
                    except Exception as e:
                        st.error(f"Error while running {technique}: {e}")

# ----------------------------------------------------
# Footer
# ----------------------------------------------------
st.markdown("---")
st.markdown("""
### How to Use This Demo

Use the same business problem and compare how each prompting technique changes the output.

- **Adaptive Prompting**: Best when user queries vary.
- **Chain of Thought Style**: Best for structured reasoning.
- **Tree of Thought**: Best for comparing options.
- **ReAct Prompting**: Best for agentic workflows and tool usage.
- **Prompt Chaining**: Best for multi-step enterprise processes.
- **Self-Reflection**: Best for quality improvement.
- **Constraint-Based Prompting**: Best for governance and risk control.
- **Meta-Prompting**: Best for creating reusable prompts.
""")