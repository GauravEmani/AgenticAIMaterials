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
# LLM Setup
# ----------------------------------------------------
llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0
)

# ----------------------------------------------------
# Streamlit Page Config
# ----------------------------------------------------
st.set_page_config(
    page_title="AI Prompt Generator Lab",
    page_icon="✍️",
    layout="wide"
)

st.title("✍️ AI Prompt Generator Lab")
st.caption("Select or enter a task. AI will generate an optimized prompt and explain the technique.")

# ----------------------------------------------------
# Sample Tasks
# ----------------------------------------------------
sample_tasks = {
    "Data Migration Assessment": """
Create a prompt for an AI assistant that can assess migration complexity
from Oracle to Snowflake and recommend migration waves.
""",
    "AI Governance Review": """
Create a prompt for an AI assistant that reviews GenAI use cases
for privacy, hallucination risk, human approval, and compliance readiness.
""",
    "Customer Support Agent": """
Create a prompt for an AI support agent that can classify customer queries,
answer simple questions, identify escalation cases, and avoid policy hallucination.
""",
    "Source-to-Target Mapping": """
Create a prompt for an AI assistant that maps source database columns
to target model columns and identifies transformation logic.
""",
    "Executive Summary Generator": """
Create a prompt for an AI assistant that converts technical project updates
into crisp executive summaries with risks and decisions needed.
"""
}

# ----------------------------------------------------
# Prompt Builder
# ----------------------------------------------------
def build_meta_prompt(user_task, selected_style):
    return f"""
You are an expert prompt engineer.

Your job is to generate a production-ready prompt for the user task.

User Task:
{user_task}

Prompt Style Selected:
{selected_style}

Create the output in this structure:

1. Optimized Prompt
Write a complete reusable prompt that can be copied and used directly.

2. Technique Used
Explain which advanced prompt engineering techniques are used.

Choose from:
- Role + Goal + Guardrail Prompting
- Constraint-Based Prompting
- Chain of Thought Style
- Tree of Thought
- Prompt Chaining
- ReAct Prompting
- Self-Reflection
- Few-Shot Reasoning
- Meta-Prompting
- Adaptive Prompting

3. Why This Technique Fits
Explain why this technique is suitable for the task.

4. Prompt Breakdown
Break the generated prompt into:
- Role
- Goal
- Context
- Instructions
- Constraints
- Output Format
- Validation / Quality Check

5. How to Improve Further
Suggest 3 practical improvements for production use.

Important rules:
- Keep the optimized prompt practical and business-ready.
- Do not make it generic.
- Add clear output format.
- Add guardrails.
- Add validation checks.
- Avoid unnecessary theory.
"""


# ----------------------------------------------------
# LLM Call
# ----------------------------------------------------
def call_llm(prompt):
    response = llm.invoke(
        [
            SystemMessage(
                content="You are a senior prompt engineering expert. Be practical, structured, and precise."
            ),
            HumanMessage(content=prompt)
        ]
    )
    return response.content


# ----------------------------------------------------
# Sidebar
# ----------------------------------------------------
st.sidebar.header("⚙️ Configuration")

selected_task_name = st.sidebar.selectbox(
    "Select sample task",
    list(sample_tasks.keys())
)

selected_style = st.sidebar.selectbox(
    "Prompt style",
    [
        "Auto Select Best Technique",
        "Role + Goal + Guardrail Prompting",
        "Constraint-Based Prompting",
        "Chain of Thought Style",
        "Tree of Thought",
        "Prompt Chaining",
        "ReAct Prompting",
        "Self-Reflection",
        "Few-Shot Reasoning",
        "Adaptive Prompting"
    ]
)

task_mode = st.sidebar.radio(
    "Task input mode",
    [
        "Use selected sample task",
        "Use my custom task",
        "Combine sample + custom task"
    ]
)

st.sidebar.markdown("---")
st.sidebar.write("Model: gpt-4o-mini")
st.sidebar.write("Temperature: 0")

# ----------------------------------------------------
# Main Input
# ----------------------------------------------------
st.subheader("1. Selected Sample Task")

selected_sample_task = sample_tasks[selected_task_name]

st.text_area(
    "Sample task",
    value=selected_sample_task,
    height=140,
    disabled=True
)

st.subheader("2. Enter Custom Task")

custom_task = st.text_area(
    "Write your own task here",
    placeholder="Example: Create a prompt for an AI agent that reviews vendor contracts and identifies risk clauses.",
    height=150
)

# ----------------------------------------------------
# Decide Final Task
# ----------------------------------------------------
if task_mode == "Use selected sample task":
    final_user_task = selected_sample_task

elif task_mode == "Use my custom task":
    final_user_task = custom_task

else:
    final_user_task = f"""
Selected Sample Task:
{selected_sample_task}

Additional Custom Requirement:
{custom_task}
"""

# ----------------------------------------------------
# Preview Final Task
# ----------------------------------------------------
st.subheader("3. Final Task Sent to AI")

st.info("This is the final task that will be sent to the AI prompt generator.")

st.text_area(
    "Final task",
    value=final_user_task,
    height=180,
    disabled=True
)

# ----------------------------------------------------
# Buttons
# ----------------------------------------------------
col1, col2 = st.columns([1, 1])

with col1:
    generate_button = st.button("🚀 Generate Prompt", use_container_width=True)

with col2:
    reset_button = st.button("🔄 Reset App", use_container_width=True)

if reset_button:
    st.rerun()

# ----------------------------------------------------
# Run App
# ----------------------------------------------------
if generate_button:
    if not os.getenv("OPENAI_API_KEY"):
        st.error("OPENAI_API_KEY not found. Please add it in your .env file.")

    elif task_mode == "Use my custom task" and not custom_task.strip():
        st.warning("Please enter your custom task.")

    elif task_mode == "Combine sample + custom task" and not custom_task.strip():
        st.warning("Please enter additional custom requirement to combine with sample task.")

    else:
        meta_prompt = build_meta_prompt(final_user_task, selected_style)

        with st.spinner("Generating optimized prompt and technique explanation..."):
            try:
                output = call_llm(meta_prompt)

                st.markdown("## Generated Result")
                st.write(output)

                st.download_button(
                    label="⬇️ Download Result as TXT",
                    data=output,
                    file_name="generated_prompt_and_technique.txt",
                    mime="text/plain"
                )

            except Exception as e:
                st.error(f"Error: {e}")

# ----------------------------------------------------
# Footer
# ----------------------------------------------------
st.markdown("---")
st.markdown("""
### What This Demo Shows

This demo uses **Meta-Prompting**.

Instead of directly solving the business task, we ask AI to:

1. Understand the selected or entered task  
2. Select the right prompting technique  
3. Generate an optimized reusable prompt  
4. Explain why the technique fits  
5. Add guardrails and output format  

This is useful for creating reusable prompt templates for enterprise workflows.
""")