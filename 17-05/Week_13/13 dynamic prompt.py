# -----------------------------------------------------------
# Dynamic Ticket Analysis System
# Demonstrates how to apply dynamic prompt construction for ticket routing
# using an LLM via OpenAI API.
# -----------------------------------------------------------

# Initialize client
from openai import OpenAI
from dotenv import load_dotenv
import os

# Load environment variables
load_dotenv()

# Configure OpenAI client from environment
client = OpenAI(
    api_key=os.environ.get("OPENAI_API_KEY"),  # Fixed variable name
    base_url=os.getenv("OPENAI_API_BASE") if os.getenv("OPENAI_API_BASE") else None
)

# Define a dynamic routing ruleset
ROUTING_RULES = """
1️⃣ If CUSTOMER_TIER = "Enterprise" AND SENTIMENT_SCORE < 0.3:
    Priority = "URGENT"
    Route to = "Senior Support"
    SLA_TARGET = "1 hour"
    ESCALATION_CRITERIA = "If not acknowledged in 30 minutes"

2️⃣ If PRODUCT_AREA = "Billing" AND EXTRACTED_KEYWORDS contain any of ["refund", "charge", "payment"]:
    Route to = "Billing Team"
    SLA_TARGET = "4 hours"
    TEMPLATE_ID = "Billing_Issue_Response"

3️⃣ If EXTRACTED_KEYWORDS contain any of ["bug", "error", "broken"] AND CUSTOMER_TIER = "Premium":
    Priority = "HIGH"
    Route to = "Technical Team"
    SLA_TARGET = "2 hours"
    TEMPLATE_ID = "Tech_Error_Response"

4️⃣ Default rule:
    Priority = "MEDIUM"
    Route to = "General Support"
    SLA_TARGET = "6 hours"
    TEMPLATE_ID = "Generic_Response"
"""

# Example input values — you can replace these dynamically
ticket_input = {
    "CUSTOMER_TIER": "Enterprise",
    "PRODUCT_AREA": "Billing",
    "SENTIMENT_SCORE": 0.25,
    "EXTRACTED_KEYWORDS": ["refund", "delay"]
}

# Build the dynamic prompt
prompt = f"""
You are an AI assistant for a Customer Support Ticket Analysis System.
Your task is to analyze the ticket details and determine routing priority,
SLA, escalation, and response template based on the rules.

[INPUTS]
Customer Tier: {ticket_input['CUSTOMER_TIER']}
Product Area: {ticket_input['PRODUCT_AREA']}
Sentiment Score: {ticket_input['SENTIMENT_SCORE']}
Extracted Keywords: {ticket_input['EXTRACTED_KEYWORDS']}

[ROUTING RULES]
{ROUTING_RULES}

[OUTPUT FORMAT]
Priority: <CALCULATED_PRIORITY>
Route to: <ASSIGNED_TEAM>
Suggested response time: <SLA_TARGET>
Initial response template: <TEMPLATE_ID>
Escalation trigger: <ESCALATION_CRITERIA>

Now output only the structured result, no explanation.
"""

# Call the model
response = client.chat.completions.create(
    model="gpt-4o-mini",  # adjust as needed
    messages=[
        {"role": "system", "content": "You are a reasoning-based ticket routing assistant."},
        {"role": "user", "content": prompt}
    ],
    temperature=0.1
)

# Extract and print the result
result = response.choices[0].message.content.strip()
print("\nAI Output:\n")
print(result)