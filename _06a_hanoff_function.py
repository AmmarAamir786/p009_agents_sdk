from typing import List
from dotenv import load_dotenv
from agents import Agent, OpenAIChatCompletionsModel, RunContextWrapper, Runner, function_tool, handoff
from openai import AsyncOpenAI
from pydantic import BaseModel

load_dotenv()

billing_agent = Agent(
    name="billing_agent",
    instructions="""You handle billing questions:
    - Invoice inquiries
    - Payment methods
    - Subscription changes

    If the user needs a refund or has a technical issue, say you cannot help with that."""
)

# Create handoff with customizations
billing_handoff = handoff(
    agent=billing_agent,
    tool_name_override="route_to_billing",
    tool_description_override="Transfer to billing specialist for payment and invoice issues"
)

triage_agent = Agent(
    name="triage_agent",
    instructions="""You are the first point of contact for customer support.

    Route users to the right specialist:
    - Billing questions (invoices, payments, subscriptions) -> billing_agent
    - Technical issues (bugs, features, integrations) -> technical_agent

    If unclear, ask clarifying questions before routing.""",
    handoffs=[billing_handoff]
)

result = Runner.run_sync(
    triage_agent, # starting agent which will be our main agent
    "My credit card was charged twice this month.",
)
print(result.final_output)