from typing import List
from dotenv import load_dotenv
from agents import Agent, OpenAIChatCompletionsModel, RunContextWrapper, Runner, function_tool, handoff
from openai import AsyncOpenAI
from pydantic import BaseModel

load_dotenv()

def on_billing_handoff(ctx):
    """Called when user is transferred to billing."""
    print(f"[HANDOFF] transferred to billing")
    # In production: prefetch billing history, log to analytics

def on_technical_handoff(ctx):
    """Called when user is transferred to technical support."""
    print(f"[HANDOFF] transferred to technical support")
    # In production: prefetch recent support tickets, log to analytics

billing_agent = Agent(
    name="billing_agent",
    instructions="Handle billing inquiries."
)

technical_agent = Agent(
    name="technical_agent",
    instructions="Handle technical support."
)

triage_agent = Agent(
    name="triage_agent",
    instructions="""Route users appropriately:
    - Billing questions -> billing_agent
    - Technical issues -> technical_agent""",
    handoffs=[
        handoff(billing_agent, on_handoff=on_billing_handoff),
        handoff(technical_agent, on_handoff=on_technical_handoff)
    ]
)


result = Runner.run_sync(
    triage_agent,
    "I need help with an invoice discrepancy.",
)

print(result.final_output)