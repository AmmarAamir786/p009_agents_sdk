from typing import List
from dotenv import load_dotenv
from agents import Agent, OpenAIChatCompletionsModel, RunContextWrapper, Runner, function_tool
from openai import AsyncOpenAI
from pydantic import BaseModel

load_dotenv()

class ResearchFindings(BaseModel):
    topic: str
    facts: List[str]
    sources: List[str]
    confidence: float

# Research agent with structured output
research_agent = Agent(
    name="Researcher",
    instructions="""You are a research specialist.
    When given a topic, provide key facts with sources.
    Always include a confidence score (0-1) for your findings.""",
    output_type=ResearchFindings  # Structured output from this agent
)

async def extract_research(result):
    """Extract structured findings from research agent."""
    # result.final_output is already a ResearchFindings object
    # because we set output_type on the agent
    findings = result.final_output
    return f"TOPIC: {findings.topic}\nFACTS: {'; '.join(findings.facts)}\nCONFIDENCE: {findings.confidence}"

manager = Agent(
    name="Content Manager",
    instructions="""You coordinate content creation.
    The research tool returns structured findings with topic, facts, and confidence.
    Only proceed to writing if confidence > 0.7.""",
    tools=[
        research_agent.as_tool(
            tool_name="do_research",
            tool_description="Research a topic. Returns structured findings with confidence score.",
            custom_output_extractor=extract_research
        )
    ]
)


result = Runner.run_sync(
    manager, # starting agent which will be our main agent
    "Create a brief overview of renewable energy trends in 2025",
)
print(result.final_output)