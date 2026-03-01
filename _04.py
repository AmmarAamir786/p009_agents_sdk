from typing import List
from dotenv import load_dotenv
from agents import Agent, OpenAIChatCompletionsModel, RunContextWrapper, Runner, function_tool
from openai import AsyncOpenAI
from pydantic import BaseModel

load_dotenv()

# create first specialized agent
research_agent = Agent(
    name="Researcher",
    instructions="""You are a research specialist.
    When given a topic, provide 3-5 key facts with sources.
    Be concise and factual."""
)

# create second specialized agent
writer_agent = Agent(
    name="Writer",
    instructions="""You are a content writer.
    When given facts, transform them into engaging prose.
    Use clear, accessible language."""
)

research_tool = research_agent.as_tool(
    tool_name="do_research",           # How the orchestrator calls this tool
    tool_description="Research a topic and return key facts",  # Helps orchestrator decide when to use it     # Transform the agent's output (covered next)
)

writer_tool = writer_agent.as_tool(
    tool_name="write_content",
    tool_description="Write engaging content based on provided facts"
)

manager = Agent(
    name="Content Manager",
    instructions="""You coordinate content creation.
    For any content request:
    1. Use do_research to gather facts on the topic
    2. Use write_content to transform facts into prose
    3. Present the final content to the user""",
    tools=[research_tool, writer_tool]
)




# output type for research agent - this allows us to get structured data back instead of just text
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


result = Runner.run_sync(
    research_agent, # starting agent which will be our main agent
    "Create a brief overview of renewable energy trends in 2025",
)
print(result.final_output)