import os
from dotenv import load_dotenv
from agents import Agent, OpenAIChatCompletionsModel, Runner
from openai import AsyncOpenAI

load_dotenv()

gemini_api_key = os.getenv("GEMINI_API_KEY")

provider = AsyncOpenAI(
    api_key=gemini_api_key,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
)

gemini_model = OpenAIChatCompletionsModel(
    model="gemini-2.5-flash",
    openai_client=provider
)

agent = Agent(
    name= "Assistant",
    instructions="You are a helpful assistant",
    model=gemini_model
)

result = Runner.run_sync(
    agent, 
    "Hello! What can you help me with today?"
)

print(result.final_output)


