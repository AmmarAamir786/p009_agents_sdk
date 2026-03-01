import os
from dotenv import load_dotenv
from agents import Agent, OpenAIChatCompletionsModel, Runner, function_tool
from openai import AsyncOpenAI

load_dotenv()

@function_tool
def add_task(title: str, priority: int = 1) -> str:
    """
    Add a new task to the task list.

    Args:
        title: The task description (required)
        priority: Priority level 1-5 where 5 is highest (optional, defaults to 1)

    Returns:
        Confirmation message with task ID
    """
    task_id = "task_" + str(hash(title))[:8]
    return f"Created task {task_id}: '{title}' with priority {priority}"

agent = Agent(
    name= "Assistant",
    instructions="You are a helpful assistant",
)

result = Runner.run_sync(
    agent, 
    "Who is the president of the United States in 2026?",
)

print(result.final_output)


