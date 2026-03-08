import asyncio
from typing import List
from dotenv import load_dotenv
from agents import Agent, HandoffInputData, OpenAIChatCompletionsModel, RunContextWrapper, Runner, TResponseInputItem, function_tool, handoff, trace
from openai import AsyncOpenAI
from pydantic import BaseModel

load_dotenv()

class ProblemEscalation(BaseModel):
    problem: str  # brief description, e.g. "chest pain"
    details: str | None = None  # optional extra context (duration, severity, etc.)

# Cardiologist agent who will handle heart-related problems
cardiologist_agent = Agent(
    name="Cardiologist",
    handoff_description="Handles cardiac and heart-related patient issues",
    instructions=(
        "You are a cardiologist. You will receive a structured problem description "
        "your job is to handle the patient's issue."
    ),
)

# on_handoff receives the validated ProblemEscalation object
def on_cardiologist_handoff(ctx: RunContextWrapper[None], input: ProblemEscalation):
    print("Handoff to Cardiologist")
    print("Problem:", input)

# Receptionist agent that routes heart problems to the cardiologist
receptionist_agent = Agent(
    name="Receptionist",
    instructions=(
        "You answer general patient questions. If the patient's issue is heart-related "
        "(e.g., chest pain, palpitations, shortness of breath), escalate to the Cardiologist "
        "by producing the required JSON for the handoff."
    ),
    handoffs=[
        handoff(
            agent=cardiologist_agent,
            input_type=ProblemEscalation,
            on_handoff=on_cardiologist_handoff,
        )
    ],
)

async def main():
    
    with trace("receptionist workflow"):
        convo: list[TResponseInputItem] = []

        print("You are now chatting with an assistant agent. Type 'exit' to end the conversation.")
    
        while True:
            user_input = input("Your Message: ") # "I have chest pain and shortness of breath"

            if user_input == "exit":
                print("Goodbye!")
                break

            convo.append({"content": user_input, "role": "user"}) #
            
            result = await Runner.run(
                receptionist_agent,
                input=convo,
            )

            print(f"Agent Response: {result.final_output}")

            convo = result.to_input_list() # Override the whole convo history ["hi" , "hello"]
            
            # print(convo) ["hi", "hello"]

if __name__ == "__main__":
    asyncio.run(main())