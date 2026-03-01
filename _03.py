import datetime
import os
from dotenv import load_dotenv
from agents import Agent, OpenAIChatCompletionsModel, RunContextWrapper, Runner, function_tool
from openai import AsyncOpenAI
from pydantic import BaseModel

load_dotenv()

class TaskManagerContext(BaseModel):
    user_id: str | None = None
    current_project: str | None = None
    tasks_added: int = 0
    tasks: list[dict] = []

# Tools
@function_tool
def add_task(
    ctx: RunContextWrapper[TaskManagerContext],
    title: str,
    priority: int = 1
) -> str:
    """
    Add a new task to the task list.

    Args:
        title: The task description
        priority: Priority level 1-5 where 5 is highest

    Returns:
        Confirmation message with task ID
    """
    task_id = f"task_{len(ctx.context.tasks) + 1:03d}"
    task = {
        "id": task_id,
        "title": title,
        "priority": priority,
        "status": "pending",
        "created": datetime.datetime.now().isoformat(),
        "project": ctx.context.current_project
    }
    ctx.context.tasks.append(task)
    ctx.context.tasks_added += 1

    return f"Created {task_id}: '{title}' (priority {priority})"

@function_tool
def list_tasks(ctx: RunContextWrapper[TaskManagerContext]) -> str:
    """List all tasks for the current project."""
    project = ctx.context.current_project
    tasks = [t for t in ctx.context.tasks if t["project"] == project]

    if not tasks:
        return f"No tasks found for project '{project}'"

    lines = [f"Tasks for '{project}':"]
    for t in tasks:
        status = "[ ]" if t["status"] == "pending" else "[x]"
        lines.append(f"  {status} {t['id']}: {t['title']} (P{t['priority']})")

    return "\n".join(lines)

@function_tool
def complete_task(
    ctx: RunContextWrapper[TaskManagerContext],
    task_id: str
) -> str:
    """
    Mark a task as complete.

    Args:
        task_id: The ID of the task to complete (e.g., 'task_001')

    Returns:
        Confirmation message
    """
    for task in ctx.context.tasks:
        if task["id"] == task_id:
            task["status"] = "complete"
            return f"Completed task {task_id}: '{task['title']}'"

    return f"Task {task_id} not found"

# Agent
task_manager = Agent[TaskManagerContext](
    name="task_manager",
    instructions="""You are a task management assistant. Help users:
    - Add new tasks with priorities (1=low, 5=critical)
    - List their current tasks
    - Mark tasks as complete

    Always confirm actions and provide helpful summaries.""",
    tools=[add_task, list_tasks, complete_task]
)

# Run the agent
context = TaskManagerContext(
    user_id="developer_42",
    current_project="Digital FTE MVP"
)

result = Runner.run_sync(
    task_manager,
    "Add these tasks: 'Design agent architecture' (priority 4), 'Write function tools' (priority 3), 'Test with sample queries' (priority 2). Then show me the list.",
    context=context
)
print(result.final_output)