from typing import TypedDict, List
from langchain_openai import ChatOpenAI

# state graph, the shared memeory
class ResearchState(TypedDict):
    query: str
    research_plan: str
    gathered_info: List[str]
    analysis: str
    final_report: str
    iteration_count: int
    needs_more_research: bool
    conversation_history: List[str]

llm = ChatOpenAI(model="gpt-4o-mini")

# define the different types of agents

# planner agent plans the research
def planner_agent(state: ResearchState) -> ResearchState:
    current_history = state.get("conversation_history", [])

    prompt = f"Create a research plan for: {state['query']}"
    response = llm.invoke(prompt)
    plan = response.content

    new_history_entry = f"Planner: {plan[:50]}..."
    updated_history = current_history + [new_history_entry]

    # **state keeps the previous iterations
    return {
        **state,
        "research_plan": plan,
        "conversation_history": updated_history
    }