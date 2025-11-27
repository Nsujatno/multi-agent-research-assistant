from typing import TypedDict, List
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END
from pydantic import BaseModel, Field
from dotenv import load_dotenv

load_dotenv()

# state graph, the shared memeory
class ResearchState(TypedDict):
    query: str
    research_plan: str
    gathered_info: List[str]
    analysis: str
    final_report: str
    iterations: int
    needs_more_research: bool
    conversation_history: List[str]

# class for structured output for the analyzer agent
class AnalysisResult(BaseModel):
    analysis: str = Field(description="The text analysis of the findings")
    needs_more_research: bool = Field(description="True if gaps exist, False if complete")

llm = ChatOpenAI(model="gpt-4o-mini")
analyzer_llm = llm.with_structured_output(AnalysisResult)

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

# researcher agent researches the prompt
def research_agent(state: ResearchState) -> ResearchState:
    current_info_list = state.get('gathered_info', [])
    current_history = state.get('conversation_history', [])

    prompt = f"Research this plan: {state['research_plan']}"
    response = llm.invoke(prompt)
    findings = response.content

    updated_info_list = current_info_list + [findings]
    updated_history = current_history + ["Researcher: Found data..."]

    return {
        **state,
        "gathered_info": updated_info_list,
        "conversation_history": updated_history
    }

# analyzer agent analyzes if the content is good enough
def analyzer_agent(state: ResearchState) -> ResearchState:
    current_history = state.get('conversation_history', [])
    all_info = "\n".join(state["gathered_info"])

    prompt = f"Analyze this info. Do we need more research? Info: {all_info}"
    response = analyzer_llm.invoke(prompt)
    analysis = response.analysis

    needs_more = response.needs_more_research
    current_iteration = state.get('iterations', 0)

    # limit to 2 loops
    if current_iteration >= 2:
        needs_more = False
    
    updated_history = current_history + [f"Analyzer: Checked iter {current_iteration}"]

    return {
        **state,
        "analysis": analysis,
        "needs_more_research": needs_more,
        "iterations": current_iteration + 1,
        "conversation_history": updated_history
    }

# agent to write the report
def report_writer_agent(state: ResearchState) -> ResearchState:
    current_history = state.get('conversation_history', [])
    research_data = "\n".join(state['gathered_info'])
    analysis_notes = state['analysis']

    prompt = f"""
    You are a technical writer. Write a comprehensive report based on the following:
    
    ORIGINAL QUERY: 
    {state['query']}
    
    RAW RESEARCH DATA: 
    {research_data}
    
    ANALYSIS NOTES:
    {analysis_notes}
    
    Instructions:
    - Use the RAW RESEARCH DATA as your primary source of facts.
    - Use the ANALYSIS NOTES only for context on what to emphasize.
    - Cite specific details from the research.
    """
    response = llm.invoke(prompt)
    report = response.content
    
    current_history = state.get('conversation_history', [])
    updated_history = current_history + ["Report Writer: Final report completed."]

    return {
        **state,
        "final_report": report,
        "conversation_history": updated_history
    }

# routing 

def should_continue_research(state: ResearchState) -> str:
    if state.get('needs_more_research', False):
        return "continue"
    return "complete"

# create actual graph
def create_graph():
    workflow = StateGraph(ResearchState)

    workflow.add_node("planner", planner_agent)
    workflow.add_node("researcher", research_agent)
    workflow.add_node("analyzer", analyzer_agent)
    workflow.add_node("report_writer", report_writer_agent)

    workflow.set_entry_point("planner")
    workflow.add_edge("planner", "researcher")
    workflow.add_edge("researcher", "analyzer")

    workflow.add_conditional_edges(
        "analyzer",
        should_continue_research,
        {
            "continue": "researcher",
            "complete": "report_writer"
        }
    )

    workflow.add_edge("report_writer", END)
    
    return workflow.compile()


if __name__ == "__main__":
    app = create_graph()
    
    initial_state = {
        "query": "What is LangGraph?"
    }
    
    result = app.invoke(initial_state)
    print("\nFinal Report:", result["final_report"])
    print("History Length:", len(result["conversation_history"]))
    print("Num of iterations:", result["iterations"])

    print(result)