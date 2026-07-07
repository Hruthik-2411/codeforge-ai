# agents/supervisor.py

from datetime import datetime
from langgraph.graph import StateGraph, END

from schemas.pipeline_state import PipelineState
from agents.planner import PlannerAgent
from agents.requirement import RequirementAgent
from agents.architecture import ArchitectureAgent
from agents.database import DatabaseAgent
from agents.api_design import APIDesignAgent
from agents.reviewer import ReviewerAgent


def supervisor_node(state: PipelineState) -> dict:
    """First node — validates input, logs pipeline start."""
    print("\n" + "="*60)
    print("CODEFORGE AI PIPELINE STARTING")
    print("="*60)

    project_idea = state.get("project_idea", "").strip()
    if not project_idea:
        raise ValueError("project_idea is empty.")

    print(f"Project: {project_idea[:80]}{'...' if len(project_idea) > 80 else ''}")
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Agents: planner → requirement → architecture → database → api_design → reviewer")
    print("="*60 + "\n")

    return {
        "completed_agents": state.get("completed_agents") or [],
        "errors":           state.get("errors") or [],
        "agent_metrics":    state.get("agent_metrics") or [],
    }


def build_pipeline_graph():
    """Build and compile the complete LangGraph pipeline. Zero stubs."""

    # Instantiate all six agents
    planner     = PlannerAgent()
    requirement = RequirementAgent()
    architecture = ArchitectureAgent()
    database    = DatabaseAgent()
    api_design  = APIDesignAgent()
    reviewer    = ReviewerAgent()

    # Build graph
    graph = StateGraph(PipelineState)

    # Add all nodes
    graph.add_node("supervisor",   supervisor_node)
    graph.add_node("planner",      planner.run)
    graph.add_node("requirement",  requirement.run)
    graph.add_node("architecture", architecture.run)
    graph.add_node("database",     database.run)
    graph.add_node("api_design",   api_design.run)
    graph.add_node("reviewer",     reviewer.run)

    # Entry point
    graph.set_entry_point("supervisor")

    # Edges — sequential pipeline
    graph.add_edge("supervisor",   "planner")
    graph.add_edge("planner",      "requirement")
    graph.add_edge("requirement",  "architecture")
    graph.add_edge("architecture", "database")
    graph.add_edge("database",     "api_design")
    graph.add_edge("api_design",   "reviewer")
    graph.add_edge("reviewer",     END)

    compiled = graph.compile()

    print("Pipeline graph compiled. All 6 agents active — zero stubs.")
    print("Flow: supervisor → planner → requirement → architecture → database → api_design → reviewer → END\n")

    return compiled