"""LangGraph StateGraph assembly for the Planner-Executor-Critic agent."""

import logging
import sys

from langgraph.graph import END, START, StateGraph

from agent.nodes import critic, executor, planner
from agent.state import AgentState

logger = logging.getLogger(__name__)


def build_graph() -> StateGraph:
    """Assemble and compile the agent graph.
    
    Flow:
        START → planner → executor → critic → END (or → executor for revision)
    
    The critic has a conditional edge: if needs_revision is True and revision_count < 2,
    it loops back to executor. Otherwise, it proceeds to END.
    """
    graph = StateGraph(AgentState)
    
    graph.add_node("planner", planner)
    graph.add_node("executor", executor)
    graph.add_node("critic", critic)
    
    graph.add_edge(START, "planner")
    graph.add_edge("planner", "executor")
    graph.add_edge("executor", "critic")
    
    def should_revise(state: AgentState) -> str:
        if state.get("needs_revision", False):
            return "executor"
        return END
    
    graph.add_conditional_edges("critic", should_revise)
    
    return graph.compile()


# Compile the graph as a module-level singleton
agent_app = build_graph()


def run_agent(query: str) -> AgentState:
    """Run the full agent pipeline on a query.
    
    Returns the final AgentState with trace, answer, and all intermediate results.
    """
    initial_state: AgentState = {
        "query": query,
        "sub_steps": [],
        "retrieved_chunks": [],
        "draft_answer": "",
        "critique": "",
        "needs_revision": False,
        "revision_count": 0,
        "final_answer": "",
        "trace": [],
    }
    
    result = agent_app.invoke(initial_state)
    return result


def main():
    """CLI entry point for testing the agent."""
    logging.basicConfig(level=logging.INFO, format="%(name)s — %(message)s")
    
    query = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else (
        "What is the difference between LoRA and QLoRA?"
    )
    
    print(f"\n{'='*70}")
    print(f"Query: {query}")
    print(f"{'='*70}\n")
    
    result = run_agent(query)
    
    print("\n--- Execution Trace ---")
    for line in result.get("trace", []):
        print(f"  {line}")
    
    print("\n--- Final Answer ---")
    print(result.get("final_answer", "No answer produced."))
    
    print("\n--- Critique ---")
    print(result.get("critique", "No critique."))
    
    print("\n--- Stats ---")
    print(f"Sub-steps: {len(result.get('sub_steps', []))}")
    print(f"Chunks retrieved: {len(result.get('retrieved_chunks', []))}")
    print(f"Revisions: {result.get('revision_count', 0)}")


if __name__ == "__main__":
    main()
