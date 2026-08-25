"""Agent state schema for the Planner-Executor-Critic graph."""

from typing import TypedDict


class AgentState(TypedDict):
    """State passed between LangGraph nodes."""
    query: str                     # Original user query
    sub_steps: list[str]           # Planner's decomposed steps  
    retrieved_chunks: list[dict]   # RAG retrieval results
    draft_answer: str              # Executor's generated answer
    critique: str                  # Critic's assessment
    needs_revision: bool           # Whether to loop back to executor
    revision_count: int            # Track revisions (max 1)
    final_answer: str              # Final response
    trace: list[str]               # Execution trace for observability
