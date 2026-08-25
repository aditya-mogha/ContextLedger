"""Tests for the LangGraph agent."""


class TestAgentState:
    def test_state_schema(self):
        from agent.state import AgentState
        state: AgentState = {
            "query": "test",
            "sub_steps": [],
            "retrieved_chunks": [],
            "draft_answer": "",
            "critique": "",
            "needs_revision": False,
            "revision_count": 0,
            "final_answer": "",
            "trace": [],
        }
        assert state["query"] == "test"


class TestNodes:
    def test_decompose_simple_query(self):
        from agent.nodes import _decompose_query
        result = _decompose_query("What is LoRA?")
        assert len(result) >= 1

    def test_decompose_comparison_query(self):
        from agent.nodes import _decompose_query
        result = _decompose_query("What is the difference between LoRA and QLoRA?")
        assert len(result) >= 2

    def test_decompose_multi_question(self):
        from agent.nodes import _decompose_query
        result = _decompose_query("What is LoRA? What is QLoRA?")
        assert len(result) >= 2


class TestGraph:
    def test_graph_compiles(self):
        from agent.graph import build_graph
        graph = build_graph()
        assert graph is not None
