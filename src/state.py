"""
LangGraph state definitions.

AgentState      — for scenarios with full conversation history (1,2,5-10)
AgentStateMemory — for self-managed memory scenarios (3,4)
                   Uses plain list for messages (no add_messages reducer)
                   so each turn replaces rather than appends.
"""
from typing import Annotated, Dict, List, Optional
from typing_extensions import TypedDict
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    # Conversation history — add_messages reducer appends correctly
    messages: Annotated[List[BaseMessage], add_messages]

    # Planning
    plan: str
    current_step: str

    # Execution results
    code_output: str
    errors: str

    # Self-managed memory field (unused in history-based scenarios)
    agent_memory: str

    # Observability: per-step timing and output snapshots
    step_timings: Dict[str, float]   # "RoleName_timestamp" -> seconds
    step_outputs: Dict[str, str]     # "RoleName_timestamp" -> first 500 chars

    # Final evaluation
    predictions: Optional[List[float]]
    rmse: Optional[float]

    # Gemini token budget tracking
    tokens_used: int
    tokens_remaining: int

    # Loop guard
    iteration_count: int
    max_iterations: int


class AgentStateMemory(TypedDict):
    """
    Variant for self-managed memory scenarios (3 & 4).

    The messages field has NO reducer — LangGraph treats it as a plain
    last-write-wins field. Each agent node returns only the current turn's
    messages, discarding history. The model's <memory> block in agent_memory
    is the only cross-turn persistence.
    """
    messages: List[BaseMessage]   # plain list — no add_messages

    # The model's own distilled memory, updated each turn
    agent_memory: str

    # Planning
    plan: str
    current_step: str

    # Execution
    code_output: str
    errors: str

    # Observability
    step_timings: Dict[str, float]
    step_outputs: Dict[str, str]

    # Evaluation
    predictions: Optional[List[float]]
    rmse: Optional[float]

    # Loop guard
    iteration_count: int
    max_iterations: int
