"""
Conversation State Model for OLIVIA V2

Uniform state shape across all workflows for deterministic orchestration.
"""

from typing import Annotated, Optional
from typing_extensions import TypedDict
from langgraph.graph.message import AnyMessage, add_messages


class ConversationState(TypedDict, total=False):
    """
    Uniform conversation state model for turn-based OLIVIA architecture.
    
    Key Principle: One graph invoke = One conversational turn
    
    Attributes:
        workflow_id: Identifier for the active workflow (e.g., "US_ABDOMEN_V1")
        current_node: Current question/node ID in the workflow
        resume_node: Node to return to after clarification
        slots: Collected answers from user (key-value pairs)
        messages: LangGraph message list (for agent communication)
        intent: User intent classification ("answer" or "clarification")
        awaiting_user: True when system is waiting for user input (CRITICAL for turn control)
        awaiting_continuation: True when waiting for user to confirm continuation after clarification
        workflow_started: True when workflow has been identified and started
        done: Whether the workflow is complete
        handoff: Whether human handoff has been triggered
        handoff_reason: Reason for handoff (if triggered)
        awaiting_oop_confirmation: True when waiting for user to confirm out-of-pocket expense
    """
    workflow_id: str
    current_node: Optional[str]
    resume_node: Optional[str]  # Where to return after clarification
    slots: dict  # Collected answers
    messages: Annotated[list[AnyMessage], add_messages]
    intent: Optional[str]  # "answer" or "clarification"
    awaiting_user: bool  # CRITICAL: Controls turn boundaries
    awaiting_continuation: bool  # Waiting for continuation confirmation after clarification
    workflow_started: bool  # True when workflow has been identified and started
    done: bool
    handoff: bool  # Renamed from handoff_triggered for clarity
    handoff_reason: Optional[str]
    awaiting_oop_confirmation: bool  # Waiting for user to confirm out-of-pocket expense
