"""
LangSmith Integration for OLIVIA V2

Provides comprehensive monitoring, tracing, and evaluation capabilities
for the OLIVIA V2 radiology assistant system.
"""

import os
from typing import Optional, Dict, Any, List
from datetime import datetime
from langsmith import Client
from langsmith.run_helpers import traceable
from langchain_core.tracers import LangChainTracer
from langchain_core.messages import BaseMessage


class LangSmithMonitor:
    """Central monitor for OLIVIA V2 system with LangSmith integration."""
    
    def __init__(self, project_name: Optional[str] = None):
        """
        Initialize LangSmith monitoring.
        
        Args:
            project_name: Name of the LangSmith project (defaults to env var or "Olivia2")
        """
        # Get project name and strip any quotes/whitespace
        env_project = os.getenv("LANGSMITH_PROJECT", "Olivia2")
        self.project_name = project_name or env_project.strip().strip('"').strip("'")
        self.enabled = os.getenv("LANGSMITH_TRACING_V2", "false").lower() == "true"
        
        if self.enabled:
            try:
                self.client = Client()
                print(f"✓ LangSmith monitoring enabled for project: {self.project_name}")
            except Exception as e:
                print(f"⚠ LangSmith client initialization failed: {e}")
                self.enabled = False
        else:
            print("ℹ LangSmith monitoring is disabled (set LANGSMITH_TRACING_V2=true to enable)")
            self.client = None
    
    def get_tracer(self, run_name: Optional[str] = None) -> Optional[LangChainTracer]:
        """
        Get a LangChain tracer for this run.
        
        Args:
            run_name: Optional name for this specific run
            
        Returns:
            LangChainTracer instance or None if monitoring is disabled
        """
        if not self.enabled or not self.client:
            return None
        
        return LangChainTracer(
            project_name=self.project_name,
            client=self.client
        )
    
    def create_config(
        self,
        thread_id: str,
        workflow_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        tags: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """
        Create a LangChain config with LangSmith tracing.
        
        Args:
            thread_id: Conversation thread ID
            workflow_id: Current workflow ID (e.g., "US_ABDOMEN_V1")
            metadata: Additional metadata to track
            tags: Tags for categorizing this run
            
        Returns:
            Configuration dict for LangChain/LangGraph
        """
        config = {
            "configurable": {
                "thread_id": thread_id
            }
        }
        
        if not self.enabled:
            return config
        
        # Build metadata
        run_metadata = {
            "thread_id": thread_id,
            "timestamp": datetime.now().isoformat(),
            "system": "OLIVIA_V2"
        }
        
        if workflow_id:
            run_metadata["workflow_id"] = workflow_id
        
        if metadata:
            run_metadata.update(metadata)
        
        # Build tags
        run_tags = ["olivia_v2"]
        if workflow_id:
            run_tags.append(f"workflow:{workflow_id}")
        if tags:
            run_tags.extend(tags)
        
        # Add callbacks and metadata
        config["callbacks"] = [self.get_tracer()]
        config["metadata"] = run_metadata
        config["tags"] = run_tags
        
        return config
    
    @traceable(name="olivia_conversation_turn", run_type="chain")
    def trace_conversation_turn(
        self,
        user_input: str,
        response: str,
        state: Dict[str, Any],
        metadata: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Trace a complete conversation turn with LangSmith.
        
        Args:
            user_input: User's input message
            response: System's response
            state: Current conversation state
            metadata: Additional metadata
            
        Returns:
            Dictionary with tracing information
        """
        trace_data = {
            "user_input": user_input,
            "response": response,
            "workflow_id": state.get("workflow_id"),
            "current_node": state.get("current_node"),
            "slots_collected": list(state.get("slots", {}).keys()),
            "intent": state.get("intent"),
            "done": state.get("done", False),
            "handoff_triggered": state.get("handoff_triggered", False)
        }
        
        if metadata:
            trace_data.update(metadata)
        
        return trace_data
    
    def log_workflow_completion(
        self,
        workflow_id: str,
        thread_id: str,
        slots: Dict[str, Any],
        success: bool = True,
        error: Optional[str] = None
    ):
        """
        Log workflow completion to LangSmith.
        
        Args:
            workflow_id: Completed workflow ID
            thread_id: Conversation thread ID
            slots: Final collected slots
            success: Whether workflow completed successfully
            error: Error message if failed
        """
        if not self.enabled or not self.client:
            return
        
        try:
            # This would be logged through the tracer automatically
            # You can also use client.create_run() for custom logging
            print(f"✓ Workflow {workflow_id} completed for thread {thread_id}")
        except Exception as e:
            print(f"⚠ Failed to log workflow completion: {e}")
    
    def log_handoff(
        self,
        workflow_id: str,
        thread_id: str,
        reason: str,
        context: Dict[str, Any]
    ):
        """
        Log handoff to human to LangSmith for analysis.
        
        Args:
            workflow_id: Current workflow ID
            thread_id: Conversation thread ID
            reason: Reason for handoff
            context: Additional context (slots, last message, etc.)
        """
        if not self.enabled or not self.client:
            return
        
        try:
            print(f"⚠ Handoff logged: {reason} (thread: {thread_id})")
            # These are automatically tracked through the tracer
        except Exception as e:
            print(f"⚠ Failed to log handoff: {e}")
    
    def create_feedback(
        self,
        run_id: str,
        score: float,
        comment: Optional[str] = None,
        feedback_type: str = "user_rating"
    ):
        """
        Add feedback to a specific run in LangSmith.
        
        Args:
            run_id: LangSmith run ID
            score: Feedback score (0.0 to 1.0)
            comment: Optional comment
            feedback_type: Type of feedback
        """
        if not self.enabled or not self.client:
            return
        
        try:
            self.client.create_feedback(
                run_id=run_id,
                key=feedback_type,
                score=score,
                comment=comment
            )
            print(f"✓ Feedback recorded for run {run_id}")
        except Exception as e:
            print(f"⚠ Failed to create feedback: {e}")
    
    def get_project_stats(self) -> Optional[Dict[str, Any]]:
        """
        Get statistics for the current project.
        
        Returns:
            Dictionary with project statistics or None if disabled
        """
        if not self.enabled or not self.client:
            return None
        
        try:
            # Get runs from the project
            runs = list(self.client.list_runs(
                project_name=self.project_name,
                limit=100
            ))
            
            return {
                "total_runs": len(runs),
                "project_name": self.project_name,
                "last_run": runs[0].start_time if runs else None
            }
        except Exception as e:
            print(f"⚠ Failed to get project stats: {e}")
            return None


# Global monitor instance
_monitor: Optional[LangSmithMonitor] = None


def get_monitor(project_name: Optional[str] = None) -> LangSmithMonitor:
    """
    Get or create the global LangSmith monitor.
    
    Args:
        project_name: Optional project name
        
    Returns:
        LangSmithMonitor instance
    """
    global _monitor
    if _monitor is None:
        _monitor = LangSmithMonitor(project_name)
    return _monitor


def enable_langsmith_tracing():
    """Enable LangSmith tracing for the current session."""
    os.environ["LANGSMITH_TRACING_V2"] = "true"
    global _monitor
    _monitor = None  # Force reinit
    print("✓ LangSmith tracing enabled")


def disable_langsmith_tracing():
    """Disable LangSmith tracing for the current session."""
    os.environ["LANGSMITH_TRACING_V2"] = "false"
    global _monitor
    _monitor = None  # Force reinit
    print("ℹ LangSmith tracing disabled")
