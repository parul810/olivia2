"""
Main Entry Point for OLIVIA V2 - Turn-Based Architecture

Core Principle: One graph.invoke() = One conversational turn

Integrates exam router, workflow registry, and single-graph workflow runtime.
"""

import os
from langchain_core.messages import HumanMessage, AIMessage

from exam_router import ExamRouter
from workflow_registry import get_registry
from workflow_runtime import conversation_app
from state import ConversationState
from langsmith_integration import get_monitor


def initialize_system():
    """Initialize the OLIVIA system components."""
    # Initialize workflow registry
    registry = get_registry("workflows")
    
    # Initialize exam router (hybrid: rules + LLM)
    router = ExamRouter(use_llm=True)
    
    # LangGraph app is compiled in workflow_runtime.py
    return registry, router, conversation_app


def create_initial_state(workflow_id: str = None) -> ConversationState:
    """Create initial conversation state for a workflow."""
    return {
        "workflow_id": workflow_id,
        "current_node": None,
        "resume_node": None,
        "slots": {},
        "messages": [],
        "intent": None,
        "awaiting_user": False,
        "workflow_started": False if workflow_id is None else True,
        "done": False,
        "handoff": False,
        "handoff_reason": None
    }


# Global state storage for conversation threads (simple in-memory storage)
_conversation_states = {}


def run_conversation(user_input: str, thread_id: str = "default"):
    """
    Run ONE conversation turn with the OLIVIA system.
    
    CRITICAL: One invoke = One turn. Graph stops after every ask.
    
    Args:
        user_input: User's input text
        thread_id: Conversation thread ID for state persistence
    
    Returns:
        System response and updated state
    """
    registry, router, graph = initialize_system()
    
    # Initialize LangSmith monitoring
    monitor = get_monitor()
    
    # --- Determine if this is a new conversation or continuing one ---
    if thread_id in _conversation_states:
        # EXISTING CONVERSATION
        state = _conversation_states[thread_id]
        
        # Check if workflow hasn't been started yet
        if not state.get("workflow_started", True) and not state.get("workflow_id"):
            user_lower = user_input.lower()
            
            # Quick check: if input looks like a POST-PROCEDURE symptom,
            # bypass exam routing and let the graph handle escalation via detect_intent.
            # IMPORTANT: Only check for symptoms with clear radiology/procedure context
            # to avoid treating general health complaints as escalations
            post_procedure_keywords = [
                "since the procedure", "after the procedure", "post procedure",
                "after my scan", "since my scan", "after the injection", "after injection",
                "after my mri", "after my ct", "after my ultrasound", "after my x-ray",
                "since the scan", "since my mri", "since my ct", "since the injection"
            ]
            is_symptom = any(kw in user_lower for kw in post_procedure_keywords)
            
            # Use LLM to classify if this is a question or booking request
            from agents import get_intent_agent
            
            if not is_symptom:
                # Try to route to a specific exam (hybrid router)
                routing_result = router.route_exam(user_input)
                exam_code = routing_result.get("exam_code", None)
                
                # Only start workflow if exam_code maps to a specific workflow (deterministic)
                workflow_mapping = {
                    "US_ABDOMEN": "US_ABDOMEN_V1",
                    "US_PELVIC": "US_PELVIC_V1",
                    "US_PREGNANCY": "US_PREGNANCY_V1",
                    "MRI_BRAIN": "MRI_BRAIN_V1",
                    "XRAY_CHEST": "XRAY_CHEST_V1",
                    "PET_SCAN": "PET_SCAN_V1",
                    "CT_ABDOMEN": "CT_ABDOMEN_V1",
                    "THYROID_SCAN": "THYROID_SCAN_V1",
                    "BONE_SCAN": "BONE_SCAN_V1",
                    "MAMMOGRAPHY": "MAMMOGRAPHY_V1",
                }
                
                # If specific exam detected, use LLM to determine if it's a question or booking
                if exam_code and exam_code in workflow_mapping:
                    intent_agent = get_intent_agent()
                    classification = intent_agent.classify_user_input(user_input, exam_code)
                    
                    # Only start workflow if it's NOT a question
                    if classification["type"] != "question":
                        workflow_id = workflow_mapping[exam_code]
                        state["workflow_id"] = workflow_id
                        state["workflow_started"] = True
                # Otherwise, let graph handle it (generic booking, UNKNOWN, etc.)
        
        # Add the new user message
        messages = state.get("messages", [])
        state = {
            **state,
            "messages": messages + [HumanMessage(content=user_input)],
            "awaiting_user": False  # CRITICAL: User has provided input
        }
        is_new_conversation = False
        workflow_id = state.get("workflow_id")
    
    else:
        # NEW CONVERSATION - process user input directly (no greeting)
        user_lower = user_input.lower()
        
        # Quick check for obvious POST-PROCEDURE symptoms with radiology context.
        # IMPORTANT: Only check for symptoms with clear radiology/procedure context
        # to avoid treating general health complaints as escalations
        post_procedure_keywords = [
            "since the procedure", "after the procedure", "post procedure",
            "after my scan", "since my scan", "after the injection", "after injection",
            "after my mri", "after my ct", "after my ultrasound", "after my x-ray",
            "since the scan", "since my mri", "since my ct", "since the injection",
            "injection site"
        ]
        is_symptom = any(kw in user_lower for kw in post_procedure_keywords)
        
        if is_symptom:
            # Treat as a potential escalation case; let the graph's detect_intent handle it
            state = create_initial_state(workflow_id=None)
            state["messages"] = [HumanMessage(content=user_input)]
            state["awaiting_user"] = False
            _conversation_states[thread_id] = state
            is_new_conversation = True
            workflow_id = None
        else:
            # Try to route to a specific exam (hybrid router)
            routing_result = router.route_exam(user_input)
            exam_code = routing_result.get("exam_code", None)
            
            # Only start workflow if exam_code maps to a specific workflow (deterministic)
            workflow_mapping = {
                "US_ABDOMEN": "US_ABDOMEN_V1",
                "US_PELVIC": "US_PELVIC_V1",
                "US_PREGNANCY": "US_PREGNANCY_V1",
                "MRI_BRAIN": "MRI_BRAIN_V1",
                "XRAY_CHEST": "XRAY_CHEST_V1",
                "PET_SCAN": "PET_SCAN_V1",
                "CT_ABDOMEN": "CT_ABDOMEN_V1",
                "THYROID_SCAN": "THYROID_SCAN_V1",
                "BONE_SCAN": "BONE_SCAN_V1",
                "MAMMOGRAPHY": "MAMMOGRAPHY_V1",
            }
            
            # If specific exam detected, use LLM to determine if it's a question or booking
            if exam_code and exam_code in workflow_mapping:
                from agents import get_intent_agent
                intent_agent = get_intent_agent()
                classification = intent_agent.classify_user_input(user_input, exam_code)
                
                # Only start workflow if it's NOT a question
                if classification["type"] != "question":
                    # User wants to book (not asking a question) - start workflow immediately
                    workflow_id = workflow_mapping[exam_code]
                    state = create_initial_state(workflow_id)
                else:
                    # User is asking a question - let graph handle it (will answer question first)
                    state = create_initial_state(workflow_id=None)
                    state["messages"] = [HumanMessage(content=user_input)]
                    state["awaiting_user"] = False
                    _conversation_states[thread_id] = state
                    workflow_id = None
            else:
                # No specific exam detected - let graph handle it
                state = create_initial_state(workflow_id=None)
                state["messages"] = [HumanMessage(content=user_input)]
                state["awaiting_user"] = False
                _conversation_states[thread_id] = state
                workflow_id = None
            
            is_new_conversation = True
    
    # Add the new user message if not already added
    if thread_id in _conversation_states:
        messages = state.get("messages", [])
        if not any(isinstance(msg, HumanMessage) and msg.content == user_input for msg in messages):
            state = {
                **state,
                "messages": messages + [HumanMessage(content=user_input)],
                "awaiting_user": False
            }
        workflow_id = state.get("workflow_id")
    
    # Allow graph to handle interruptions even without workflow_id
    # The graph will route to clarify for interruptions, or decide for starting booking
    workflow_id = state.get("workflow_id")
    
    # Create config with LangSmith tracing
    config = monitor.create_config(
        thread_id=thread_id,
        workflow_id=workflow_id or "none",
        metadata={"is_new_conversation": is_new_conversation},
        tags=["conversation_turn"]
    )
    
    # --- RUN ONE TURN through the single graph ---
    try:
        result_state = graph.invoke(state, config)
        _conversation_states[thread_id] = result_state
        
    except Exception as e:
        print(f"Graph execution error: {e}")
        import traceback
        traceback.print_exc()
        
        # Return error state
        return {
            "response": "I apologize, but I encountered an error. Please try again.",
            "state": state,
            "workflow_id": workflow_id,
            "done": False,
            "handoff": True,
            "error": str(e)
        }
    
    # --- Extract response from messages ---
    messages = result_state.get("messages", [])
    
    # Get all AI messages from this turn (there might be multiple if clarification occurred)
    ai_messages_this_turn = []
    
    # Find AI messages after the last user message
    last_user_idx = -1
    for i, msg in enumerate(messages):
        if isinstance(msg, HumanMessage) and msg.content == user_input:
            last_user_idx = i
    
    # Get AI messages after the last user input
    if last_user_idx >= 0:
        for msg in messages[last_user_idx + 1:]:
            if isinstance(msg, AIMessage):
                ai_messages_this_turn.append(msg.content)
    else:
        # New conversation - get all AI messages
        for msg in messages:
            if isinstance(msg, AIMessage):
                ai_messages_this_turn.append(msg.content)
    
    # IMPORTANT: If we're in an active workflow (awaiting_user=True and workflow_started=True),
    # only return the LAST AI message (the next question), not all messages.
    # This prevents explanatory clarifications from appearing before workflow questions.
    workflow_started = result_state.get("workflow_started", False)
    awaiting_user = result_state.get("awaiting_user", False)
    
    if workflow_started and awaiting_user and len(ai_messages_this_turn) > 1:
        # Only keep the last message (the actual question)
        response_text = ai_messages_this_turn[-1]
    else:
        # Combine messages with double newline
        response_text = "\n\n".join(ai_messages_this_turn) if ai_messages_this_turn else "I'm processing your request..."
    
    # --- Log to LangSmith ---
    done = result_state.get("done", False)
    handoff = result_state.get("handoff", False)
    
    # Determine turn type for logging
    turn_type = "unknown"
    if handoff:
        turn_type = "handoff"
    elif done:
        turn_type = "workflow_complete"
    elif result_state.get("intent") == "clarification":
        turn_type = "clarification"
    elif is_new_conversation:
        turn_type = "initial_question"
    else:
        turn_type = "answer_and_continue"
    
    # Trace conversation turn
    monitor.trace_conversation_turn(
        user_input=user_input,
        response=response_text,
        state=result_state,
        metadata={"turn_type": turn_type}
    )
    
    # Log special events
    if handoff:
        monitor.log_handoff(
            workflow_id=workflow_id,
            thread_id=thread_id,
            reason=result_state.get("handoff_reason", "unknown"),
            context={
                "slots": result_state.get("slots", {}),
                "current_node": result_state.get("current_node")
            }
        )
    
    if done and not handoff:
        monitor.log_workflow_completion(
            workflow_id=workflow_id,
            thread_id=thread_id,
            slots=result_state.get("slots", {}),
            success=True
        )
    
    # --- Return response ---
    return {
        "response": response_text,
        "state": result_state,
        "workflow_id": workflow_id,
        "done": done,
        "handoff": handoff,
        "awaiting_user": result_state.get("awaiting_user", False)
    }


def interactive_cli():
    """Interactive CLI for testing the system."""
    print("=" * 60)
    print("OLIVIA V2 - Radiology Assistant (Turn-Based Architecture)")
    print("=" * 60)
    print("Type 'exit' to quit, 'reset' to start a new conversation")
    print()
    
    thread_id = "cli_session"
    
    while True:
        user_input = input("\nYou: ").strip()
        
        if user_input.lower() == "exit":
            print("Goodbye!")
            break
        
        if user_input.lower() == "reset":
            thread_id = f"cli_session_{os.urandom(4).hex()}"
            print("Conversation reset.")
            continue
        
        if not user_input:
            continue
        
        try:
            result = run_conversation(user_input, thread_id)
            print(f"\nOLIVIA: {result['response']}")
            
            if result.get("handoff"):
                print(f"[HANDOFF TRIGGERED: {result['state'].get('handoff_reason')}]")
            
            if result.get("done"):
                print("\n[Workflow completed]")
                thread_id = f"cli_session_{os.urandom(4).hex()}"  # Reset for next workflow
        except Exception as e:
            print(f"\nError: {e}")
            import traceback
            traceback.print_exc()


if __name__ == "__main__":
    # Test the system
    print("Initializing OLIVIA V2 (Turn-Based Architecture)...")
    registry, router, _graph = initialize_system()
    
    print(f"Loaded {len(registry.list_workflows())} workflow(s)")
    for workflow in registry.list_workflows():
        print(f"  - {workflow['workflow_id']} v{workflow['version']} ({workflow['modality']} - {workflow['study']})")
    
    print("\nStarting interactive CLI...")
    interactive_cli()
exit