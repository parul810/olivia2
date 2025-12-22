"""
OLIVIA V2 - Single Graph, Turn-Based Architecture

Core Principle: One graph.invoke() = One conversational turn
Every ask must terminate the graph.

This is a deterministic control plane using LangGraph with bounded LLM usage.
"""

from typing import Optional, Literal
from langgraph.graph import StateGraph, END
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.runnables import RunnableConfig

from state import ConversationState
from workflow_registry import get_registry
from agents import get_parse_agent, get_clarify_agent, get_intent_agent
from exam_router import ExamRouter
from config import get_system_message


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def evaluate_condition(condition: str, slots: dict) -> bool:
    """
    Evaluate a condition string against slot values.
    
    Examples:
        "age <= 6" -> True if slots["age"] <= 6
        "gender == 'female'" -> True if slots["gender"] == "female"
        "pregnancy_check == 'no' || pregnancy_check == 'not sure'" -> True if slots["pregnancy_check"] is "no" or "not sure"
    
    Supports both Python-style (or, and) and JavaScript-style (||, &&) operators.
    """
    try:
        # Convert JavaScript-style operators to Python
        condition = condition.replace(" || ", " or ")
        condition = condition.replace(" && ", " and ")
        
        # Replace slot keys with their values
        for key, value in slots.items():
            condition = condition.replace(key, repr(value) if isinstance(value, str) else str(value))
        
        return eval(condition, {"__builtins__": {}}, {})
    except Exception as e:
        print(f"Condition evaluation error: {e}, condition: {condition}")
        return False


def _determine_next_node(question_config: dict, slots: dict) -> Optional[str]:
    """Determine next node based on question's next configuration."""
    next_config = question_config.get("next")
    
    if next_config is None:
        return "end"
    
    if isinstance(next_config, str):
        return next_config
    
    if isinstance(next_config, list):
        for condition_obj in next_config:
            condition = condition_obj.get("condition")
            goto = condition_obj.get("goto")
            if condition and evaluate_condition(condition, slots):
                return goto
        return "end"
    
    return "end"


# ============================================================================
# GRAPH NODES
# ============================================================================

def entry_router(state: ConversationState, config: RunnableConfig) -> ConversationState:
    """
    Entry point that routes based on whether we're awaiting user input.
    
    CRITICAL: This is purely observational - it does NOT mutate awaiting_user.
    """
    awaiting = state.get("awaiting_user", False)
    # Just pass through - routing happens via conditional edges
    return state


def detect_intent_node(state: ConversationState, config: RunnableConfig) -> ConversationState:
    """
    Classify user input as "answer", "interruption", or "escalation".
    
    Mental model: Traffic signal - workflow-agnostic.
    Does NOT care if we're booking or not - only determines intent.
    
    Special case: If awaiting_continuation is True, treat any response as confirmation
    to continue (not a new interruption).
    Special case: If awaiting_oop_confirmation is True, don't process here - 
    it should be handled by workflow_complete_node.
    """
    messages = state.get("messages", [])
    current_node = state.get("current_node")
    awaiting_continuation = state.get("awaiting_continuation", False)
    awaiting_oop = state.get("awaiting_oop_confirmation", False)
    
    # If awaiting OOP confirmation, don't process intent here
    # It should be handled by workflow_complete_node
    if awaiting_oop:
        return state
    
    # Get last user message
    last_message = None
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            last_message = msg
            break
    
    if not last_message:
        return {**state, "intent": "answer"}  # Default to answer
    
    # If we're awaiting continuation confirmation, first check if user is actually confirming
    # or if they're asking a new question (interruption)
    if awaiting_continuation:
        # Use LLM to determine if this is an affirmative response or a new question
        from langchain_core.prompts import ChatPromptTemplate
        from langchain_openai import ChatOpenAI
        
        llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
        
        prompt = ChatPromptTemplate.from_messages([
            ("system", """You are classifying user responses after being asked "Shall we continue with booking?"
            
Determine if the user's response is:
- "AFFIRMATIVE": User is agreeing to continue (yes, ok, sure, continue, etc.)
- "INTERRUPTION": User is asking a new question or changing topic
- "NEGATIVE": User is declining to continue (no, not now, etc.)

Examples of AFFIRMATIVE:
- "yes"
- "ok"
- "sure"
- "continue"
- "yep"
- "please continue"

Examples of INTERRUPTION:
- "is parking available?"
- "what is the cost?"
- "can I ask a question?"
- "I have a question about the scan"

Examples of NEGATIVE:
- "no"
- "not now"
- "later"

Return ONLY: "AFFIRMATIVE", "INTERRUPTION", or "NEGATIVE"."""),
            ("human", "User response: {user_input}")
        ])
        
        try:
            response = llm.invoke(prompt.format_messages(user_input=last_message.content))
            classification = response.content.strip().upper()
            
            if "AFFIRMATIVE" in classification:
                # User confirmed continuation - resume workflow
                return {**state, "intent": "continuation"}
            elif "NEGATIVE" in classification:
                # User declined - treat as interruption to handle gracefully
                return {**state, "intent": "interruption"}
            # Otherwise, it's an interruption - fall through to normal intent detection
        except Exception:
            # If LLM fails, check for simple affirmative keywords
            user_lower = last_message.content.lower().strip()
            simple_affirmatives = ["yes", "ok", "okay", "sure", "yep", "yeah", "yup", "continue"]
            if user_lower in simple_affirmatives:
                return {**state, "intent": "continuation"}
            # Otherwise, fall through to normal intent detection
    
    # Normal intent detection - workflow-agnostic
    # Use intent detection agent
    intent_agent = get_intent_agent()
    
    # Get current question text for context (if we have an active question)
    workflow_id = state.get("workflow_id")
    workflow_started = state.get("workflow_started", False)
    current_question_text = None
    question_answer_type = None
    if workflow_id and current_node:
        registry = get_registry()
        workflow = registry.get_workflow(workflow_id)
        if workflow:
            question_config = workflow.get("questions", {}).get(current_node, {})
            current_question_text = question_config.get("question_text")
            question_answer_type = question_config.get("answer_type")
    
    # CRITICAL: If we have an active workflow question that expects an answer,
    # and the user input is short and simple (like "yes", "no", a number, etc.),
    # strongly bias towards classifying it as an "answer" not an "interruption"
    is_likely_answer = False
    if current_question_text and question_answer_type and workflow_started:
        user_input_lower = last_message.content.lower().strip()
        # Check for common answer patterns
        if question_answer_type == "enum":
            # For enum questions, short responses are almost always answers
            if len(user_input_lower.split()) <= 3:  # 3 words or less
                is_likely_answer = True
        elif question_answer_type == "number":
            # For number questions, check if it's numeric
            if user_input_lower.replace('.', '').replace('-', '').isdigit():
                is_likely_answer = True
    
    # Use LLM-based intent detection for all classification
    # This is more reliable than keyword matching and handles edge cases better
    intent = intent_agent.detect_intent(last_message.content, current_question_text)
    
    # Override classification if we strongly believe it's an answer
    if is_likely_answer and intent == "interruption":
        print(f"[DEBUG detect_intent] Overriding 'interruption' to 'answer' for short response: '{last_message.content[:50]}'")
        intent = "answer"
    
    return {**state, "intent": intent}


def parse_node(state: ConversationState, config: RunnableConfig) -> ConversationState:
    """
    Extract structured data from natural language (AGENTIC).
    Mental model: Interpreter.
    """
    messages = state.get("messages", [])
    current_node = state.get("current_node")
    workflow_id = state.get("workflow_id")
    slots = state.get("slots", {}).copy()
    
    
    if not messages or not current_node or not workflow_id:
        return state
    
    # Get last user message
    last_message = None
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            last_message = msg
            break
    
    if not last_message:
        return state
    
    # Load workflow to get question config
    registry = get_registry()
    workflow = registry.get_workflow(workflow_id)
    if not workflow:
        return state
    
    questions = workflow.get("questions", {})
    question_config = questions.get(current_node)
    
    if not question_config:
        return state
    
    # Use parse agent to extract value
    parse_agent = get_parse_agent()
    extracted_value, confidence = parse_agent.extract_slot_value(
        last_message.content,
        current_node,
        question_config
    )
    
    # Store extracted value for validation
    slots[f"_{current_node}_extracted"] = extracted_value
    slots[f"_{current_node}_confidence"] = confidence
    
    
    return {**state, "slots": slots}


def validate_node(state: ConversationState, config: RunnableConfig) -> ConversationState:
    """
    Verify extracted data and apply system rules (DETERMINISTIC).
    Mental model: Gatekeeper.
    """
    current_node = state.get("current_node")
    workflow_id = state.get("workflow_id")
    slots = state.get("slots", {}).copy()
    messages = state.get("messages", [])
    
    if not current_node or not workflow_id:
        return state
    
    # Load workflow
    registry = get_registry()
    workflow = registry.get_workflow(workflow_id)
    if not workflow:
        return state
    
    questions = workflow.get("questions", {})
    question_config = questions.get(current_node)
    
    if not question_config:
        return state
    
    # Get extracted value
    extracted_key = f"_{current_node}_extracted"
    confidence_key = f"_{current_node}_confidence"
    
    extracted_value = slots.get(extracted_key)
    confidence = slots.get(confidence_key, 0.0)
    
    # Remove temporary keys
    if extracted_key in slots:
        del slots[extracted_key]
    if confidence_key in slots:
        del slots[confidence_key]
    
    # Validate extracted value
    # Check if question is optional
    is_optional = not question_config.get("required", True)
    
    if extracted_value is None or confidence < 0.5:
        if is_optional:
            # For optional questions, allow None/empty and proceed
            # Store None to indicate the question was skipped
            slots[current_node] = None
            return {**state, "slots": slots}
        else:
            error_msg = AIMessage(content="I didn't understand that. Could you please provide a clearer answer?")
            return {**state, "messages": messages + [error_msg], "slots": slots}
    
    # Apply validations from workflow
    validations = question_config.get("validations", {})
    answer_type = question_config.get("answer_type")
    
    if answer_type == "number":
        try:
            num_value = int(extracted_value) if isinstance(extracted_value, str) else extracted_value
            min_val = validations.get("min")
            max_val = validations.get("max")
            if min_val is not None and num_value < min_val:
                error_msg = AIMessage(content=f"Please enter a value of at least {min_val}.")
                return {**state, "messages": messages + [error_msg], "slots": slots}
            if max_val is not None and num_value > max_val:
                error_msg = AIMessage(content=f"Please enter a value no more than {max_val}.")
                return {**state, "messages": messages + [error_msg], "slots": slots}
            extracted_value = num_value
        except (ValueError, TypeError):
            error_msg = AIMessage(content="Please provide a valid number.")
            return {**state, "messages": messages + [error_msg], "slots": slots}
    
    elif answer_type == "enum":
        options = question_config.get("options", [])
        # Special handling for gestational_age: accept numbers or enum options
        if current_node == "gestational_age":
            # Check if it's a number (string representation)
            try:
                num_value = int(extracted_value) if isinstance(extracted_value, str) else extracted_value
                validations = question_config.get("validations", {})
                min_val = validations.get("min")
                max_val = validations.get("max")
                if min_val is not None and num_value < min_val:
                    error_msg = AIMessage(content=f"Please enter a value of at least {min_val} weeks.")
                    return {**state, "messages": messages + [error_msg], "slots": slots}
                if max_val is not None and num_value > max_val:
                    error_msg = AIMessage(content=f"Please enter a value no more than {max_val} weeks.")
                    return {**state, "messages": messages + [error_msg], "slots": slots}
                # Valid number - store as string for consistency
                extracted_value = str(num_value)
            except (ValueError, TypeError):
                # Not a number, check if it's a valid enum option
                if extracted_value not in options:
                    if is_optional:
                        # Allow None for optional questions
                        extracted_value = None
                    else:
                        error_msg = AIMessage(content=f"Please provide a number of weeks (4-42) or choose one of: {', '.join(options)}")
                        return {**state, "messages": messages + [error_msg], "slots": slots}
        else:
            # Standard enum validation
            if extracted_value not in options:
                if is_optional:
                    # Allow None for optional questions
                    extracted_value = None
                else:
                    error_msg = AIMessage(content=f"Please choose one of: {', '.join(options)}")
                    return {**state, "messages": messages + [error_msg], "slots": slots}
    
    # Apply system rules (deterministic)
    if current_node == "age" and isinstance(extracted_value, (int, float)):
        age = extracted_value
        if age <= 6:
            slots["pediatric_case"] = True
        elif age <= 12:
            slots["pediatric_case"] = False
    
    # Store validated value
    slots[current_node] = extracted_value
    
    # Handle captures (additional metadata)
    captures = question_config.get("captures", {})
    for key, value in captures.items():
        slots[key] = value
    
    # Check if this question requires human escalation
    if question_config.get("human_escalation", False):
        # Store escalation message (question_text) for use in handoff node
        escalation_message = question_config.get("question_text", "")
        return {
            **state,
            "slots": slots,
            "handoff": True,
            "handoff_reason": f"workflow_escalation_{current_node}",
            "escalation_message": escalation_message
        }
    
    return {**state, "slots": slots}


def handoff_decision_node(state: ConversationState, config: RunnableConfig) -> ConversationState:
    """
    Decide if human handoff is needed (DETERMINISTIC).
    Hard rules only - no LLM guessing.
    
    Note: If handoff is already set (e.g., from validate_node with human_escalation),
    preserve it and don't override.
    """
    messages = state.get("messages", [])
    slots = state.get("slots", {})
    
    # Check if handoff is already set (e.g., from workflow escalation)
    existing_handoff = state.get("handoff", False)
    existing_reason = state.get("handoff_reason")
    
    if existing_handoff:
        # Preserve existing handoff decision (from validate_node escalation check)
        return state
    
    handoff = False
    reason = None
    
    # Get extracted confidence if available
    confidence_keys = [k for k in slots.keys() if k.endswith("_confidence")]
    if confidence_keys:
        # Check most recent confidence
        latest_confidence = slots.get(confidence_keys[-1], 1.0)
        if latest_confidence < 0.5:
            handoff = True
            reason = "low_confidence"
    
    # Check for medical symptoms in last user message using LLM
    # This is more reliable than keyword matching
    # IMPORTANT: Only check for symptoms if NOT answering a workflow question
    last_user_message = None
    current_node = state.get("current_node")
    workflow_id = state.get("workflow_id")
    
    # Get the current question being asked (if any)
    current_question_text = None
    if current_node and workflow_id:
        from workflow_registry import get_registry
        registry = get_registry()
        workflow = registry.get_workflow(workflow_id)
        if workflow:
            questions = workflow.get("questions", {})
            question_config = questions.get(current_node, {})
            current_question_text = question_config.get("question_text", "")
    
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            last_user_message = msg.content
            break
    
    if last_user_message and not handoff:
        # Use LLM to determine if this is a medical symptom requiring handoff
        # CRITICAL: If user is answering a workflow question, symptoms mentioned are likely
        # the reason for the scan, not an independent medical concern
        from langchain_core.prompts import ChatPromptTemplate
        from langchain_openai import ChatOpenAI
        
        llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
        
        # Build context-aware prompt
        context_info = ""
        if current_question_text:
            context_info = f"\n\nIMPORTANT CONTEXT: The user is currently answering this workflow question: \"{current_question_text}\"\nIf the user's message mentions symptoms but is clearly answering this question (e.g., providing the reason for the scan), classify as NO_SYMPTOM. Only classify as SYMPTOM if it's an independent medical concern NOT related to answering the workflow question."
        
        prompt = ChatPromptTemplate.from_messages([
            ("system", f"""You are a medical symptom classifier for a radiology assistant.

Determine if the user's message indicates a POST-PROCEDURE symptom that requires radiology staff attention.

CRITICAL RULES:
1. ONLY classify as "post_procedure_symptom" if the symptom is EXPLICITLY related to a recent radiology procedure/scan
2. General medical emergencies or health complaints with NO radiology context should be classified as "NO_SYMPTOM" (will be handled elsewhere)
3. If the user is answering a workflow question (e.g., "What is the reason for this scan?"), symptoms mentioned are the reason for the scan and should be "NO_SYMPTOM"

Categories:
- "SYMPTOM: post_procedure_symptom" - Symptom/issue AFTER a radiology procedure (pain after MRI, reaction to contrast, fever since scan)
- "NO_SYMPTOM" - Everything else (general health issues, medical emergencies, booking-related questions, answering workflow questions)

Context: {context_info if context_info else "No specific context"}

Examples:
- "I'm having fever after my scan yesterday" → "SYMPTOM: post_procedure_symptom"
- "I have pain after my MRI" → "SYMPTOM: post_procedure_symptom"
- "I had a reaction to the contrast dye" → "SYMPTOM: post_procedure_symptom"
- "I'm bleeding from the injection site" → "SYMPTOM: post_procedure_symptom"
- "I am having a heart attack" → "NO_SYMPTOM" (medical emergency, not radiology-related)
- "I'm in pain" (when NOT related to a scan) → "NO_SYMPTOM" (general health, no radiology context)
- "cold and cough" (when answering "What is the reason for this chest X-ray?") → "NO_SYMPTOM" (answering workflow question)
- "pneumonia" (when answering "What is the reason for this chest X-ray?") → "NO_SYMPTOM" (answering workflow question)
- "I have a headache" → "NO_SYMPTOM" (general health, no radiology context)
- "I have an appointment tomorrow" → "NO_SYMPTOM"
- "What is the cost?" → "NO_SYMPTOM"
- "Is there parking?" → "NO_SYMPTOM"

Return ONLY the classification."""),
            ("human", "User message: {user_message}")
        ])
        
        try:
            response = llm.invoke(prompt.format_messages(user_message=last_user_message))
            classification = response.content.strip()
            
            if "SYMPTOM: post_procedure_symptom" in classification:
                handoff = True
                reason = "post_procedure_symptom"
            # Note: We no longer escalate general medical symptoms here
            # They are handled in clarify_node which redirects to emergency services or primary care
        except Exception:
            # If LLM fails, don't escalate (safer to not escalate than to escalate incorrectly)
            pass
    
    return {**state, "handoff": handoff, "handoff_reason": reason}


def human_handoff_node(state: ConversationState, config: RunnableConfig) -> ConversationState:
    """
    Handle handoff to human (Terminal node).
    Outputs message and prepares for end.
    """
    messages = state.get("messages", [])
    reason = state.get("handoff_reason", "system_uncertainty")
    
    # Check if escalation message was stored from workflow JSON
    escalation_message = state.get("escalation_message")
    
    if escalation_message:
        # Use the question_text as the escalation message
        handoff_msg = AIMessage(content=escalation_message)
    elif reason == "post_procedure_symptom":
        # Special message for post-procedure symptoms
        handoff_msg = AIMessage(
            content="I understand you're experiencing symptoms after your procedure. Please wait while I connect you with a staff member who shall attend to your concern."
        )
    else:
        # Default handoff message (for workflow escalation, low confidence, etc.)
        handoff_msg = AIMessage(
            content="I'm connecting you with a staff member who can better assist you. Please hold."
        )
    
    # Log handoff for monitoring
    print(f"HANDOFF TRIGGERED: {reason}")
    
    return {
        **state,
        "messages": messages + [handoff_msg],
        "done": True
    }


def clarify_node(state: ConversationState, config: RunnableConfig) -> ConversationState:
    """
    Universal interrupt handler (AGENTIC, Side Quest).
    
    Handles ALL interruptions:
    - Before booking (workflow_started = False)
    - During booking (workflow_started = True, current_node set)
    - After booking (done = True)
    
    Types of interruptions:
    - Contextual FAQ (cost, prep, insurance)
    - Non-clinical FAQ (parking, hours, location)
    - Out-of-context questions (daycare, pizza shop)
    - Repeat requests (user asking to repeat current question)
    
    Does NOT change workflow state (slots, workflow progress).
    Mental model: Safe conversation interrupt handler.
    """
    messages = state.get("messages", [])
    workflow_id = state.get("workflow_id")
    current_node = state.get("current_node")
    slots = state.get("slots", {})
    workflow_started = state.get("workflow_started", False)
    
    # Get last user message (the interruption/question)
    last_message = None
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            last_message = msg
            break
    
    if not last_message:
        return state
    
    user_input = last_message.content
    
    # SPECIAL CASE: Check if user is asking to repeat the current question
    # This should simply re-ask the question, not generate a full FAQ response
    if current_node and workflow_started:
        # Use LLM to detect if this is a repeat request
        intent_agent = get_intent_agent()
        classification_repeat = intent_agent.classify_user_input(user_input)
        
        if classification_repeat["type"] == "repeat_request":
            # Get the current question text from workflow
            registry = get_registry()
            workflow = registry.get_workflow(workflow_id)
            if workflow:
                questions = workflow.get("questions", {})
                question_config = questions.get(current_node, {})
                question_text = question_config.get("question_text")
                
                if question_text:
                    # Simply re-ask the question
                    repeat_msg = AIMessage(content=question_text)
                    return {
                        **state,
                        "messages": messages + [repeat_msg],
                        "resume_node": current_node,  # Keep current position
                        "awaiting_continuation": False
                    }
    
    # CRITICAL: Check if user is selecting a specific exam FIRST (before any other processing)
    # This must happen before conversation termination checks, booking checks, or clarify agent calls
    # to prevent FAQ responses for exam selections like "MRI Brain", "Ultrasound Pregnancy", etc.
    # NOTE: We check even if workflow_started=True because main.py might have set it,
    # but we still need to prevent FAQ generation for exam selections
    # Only skip if we already have a current_node (meaning workflow is actively running)
    if not workflow_started or (workflow_started and not current_node):
        # Check if previous message was asking "Which [modality] exam would you like to book?"
        # If so, prepend the modality to user input for better exam detection
        previous_ai_message = None
        for msg in reversed(messages[:-1]):  # Skip the last message (user's current input)
            if isinstance(msg, AIMessage):
                previous_ai_message = msg
                break
        
        # Enhanced user input with context if previous message was asking for exam selection
        enhanced_user_input = user_input
        if previous_ai_message:
            prev_content = previous_ai_message.content.lower()
            # Check if previous message was asking "Which [modality] exam would you like to book?"
            if "which" in prev_content and "exam" in prev_content and "book" in prev_content:
                # Extract modality from previous message
                modality_keywords = {
                    "ultrasound": "ultrasound",
                    "mri": "mri",
                    "x-ray": "x-ray",
                    "xray": "x-ray",
                    "ct scan": "ct scan",
                    "pet scan": "pet scan",
                    "thyroid": "thyroid",
                    "bone": "bone",
                    "mammography": "mammography"
                }
                
                for keyword, modality in modality_keywords.items():
                    if keyword in prev_content:
                        # Prepend modality to user input for better detection
                        # e.g., "Abdomen" → "ultrasound abdomen"
                        enhanced_user_input = f"{modality} {user_input}".strip()
                        break
        
        # Always check if the user input is a specific exam name/selection
        # Use enhanced input if we detected modality context
        router = ExamRouter(use_llm=True)
        routing_result = router.route_exam(enhanced_user_input)
        exam_code = routing_result.get("exam_code", None)
        
        # If enhanced input didn't work, try original input as fallback
        if not exam_code:
            routing_result = router.route_exam(user_input)
            exam_code = routing_result.get("exam_code", None)
        
        # Map exam codes to workflow IDs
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
        
        # CRITICAL: Check if user is requesting a GENERIC modality (e.g., "MRI Knee", "CT Spine")
        # These are classified as MRI_GENERIC, CT_GENERIC, etc. by the router
        # We need to inform the user about available exams for that modality
        if exam_code and exam_code.endswith("_GENERIC"):
            modality = exam_code.split("_")[0]  # Extract modality (e.g., "MRI" from "MRI_GENERIC")
            
            # Map modality codes to user-friendly names and available exams
            modality_info = {
                "US": {
                    "name": "Ultrasound",
                    "exams": ["Ultrasound - Abdomen", "Ultrasound - Pelvic", "Ultrasound - Pregnancy"]
                },
                "MRI": {
                    "name": "MRI",
                    "exams": ["MRI - Brain"]
                },
                "XRAY": {
                    "name": "X-Ray",
                    "exams": ["X-Ray - Chest"]
                },
                "CT": {
                    "name": "CT Scan",
                    "exams": ["CT Scan - Abdomen"]
                },
                "NUCMED": {
                    "name": "Nuclear Medicine",
                    "exams": ["PET Scan", "Thyroid Scan", "Bone Scan"]
                },
                "MAMMO": {
                    "name": "Mammography",
                    "exams": ["Mammography"]
                }
            }
            
            if modality in modality_info:
                info = modality_info[modality]
                exam_list = "\n".join([f"• {exam}" for exam in info["exams"]])
                unsupported_msg = AIMessage(
                    content=(
                        f"I understand you're looking for a {info['name'].lower()} scan. "
                        f"Currently, I can help you book the following {info['name'].lower()} exam(s):\n\n"
                        f"{exam_list}\n\n"
                        f"Which of these exams would you like to book?"
                    )
                )
                return {
                    **state,
                    "messages": messages + [unsupported_msg],
                    "resume_node": None,
                    "awaiting_continuation": False
                }
        
        # If specific exam detected (not generic, not UNKNOWN), check if it's a question or booking request
        # If it's a question (e.g., "What is the cost of MRI Brain?"), answer the question first
        # If it's a booking request (e.g., "I want to book MRI Brain"), start workflow immediately
        if exam_code and exam_code in workflow_mapping:
            # Use LLM to classify if this is a question or exam selection
            intent_agent = get_intent_agent()
            classification = intent_agent.classify_user_input(user_input, exam_code)
            
            if classification["type"] != "question":
                # User wants to book (not asking a question) - start workflow immediately
                # This prevents FAQ responses for exam selections like "MRI Brain", "Ultrasound Pregnancy", etc.
                workflow_id = workflow_mapping[exam_code]
                # Don't add any message - let decide_node ask the first question directly
                # If workflow_started was already True (set by main.py), we still return early to prevent FAQ
                return {
                    **state,
                    "workflow_id": workflow_id,
                    "workflow_started": True,
                    "resume_node": None,
                    "awaiting_continuation": False
                }
            # If it's a question, pass the detected exam's workflow_id to clarify_agent for pricing lookup
            # but keep workflow_started=False so we don't start the workflow yet
            workflow_id = workflow_mapping[exam_code]
    
    # Check if user is indicating they don't have any more questions
    # Use LLM to detect if this is a "no more questions" response
    # This should work regardless of what the previous message was
    if not workflow_started:
        # Use LLM to determine if user is indicating they're done
        from langchain_core.prompts import ChatPromptTemplate
        from langchain_openai import ChatOpenAI
        
        llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
        
        # Get recent conversation context (last 2-3 messages)
        recent_context = []
        for msg in messages[-4:]:  # Last 4 messages for context
            if isinstance(msg, AIMessage):
                recent_context.append(f"Assistant: {msg.content[:100]}...")  # Truncate for context
            elif isinstance(msg, HumanMessage):
                recent_context.append(f"User: {msg.content}")
        
        context_str = "\n".join(recent_context[-3:]) if recent_context else "No previous context"
        
        prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a conversation classifier. Determine if the user is indicating they don't have any more questions and want to end the conversation.

Consider the conversation context. If the user has been given information or told the system can't help, and now they're saying they don't need anything, they want to end the conversation.

Return your response in this exact format:
- If the user is indicating they're done/no more questions: "DONE"
- If the user has more questions or wants to continue: "CONTINUE"

Examples of "DONE":
- "no" → "DONE"
- "no, thank you" → "DONE"
- "no thanks" → "DONE"
- "thanks" (after being told system can't help) → "DONE"
- "that's all" → "DONE"
- "nothing else" → "DONE"
- "I'm good" → "DONE"
- "sure, i don't need anything" → "DONE"
- "I don't need anything" → "DONE"

Examples of "CONTINUE":
- "yes, I have a question" → "CONTINUE"
- "what about parking?" → "CONTINUE"
- "I want to book an MRI" → "CONTINUE"
- "tell me more" → "CONTINUE"

Return ONLY: "DONE" or "CONTINUE"."""),
            ("human", "Recent conversation:\n{context}\n\nUser's latest response: {user_input}\n\nIs the user indicating they're done?")
        ])
        
        try:
            response = llm.invoke(prompt.format_messages(
                context=context_str,
                user_input=user_input
            ))
            classification = response.content.strip()
            
            if "DONE" in classification:
                # User is indicating they're done - exit gracefully
                exit_msg = AIMessage(
                    content="Thank you for contacting us. If you have any radiology-related questions in the future, feel free to ask!"
                )
                return {
                    **state,
                    "messages": messages + [exit_msg],
                    "done": True,
                    "awaiting_user": True
                }
        except Exception:
            # If LLM fails, continue with normal flow
            pass
    
    # Check if this is a booking request before using clarify agent
    # Use LLM to detect booking intent and determine modality
    # BUT: Skip this if we already detected a specific exam above (should have returned early)
    # This prevents "MRI Brain" from being classified as a generic booking request
    if not workflow_started:
        # First, double-check: if this looks like a specific exam name, skip booking detection
        # This is a safety check in case exam detection above didn't catch it
        router_safety = ExamRouter(use_llm=True)
        routing_safety = router_safety.route_exam(user_input)
        exam_code_safety = routing_safety.get("exam_code", None)
        workflow_mapping_safety = {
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
        
        # CRITICAL: Check if user is requesting a GENERIC modality (safety check)
        if exam_code_safety and exam_code_safety.endswith("_GENERIC"):
            modality_safety = exam_code_safety.split("_")[0]
            modality_info_safety = {
                "US": {
                    "name": "Ultrasound",
                    "exams": ["Ultrasound - Abdomen", "Ultrasound - Pelvic", "Ultrasound - Pregnancy"]
                },
                "MRI": {
                    "name": "MRI",
                    "exams": ["MRI - Brain"]
                },
                "XRAY": {
                    "name": "X-Ray",
                    "exams": ["X-Ray - Chest"]
                },
                "CT": {
                    "name": "CT Scan",
                    "exams": ["CT Scan - Abdomen"]
                },
                "NUCMED": {
                    "name": "Nuclear Medicine",
                    "exams": ["PET Scan", "Thyroid Scan", "Bone Scan"]
                },
                "MAMMO": {
                    "name": "Mammography",
                    "exams": ["Mammography"]
                }
            }
            
            if modality_safety in modality_info_safety:
                info_safety = modality_info_safety[modality_safety]
                exam_list_safety = "\n".join([f"• {exam}" for exam in info_safety["exams"]])
                unsupported_msg_safety = AIMessage(
                    content=(
                        f"I understand you're looking for a {info_safety['name'].lower()} scan. "
                        f"Currently, I can help you book the following {info_safety['name'].lower()} exam(s):\n\n"
                        f"{exam_list_safety}\n\n"
                        f"Which of these exams would you like to book?"
                    )
                )
                return {
                    **state,
                    "messages": messages + [unsupported_msg_safety],
                    "resume_node": None,
                    "awaiting_continuation": False
                }
        
        if exam_code_safety and exam_code_safety in workflow_mapping_safety:
            # Use LLM to classify if this is a question or exam selection
            intent_agent = get_intent_agent()
            classification_safety = intent_agent.classify_user_input(user_input, exam_code_safety)
            
            if classification_safety["type"] != "question":
                # This is a specific exam (not a question) - start workflow
                workflow_id = workflow_mapping_safety[exam_code_safety]
                return {
                    **state,
                    "workflow_id": workflow_id,
                    "workflow_started": True,
                    "resume_node": None,
                    "awaiting_continuation": False
                }
            else:
                # It's a question - set workflow_id for pricing lookup but don't start workflow
                workflow_id = workflow_mapping_safety[exam_code_safety]
        
        from langchain_core.prompts import ChatPromptTemplate
        from langchain_openai import ChatOpenAI
        
        llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
        booking_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a booking intent classifier. Determine if the user wants to book an appointment and which modality they're interested in.

IMPORTANT: If the user input is a SPECIFIC exam name (e.g., "MRI Brain", "Ultrasound Pregnancy", "X-Ray Chest"), return "NOT_BOOKING" - these are exam selections, not generic booking requests.

Return your response in this exact format:
- If user wants to book GENERICALLY (e.g., "I want to book an MRI", "book an ultrasound"): "BOOKING: [modality]"
- Modality options (use exact names): MRI, Ultrasound, X-Ray, CT Scan, Nuclear Medicine, PET/CT, Mammography, or UNKNOWN
- If user wants to book but NO scan type is mentioned (e.g., "I want to make an appointment for tomorrow", "I need to schedule something"): "BOOKING: UNKNOWN"
- If user input is a SPECIFIC exam name (e.g., "MRI Brain", "Ultrasound Pregnancy"): "NOT_BOOKING"
- If NOT a booking request: "NOT_BOOKING"

Examples:
- "I want to book an MRI" → "BOOKING: MRI"
- "I want to make an appointment for MRI" → "BOOKING: MRI"
- "I want to make an appointment for tomorrow" → "BOOKING: UNKNOWN" (booking intent but no scan specified)
- "I need to schedule something" → "BOOKING: UNKNOWN" (booking intent but no scan specified)
- "book an ultrasound" → "BOOKING: Ultrasound"
- "schedule a CT scan" → "BOOKING: CT Scan"
- "MRI Brain" → "NOT_BOOKING" (specific exam name)
- "Ultrasound Pregnancy" → "NOT_BOOKING" (specific exam name)
- "what is the cost?" → "NOT_BOOKING"
- "is there parking?" → "NOT_BOOKING"

Return ONLY the classification."""),
            ("human", "User input: {user_input}")
        ])
        
        try:
            booking_response = llm.invoke(booking_prompt.format_messages(user_input=user_input))
            booking_classification = booking_response.content.strip()
            
            if "BOOKING:" in booking_classification:
                # Extract modality
                modality = booking_classification.split("BOOKING:")[1].strip()
                
                # Get all available exams from workflows
                registry = get_registry()
                exams_by_modality = registry.get_exams_by_modality()
                
                # Generate exam list based on detected modality
                if modality == "UNKNOWN":
                    # User wants to book but didn't specify scan type - use configurable message
                    answer = get_system_message("no_scan_specified")
                elif modality in exams_by_modality:
                    # Show exams for specific modality
                    exams = exams_by_modality[modality]
                    exam_list = "\n".join([f"• {exam}" for exam in sorted(exams)])
                    answer = (
                        f"I understand you'd like to book a {modality.lower()} exam. "
                        f"I can help you book the following {modality.lower()} exams:\n\n"
                        f"{exam_list}\n\n"
                        f"Which {modality.lower()} exam would you like to book?"
                    )
                else:
                    # Show all exams grouped by modality
                    all_exams = registry.get_all_exams_list()
                    answer = (
                        f"I can help you book the following exams:\n\n"
                        f"{all_exams}\n"
                        f"Which exam would you like to book?"
                    )
                
                # Return the booking clarification without calling clarify agent
                clarification_msg = AIMessage(content=answer)
                return {
                    **state,
                    "messages": messages + [clarification_msg],
                    "resume_node": None,
                    "awaiting_continuation": False
                }
            elif booking_classification == "NOT_BOOKING":
                # Check if user is trying to book but didn't specify scan name
                # Look for booking-related keywords without scan specification
                booking_keywords = ["appointment", "book", "schedule", "make an appointment"]
                user_lower = user_input.lower()
                has_booking_intent = any(kw in user_lower for kw in booking_keywords)
                
                # Check if no specific exam was detected
                router_check = ExamRouter(use_llm=True)
                routing_check = router_check.route_exam(user_input)
                exam_code_check = routing_check.get("exam_code", None)
                
                # If user wants to book but no scan specified, use configurable message
                if has_booking_intent and not exam_code_check:
                    no_scan_message = get_system_message("no_scan_specified")
                    clarification_msg = AIMessage(content=no_scan_message)
                    return {
                        **state,
                        "messages": messages + [clarification_msg],
                        "resume_node": None,
                        "awaiting_continuation": False
                    }
        except Exception:
            # If LLM fails, continue with normal clarify agent
            pass
    
    # FINAL SAFETY CHECK: Before calling clarify agent, ensure this is NOT a specific exam selection
    # This is the last line of defense to prevent FAQ responses for exam selections
    # Check even if workflow_started=True (might have been set by main.py) but no current_node yet
    if not workflow_started or (workflow_started and not current_node):
        # Triple-check: if user input looks like a specific exam, don't call clarify agent
        router_final = ExamRouter(use_llm=True)
        routing_final = router_final.route_exam(user_input)
        exam_code_final = routing_final.get("exam_code", None)
        workflow_mapping_final = {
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
        if exam_code_final and exam_code_final in workflow_mapping_final:
            # Use LLM to classify if this is a question or exam selection
            intent_agent = get_intent_agent()
            classification_final = intent_agent.classify_user_input(user_input, exam_code_final)
            
            if classification_final["type"] != "question":
                # This is definitely a specific exam (not a question) - start workflow immediately, NO FAQ
                workflow_id = workflow_mapping_final[exam_code_final]
                return {
                    **state,
                    "workflow_id": workflow_id,
                    "workflow_started": True,
                    "resume_node": None,
                    "awaiting_continuation": False
                }
            else:
                # It's a question - set workflow_id for pricing lookup but don't start workflow
                workflow_id = workflow_mapping_final[exam_code_final]
    
    # CRITICAL: Check if this is a general health complaint or medical emergency (out-of-scope) BEFORE calling clarify agent
    # Medical emergencies should be directed to 911, general health complaints to primary care
    if not workflow_started:
        # Use LLM to detect if this is a medical emergency or general health complaint with no radiology context
        from langchain_core.prompts import ChatPromptTemplate
        from langchain_openai import ChatOpenAI
        
        llm_health = ChatOpenAI(model="gpt-4o-mini", temperature=0)
        health_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a classifier that determines if a user input is a MEDICAL EMERGENCY or GENERAL HEALTH COMPLAINT with no radiology context.

Classify into one of three categories:
1. MEDICAL_EMERGENCY - Life-threatening conditions requiring immediate emergency services (911)
2. GENERAL_HEALTH - Non-emergency health complaints not related to radiology
3. RADIOLOGY_RELATED - In-scope for radiology booking assistant

Examples of MEDICAL_EMERGENCY (call 911):
- "I am having a heart attack"
- "I'm having a stroke"
- "I can't breathe"
- "I'm bleeding heavily"
- "Severe chest pain"
- "Loss of consciousness"
- "Severe allergic reaction"

Examples of GENERAL_HEALTH (contact primary care):
- "I have a headache"
- "I'm not feeling well"
- "My stomach hurts"
- "I'm having fever" (not post-procedure)
- "I'm dizzy"
- "I can't sleep"
- "Cold and cough"

Examples of RADIOLOGY_RELATED (in-scope):
- "I have pain after my MRI yesterday" (post-procedure)
- "I'm having fever since the scan" (post-procedure)
- "I need to book a CT scan for my headache" (booking request)
- "What causes headaches?" (general question, not a complaint)
- "Is there parking?" (facility question)
- "Cold and cough" when answering "reason for chest X-ray" (booking context)

Return ONLY: "MEDICAL_EMERGENCY", "GENERAL_HEALTH", or "RADIOLOGY_RELATED"."""),
            ("human", "User input: {user_input}")
        ])
        
        try:
            health_response = llm_health.invoke(health_prompt.format_messages(user_input=user_input))
            health_classification = health_response.content.strip().upper()
            
            if "MEDICAL_EMERGENCY" in health_classification:
                # This is a medical emergency - direct to 911
                emergency_msg = AIMessage(
                    content=(
                        "This sounds like a medical emergency that requires immediate attention. "
                        "Please call 911 or go to the nearest emergency room right away.\n\n"
                        "I'm a radiology booking assistant and can only help with scheduling imaging exams. "
                        "Your safety is the top priority—please seek emergency medical care immediately."
                    )
                )
                return {
                    **state,
                    "messages": messages + [emergency_msg],
                    "resume_node": None,
                    "awaiting_continuation": False,
                    "done": True  # End conversation after emergency redirect
                }
            elif "GENERAL_HEALTH" in health_classification:
                # This is a general health complaint - provide out-of-scope message
                out_of_scope_msg = AIMessage(
                    content=(
                        "I'm a radiology booking assistant and can only help with scheduling imaging exams like MRI, CT, ultrasound, and X-rays. "
                        "For general health concerns or symptoms, please contact your primary care physician or visit an urgent care facility. "
                        "\n\nIf you need to book a radiology exam, I'm happy to help with that!"
                    )
                )
                return {
                    **state,
                    "messages": messages + [out_of_scope_msg],
                    "resume_node": None,
                    "awaiting_continuation": False
                }
        except Exception:
            # If LLM fails, continue with normal clarify agent
            pass
    
    # Only call clarify agent if we've confirmed this is NOT a specific exam selection
    clarify_agent = get_clarify_agent()
    workflow_context = {
        "workflow_id": workflow_id,
        "current_question": current_node,
        "slots": slots,
        "workflow_started": workflow_started,
        "messages": messages  # Pass conversation history
    }
    
    try:
        answer = clarify_agent.answer_question(user_input, workflow_context)
    except Exception as e:
        import traceback
        traceback.print_exc()
        answer = None
    
    # If ClarifyAgent returned empty (meaning it detected a specific exam selection),
    # don't add any message - the workflow should start via exam detection
    if not answer or answer.strip() == "":
        # This should have been caught by exam detection above, but if we're here,
        # just return state without adding a message
        return {
            **state,
            "resume_node": None,
            "awaiting_continuation": False
        }
    
    # SPECIAL CASE: If user asked about cost/pricing for a specific exam and no workflow started,
    # offer to book that exam after answering the question
    if not workflow_started:
        # Check if this was a pricing question
        pricing_keywords = ["cost", "price", "pricing", "how much", "expensive"]
        is_pricing_question = any(keyword in user_input.lower() for keyword in pricing_keywords)
        
        if is_pricing_question:
            # Try to detect which exam they asked about
            router = ExamRouter(use_llm=True)
            routing_result = router.route_exam(user_input)
            exam_code = routing_result.get("exam_code", None)
            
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
            
            # If we detected a specific exam, offer to book it
            if exam_code and exam_code in workflow_mapping:
                # Get exam name for user-friendly message
                registry = get_registry()
                workflow_id_temp = workflow_mapping[exam_code]
                workflow = registry.get_workflow(workflow_id_temp)
                exam_name = workflow.get("study", "this exam") if workflow else "this exam"
                
                # Add booking offer to the answer
                answer = answer + f"\n\nWould you like to book a {exam_name} exam?"
    
    # After getting the answer, check if the user's input was indicating they're done
    # and the answer is a generic "feel free to ask" type response
    # This catches cases where the LLM detection above didn't trigger but user wants to end
    if not workflow_started:
        answer_lower = answer.lower()
        is_generic_offer = (
            "feel free to ask" in answer_lower or
            "if you have any questions" in answer_lower or
            "i'm here to help" in answer_lower
        )
        
        user_lower = user_input.lower()
        looks_like_done = any(phrase in user_lower for phrase in [
            "no", "no thank", "no thanks", "thanks", "thank you", "that's all",
            "nothing else", "i'm good", "i don't need", "don't need anything",
            "sure, i don't", "sure i don't"
        ])
        
        # If user said something like "no thanks" and we're giving a generic offer, exit
        if looks_like_done and is_generic_offer:
            exit_msg = AIMessage(
                content="Thank you for contacting us. If you have any radiology-related questions in the future, feel free to ask!"
            )
            return {
                **state,
                "messages": messages + [exit_msg],
                "done": True,
                "awaiting_user": True
            }
    
    # Determine continuation prompt based on context
    continuation_text = ""
    
    if workflow_started and current_node:
        # We're in the middle of booking - offer to resume
        registry = get_registry()
        workflow = registry.get_workflow(workflow_id)
        exam_name = "the exam"
        if workflow:
            exam_name = workflow.get("study", "the exam")
        continuation_text = f"\n\nShall we continue with booking for {exam_name}?"
        
        # Save where to resume (bookmark)
        resume_node = current_node
        awaiting_continuation = True
    elif workflow_started and not current_node:
        # Booking started but no active question (maybe completed or waiting)
        continuation_text = ""  # No continuation prompt needed
        resume_node = None
        awaiting_continuation = False
    else:
        # No booking started - just offer general help
        continuation_text = ""  # No continuation prompt needed
        resume_node = None
        awaiting_continuation = False
    
    full_answer = answer + continuation_text
    
    # Add clarification answer to messages
    clarification_msg = AIMessage(content=full_answer)
    
    return {
        **state,
        "messages": messages + [clarification_msg],
        "resume_node": resume_node,  # Save where to resume (if in booking)
        "awaiting_continuation": awaiting_continuation  # Flag if waiting for continuation
    }


def resume_node(state: ConversationState, config: RunnableConfig) -> ConversationState:
    """
    Return to interrupted question after clarification.
    Mental model: Bookmark - restores exactly where we left off.
    
    If resume_node is set, restores it to current_node.
    If not set (e.g., interruption before booking), goes to decide to find next question.
    """
    resume_node_id = state.get("resume_node")
    
    if resume_node_id:
        # Restore the bookmarked question
        return {
            **state,
            "current_node": resume_node_id,
            "resume_node": None,  # Clear after use
            "intent": None,  # Reset intent
            "awaiting_continuation": False  # Clear continuation flag
        }
    
    # No resume node (interruption before booking started)
    # Just clear flags and let decide_node figure out what to do next
    return {
        **state,
        "intent": None,
        "awaiting_continuation": False
    }


def decide_node(state: ConversationState, config: RunnableConfig) -> ConversationState:
    """
    Decide what question to ask next (DETERMINISTIC - NO LLMs).
    Mental model: Checklist reviewer.
    
    Auto-processes system_flag nodes without user interaction.
    
    If no workflow_id, this means we're handling an interruption before booking.
    In that case, we should ask what the user needs help with.
    """
    workflow_id = state.get("workflow_id")
    slots = state.get("slots", {}).copy()
    current_node = state.get("current_node")
    messages = state.get("messages", [])
    
    if not workflow_id:
        # No workflow - user might be asking FAQ or starting booking
        # Check if last message is from user (interruption)
        last_msg = messages[-1] if messages else None
        if last_msg and isinstance(last_msg, HumanMessage):
            # User asked something - this should have been handled by clarify
            # But if we're here, maybe it's a greeting - ask what they need
            greeting_msg = AIMessage(
                content="Hello! How can I assist you today?"
            )
            return {
                **state,
                "messages": messages + [greeting_msg],
                "awaiting_user": True,
                "done": False
            }
        # No user message - just wait
        return {**state, "awaiting_user": True, "done": False}
    
    # Load workflow from registry
    registry = get_registry()
    workflow = registry.get_workflow(workflow_id)
    
    if not workflow:
        return {**state, "done": True, "handoff": True, "handoff_reason": "workflow_not_found"}
    
    questions = workflow.get("questions", {})
    entry_question = workflow.get("entry_question")
    
    # If no current node, start at entry
    if not current_node:
        next_node_id = entry_question
    else:
        # Get current question config
        current_question = questions.get(current_node)
        if not current_question:
            return {**state, "done": True, "handoff": True, "handoff_reason": "invalid_node"}
        
        # Check if current question is answered
        if current_question.get("answer_type") != "system_flag" and current_node not in slots:
            # Still need to answer current question
            next_node_id = current_node
        else:
            # Current question is answered, determine next node
            next_node_id = _determine_next_node(current_question, slots)
    
    # Auto-process system_flag nodes in a loop
    max_iterations = 10  # Prevent infinite loops
    iterations = 0
    while next_node_id and next_node_id != "end" and iterations < max_iterations:
        iterations += 1
        next_question = questions.get(next_node_id)
        
        if not next_question:
            break
        
        # Check if this is a system_flag node
        if next_question.get("answer_type") == "system_flag":
            # Auto-set the value
            value = next_question.get("value", {})
            if isinstance(value, dict):
                slots.update(value)
            else:
                slots[next_node_id] = value
            
            # Move to next node
            next_node_id = _determine_next_node(next_question, slots)
        else:
            # Found a real question that needs user input
            break
    
    # Check if we've reached the end
    if next_node_id == "end" or not next_node_id:
        # Don't mark as done yet - check for OOP expenses first
        # Set current_node to "end" to signal completion, but done will be set by workflow_complete_node
        return {**state, "current_node": "end", "slots": slots}
    
    # Check if next node is end node
    next_question = questions.get(next_node_id, {})
    if next_question.get("answer_type") == "none" or next_node_id == "end":
        # Don't mark as done yet - check for OOP expenses first
        # Set current_node to "end" to signal completion, but done will be set by workflow_complete_node
        return {**state, "current_node": "end", "slots": slots}
    
    return {**state, "current_node": next_node_id, "slots": slots}


def ask_node(state: ConversationState, config: RunnableConfig) -> ConversationState:
    """
    Ask exactly one question.
    Mental model: Voice of the system.
    
    Note: System_flag nodes should be handled by decide_node, not here.
    """
    workflow_id = state.get("workflow_id")
    current_node = state.get("current_node")
    messages = state.get("messages", [])
    
    if not workflow_id or not current_node:
        return state
    
    # Load workflow
    registry = get_registry()
    workflow = registry.get_workflow(workflow_id)
    if not workflow:
        return state
    
    questions = workflow.get("questions", {})
    question_config = questions.get(current_node)
    
    if not question_config:
        return state
    
    # Get question text
    question_text = question_config.get("question_text")
    if not question_text:
        # This shouldn't happen - system_flag nodes should be handled by decide
        print(f"[WARNING] ask_node: No question_text for node '{current_node}'")
        return state
    
    # Add question to messages (no additional context or explanations)
    new_message = AIMessage(content=question_text)
    
    return {**state, "messages": messages + [new_message]}


def workflow_complete_node(state: ConversationState, config: RunnableConfig) -> ConversationState:
    """
    Handle workflow completion.
    Checks for out-of-pocket expenses before confirming booking.
    Outputs final confirmation message.
    """
    workflow_id = state.get("workflow_id")
    messages = state.get("messages", [])
    current_node = state.get("current_node")
    
    # If workflow hasn't reached the end yet, don't process completion
    # (This might be called when awaiting OOP confirmation)
    if current_node and current_node != "end" and not state.get("awaiting_oop_confirmation", False):
        return state
    
    # Check for out-of-pocket expenses before confirming booking
    from agents import get_clarify_agent
    
    clarify_agent = get_clarify_agent()
    pricing_info = clarify_agent._get_exam_pricing_info(workflow_id)
    
    completion_messages = []
    
    # If pricing info exists, check for out-of-pocket expenses
    if pricing_info:
        pricing = pricing_info.get("pricing", {})
        insurance_estimate = pricing.get("insurance_estimate", {})
        
        # Check in-network out-of-pocket (use only in-network for OOP warning)
        in_network = insurance_estimate.get("in_network", {})
        typical_oop = in_network.get("typical_out_of_pocket", 0)
        
        if typical_oop > 0:
            # Check if we're already awaiting OOP confirmation
            if not state.get("awaiting_oop_confirmation", False):
                # Ask user to confirm out-of-pocket expense
                oop_message = (
                    f"There may be an out-of-pocket expense of approximately ${typical_oop:.0f} "
                    f"depending on your insurance coverage. Would that be okay?"
                )
                oop_msg = AIMessage(content=oop_message)
                
                # Set flag to await confirmation, don't mark as done yet
                # Keep current_node as "end" to signal workflow is complete, but done=False until user confirms
                return {
                    **state,
                    "messages": messages + [oop_msg],
                    "awaiting_oop_confirmation": True,
                    "awaiting_user": True,
                    "done": False,  # Explicitly set done=False - don't complete until user confirms
                    "current_node": "end"  # Keep as "end" to signal completion pending OOP confirmation
                }
            else:
                # We're awaiting confirmation - check user's response
                # Get last user message
                last_user_msg = None
                for msg in reversed(messages):
                    if isinstance(msg, HumanMessage):
                        last_user_msg = msg.content.lower().strip()
                        break
                
                if last_user_msg:
                    # Check if user is mentioning their insurance (e.g., "I have medicare", "but I have insurance")
                    insurance_indicators = ["medicare", "medicaid", "insurance", "covered", "have insurance", "my insurance", "i have"]
                    mentions_insurance = any(indicator in last_user_msg for indicator in insurance_indicators)
                    
                    # Check if this is a follow-up question about OOP expenses
                    # (e.g., "what does that mean?", "is that covered?", "can you explain?")
                    question_indicators = ["what", "why", "how", "explain", "mean", "covered", "insurance", "cost", "pay", "question", "tell me", "more"]
                    is_followup_question = any(indicator in last_user_msg for indicator in question_indicators) and len(last_user_msg.split()) > 2
                    
                    if mentions_insurance or is_followup_question:
                        # User is questioning the OOP expense or mentioning their insurance
                        # Provide detailed explanation using pricing catalog information
                        from agents import get_clarify_agent
                        clarify_agent = get_clarify_agent()
                        pricing_info = clarify_agent._get_exam_pricing_info(workflow_id)
                        
                        explanation_parts = []
                        explanation_parts.append("I understand you have insurance. However, this scan is not fully covered by your insurance.")
                        
                        if pricing_info:
                            insurance_estimate = pricing_info.get("pricing", {}).get("insurance_estimate", {})
                            in_network = insurance_estimate.get("in_network", {})
                            out_of_network = insurance_estimate.get("out_of_network", {})
                            
                            in_network_oop = in_network.get("typical_out_of_pocket", 0)
                            in_network_desc = in_network.get("description", "")
                            in_network_copay = in_network.get("copay_range", [])
                            in_network_coinsurance = in_network.get("coinsurance_percentage", 0)
                            
                            out_of_network_oop = out_of_network.get("typical_out_of_pocket", 0)
                            out_of_network_desc = out_of_network.get("description", "")
                            
                            # Build detailed explanation
                            if in_network_oop > 0:
                                explanation_parts.append(f"\n**In-Network Coverage:**")
                                explanation_parts.append(f"• Typical out-of-pocket: ${in_network_oop:.0f}")
                                if in_network_copay and in_network_copay[0] != in_network_copay[1]:
                                    explanation_parts.append(f"• Copay range: ${in_network_copay[0]:.0f} - ${in_network_copay[1]:.0f}")
                                elif in_network_copay and in_network_copay[0] > 0:
                                    explanation_parts.append(f"• Copay: ${in_network_copay[0]:.0f}")
                                if in_network_coinsurance > 0:
                                    explanation_parts.append(f"• Coinsurance: {in_network_coinsurance}%")
                                if in_network_desc:
                                    explanation_parts.append(f"• {in_network_desc}")
                            
                            if out_of_network_oop > 0:
                                explanation_parts.append(f"\n**Out-of-Network Coverage:**")
                                explanation_parts.append(f"• Typical out-of-pocket: ${out_of_network_oop:.0f}")
                                if out_of_network_desc:
                                    explanation_parts.append(f"• {out_of_network_desc}")
                            
                            # Add common requirements
                            insurance_coverage = pricing_info.get("insurance_coverage", {})
                            common_requirements = insurance_coverage.get("common_requirements", [])
                            if common_requirements:
                                explanation_parts.append(f"\n**Note:** {', '.join(common_requirements)}.")
                        
                        explanation_parts.append(f"\nThe estimated out-of-pocket expense of approximately ${typical_oop:.0f} may apply depending on your specific insurance plan, deductible, and whether we are in-network with your provider.")
                        explanation_parts.append("Would you like to proceed with the booking?")
                        
                        explanation_message = "\n".join(explanation_parts)
                        explanation_msg = AIMessage(content=explanation_message)
                        
                        return {
                            **state,
                            "messages": messages + [explanation_msg],
                            "awaiting_oop_confirmation": True,  # Keep flag set
                            "awaiting_user": True
                        }
                    
                    # Check if user confirmed (yes, ok, okay, sure, proceed, etc.)
                    confirmation_phrases = ["yes", "ok", "okay", "sure", "fine", "alright", "yep", "yeah", "yup", "absolutely", "definitely", "correct", "right", "agreed", "proceed", "continue", "go ahead", "confirm"]
                    is_confirmed = any(phrase in last_user_msg for phrase in confirmation_phrases)
                    
                    # Check if user declined (no, nope, nah, etc.)
                    decline_phrases = ["no", "nope", "nah", "not", "don't", "cannot", "can't", "won't", "refuse"]
                    is_declined = any(phrase in last_user_msg for phrase in decline_phrases)
                    
                    if is_confirmed:
                        # User confirmed - proceed with completion
                        registry = get_registry()
                        workflow = registry.get_workflow(workflow_id)
                        end_text = "Thank you. We have all the required information to proceed."
                        
                        if workflow:
                            end_cfg = workflow.get("questions", {}).get("end", {})
                            end_text = end_cfg.get("question_text", end_text)
                        
                        completion_msg = AIMessage(content=end_text)
                        return {
                            **state,
                            "messages": messages + [completion_msg],
                            "done": True,
                            "awaiting_oop_confirmation": False,
                            "current_node": None
                        }
                    elif is_declined:
                        # User declined - suggest checking with insurance provider
                        decline_message = (
                            "I understand. I'd recommend checking with your insurance provider to confirm "
                            "your coverage and out-of-pocket expenses for this scan. Would you like to proceed "
                            "with the booking, or would you prefer to check with your insurance first?"
                        )
                        decline_msg = AIMessage(content=decline_message)
                        return {
                            **state,
                            "messages": messages + [decline_msg],
                            "awaiting_oop_confirmation": True,  # Still awaiting confirmation
                            "awaiting_user": True
                        }
                    else:
                        # User response unclear - ask again
                        oop_message = (
                            f"There may be an out-of-pocket expense of approximately ${typical_oop:.0f} "
                            f"depending on your insurance coverage. Would that be okay?"
                        )
                        oop_msg = AIMessage(content=oop_message)
                        return {
                            **state,
                            "messages": messages + [oop_msg],
                            "awaiting_oop_confirmation": True,
                            "awaiting_user": True
                        }
    
    # No out-of-pocket expense or already confirmed - proceed with normal completion
    # Get end message from workflow
    registry = get_registry()
    workflow = registry.get_workflow(workflow_id)
    end_text = "Thank you. We have all the required information to proceed."
    
    if workflow:
        end_cfg = workflow.get("questions", {}).get("end", {})
        end_text = end_cfg.get("question_text", end_text)
    
    completion_msg = AIMessage(content=end_text)
    
    return {
        **state,
        "messages": messages + [completion_msg],
        "done": True,
        "awaiting_oop_confirmation": False,
        "current_node": None  # Clear node
    }


def wait_for_user_node(state: ConversationState, config: RunnableConfig) -> ConversationState:
    """
    CRITICAL NODE: Marks that system is waiting for user input.
    This is what enforces the turn boundary.
    
    After this node, the graph MUST end.
    """
    return {
        **state,
        "awaiting_user": True,
        "intent": None  # Reset intent for next turn
    }


# ============================================================================
# ROUTING FUNCTIONS
# ============================================================================

def route_entry(state: ConversationState) -> Literal["detect_intent", "decide", "workflow_complete"]:
    """
    Route from entry based on whether we have user input to process.
    
    Logic:
    - If awaiting OOP confirmation and user provided input → workflow_complete (handle confirmation)
    - If last message is from user → detect_intent (process user input)
    - Otherwise → decide (system starting or continuing)
    
    This allows interruptions before booking to be handled via detect_intent → clarify.
    """
    messages = state.get("messages", [])
    awaiting_oop = state.get("awaiting_oop_confirmation", False)
    
    # Check if last message is from user
    has_user_input = False
    if messages:
        from langchain_core.messages import HumanMessage
        last_msg = messages[-1]
        has_user_input = isinstance(last_msg, HumanMessage)
    
    # If awaiting OOP confirmation and user provided input
    if awaiting_oop and has_user_input:
        # Check if it's a follow-up question (should go through clarify first)
        last_msg = messages[-1] if messages else None
        if last_msg and isinstance(last_msg, HumanMessage):
            user_input_lower = last_msg.content.lower()
            question_indicators = ["what", "why", "how", "explain", "mean", "covered", "insurance", "cost", "pay", "question", "tell me", "more"]
            is_followup_question = any(indicator in user_input_lower for indicator in question_indicators) and len(user_input_lower.split()) > 2
            
            if is_followup_question:
                # It's a follow-up question - route through detect_intent → clarify
                return "detect_intent"
        
        # Otherwise, it's likely a confirmation - route to workflow_complete
        return "workflow_complete"
    
    # If user provided input, always route to detect_intent (even if no current_node)
    # This allows interruptions before booking to work
    if has_user_input:
        return "detect_intent"
    else:
        return "decide"


def route_intent(state: ConversationState) -> Literal["clarify", "parse", "resume", "human_handoff", "wait_for_user"]:
    """Route based on detected intent."""
    intent = state.get("intent", "answer")
    done = state.get("done", False)
    awaiting_oop = state.get("awaiting_oop_confirmation", False)
    
    # If awaiting OOP confirmation and user has a question (interruption), allow clarify
    # This lets users ask follow-up questions about OOP expenses
    if awaiting_oop and intent == "interruption":
        return "clarify"
    
    # If flow is done (e.g., user indicated no more questions), exit
    if done:
        return "wait_for_user"
    
    if intent == "interruption":
        return "clarify"
    elif intent == "escalation":
        return "human_handoff"  # Escalation goes directly to handoff
    elif intent == "continuation":
        return "resume"
    else:
        return "parse"  # Default to parse for "answer"


def route_handoff(state: ConversationState) -> Literal["human_handoff", "decide"]:
    """Route based on handoff decision."""
    if state.get("handoff", False):
        return "human_handoff"
    else:
        return "decide"


def route_completion(state: ConversationState) -> Literal["workflow_complete", "ask"]:
    """Route based on whether workflow is done."""
    # If awaiting OOP confirmation, always route to workflow_complete
    # (it will handle asking the question or processing the user's response)
    awaiting_oop = state.get("awaiting_oop_confirmation", False)
    if awaiting_oop:
        return "workflow_complete"
    
    # Check if workflow is complete (current_node is "end" or done flag is set)
    current_node = state.get("current_node")
    if current_node == "end" or state.get("done", False):
        # Workflow is complete - route to workflow_complete to check for OOP and finalize
        return "workflow_complete"
    else:
        return "ask"


# ============================================================================
# GRAPH CONSTRUCTION
# ============================================================================

# Create the single unified graph
graph = StateGraph(ConversationState)

# Add all nodes
graph.add_node("entry_router", entry_router)
graph.add_node("detect_intent", detect_intent_node)
graph.add_node("parse", parse_node)
graph.add_node("validate", validate_node)
graph.add_node("handoff_decision", handoff_decision_node)
graph.add_node("human_handoff", human_handoff_node)
graph.add_node("clarify", clarify_node)
graph.add_node("resume", resume_node)
graph.add_node("decide", decide_node)
graph.add_node("ask", ask_node)
graph.add_node("workflow_complete", workflow_complete_node)
graph.add_node("wait_for_user", wait_for_user_node)

# Set entry point
graph.set_entry_point("entry_router")

# Entry router branches
graph.add_conditional_edges(
    "entry_router",
    route_entry,
    {
        "detect_intent": "detect_intent",
        "decide": "decide",
        "workflow_complete": "workflow_complete"
    }
)

# Intent detection branches
graph.add_conditional_edges(
    "detect_intent",
    route_intent,
    {
        "clarify": "clarify",
        "parse": "parse",
        "resume": "resume",
        "human_handoff": "human_handoff",
        "wait_for_user": "wait_for_user"
    }
)

# Clarification path: clarify -> decide (if workflow set) or wait_for_user (if FAQ)
# If clarify_node detects/selects a specific exam, it sets workflow_id and routes to decide
# Otherwise, it routes to wait_for_user to end the turn
def route_after_clarify(state: ConversationState) -> Literal["decide", "wait_for_user", "workflow_complete"]:
    """
    Route after clarify_node.
    
    If clarify_node set a workflow_id (specific exam detected or selected), route to decide to start workflow.
    If awaiting OOP confirmation, route back to workflow_complete to continue OOP confirmation flow.
    Otherwise, route to wait_for_user to end the turn.
    """
    workflow_id = state.get("workflow_id")
    workflow_started = state.get("workflow_started", False)
    current_node = state.get("current_node")
    awaiting_oop = state.get("awaiting_oop_confirmation", False)
    
    # If awaiting OOP confirmation, route back to workflow_complete to continue the confirmation flow
    if awaiting_oop:
        return "workflow_complete"
    
    # If workflow was just set by clarify_node (exam selected from list), continue to decide in same turn
    if workflow_id and workflow_started and not current_node:
        return "decide"
    else:
        # Normal clarification - wait for user response
        return "wait_for_user"

graph.add_conditional_edges(
    "clarify",
    route_after_clarify,
    {
        "decide": "decide",
        "wait_for_user": "wait_for_user",
        "workflow_complete": "workflow_complete"
    }
)
# After user confirms, detect_intent routes to resume
# Resume then asks the question
graph.add_edge("resume", "ask")

# Answer path: parse -> validate -> handoff_decision
graph.add_edge("parse", "validate")
graph.add_edge("validate", "handoff_decision")

# Handoff decision branches
graph.add_conditional_edges(
    "handoff_decision",
    route_handoff,
    {
        "human_handoff": "human_handoff",
        "decide": "decide"
    }
)

# Handoff goes to wait then end
graph.add_edge("human_handoff", "wait_for_user")

# Decide branches based on completion
graph.add_conditional_edges(
    "decide",
    route_completion,
    {
        "workflow_complete": "workflow_complete",
        "ask": "ask"
    }
)

# Workflow complete goes to wait then end
graph.add_edge("workflow_complete", "wait_for_user")

# Ask goes to wait then end
graph.add_edge("ask", "wait_for_user")

# CRITICAL: wait_for_user ALWAYS ends the graph
graph.add_edge("wait_for_user", END)

# Compile the graph
conversation_app = graph.compile()
