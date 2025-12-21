# Olivia V2 Architecture Documentation

## Overview
Deterministic LangGraph-based radiology assistant with LLM-powered natural language interpretation and human handoff mechanisms.

---

## Nodes

### entry_router
**Purpose:** Routes incoming requests based on user input and workflow state.
**Example:** User says "I want to book an MRI" → routes to `detect_intent`

### detect_intent
**Purpose:** Classifies user input as answer, interruption, escalation, or continuation.
**Example:** User says "What does fasting mean?" during workflow → classifies as "interruption"

### parse
**Purpose:** Extracts structured data from natural language using LLM.
**Example:** User says "35 years old" → extracts `{"age": 35}`

### validate
**Purpose:** Validates extracted data against workflow rules and checks for escalation flags.
**Example:** Age 35 extracted → validates within range (0-120), proceeds to next question

### handoff_decision
**Purpose:** Determines if human handoff is needed based on confidence, symptoms, or workflow flags.
**Example:** User says "I'm in severe pain" → triggers handoff with reason "medical_symptom"

### human_handoff
**Purpose:** Terminal node that transfers conversation to human agent with context.
**Example:** Handoff triggered → sends message "I'm connecting you with a staff member..."

### clarify
**Purpose:** Answers user questions without modifying workflow state, detects exam selections.
**Example:** User asks "What is the cost?" → responds with pricing info from catalog

### resume
**Purpose:** Returns to the exact question that was interrupted by clarification.
**Example:** After answering "Why do I need to fast?", resumes asking the fasting question

### decide
**Purpose:** Determines next workflow question based on collected slots and workflow JSON.
**Example:** Age and gender collected → decides to ask pregnancy screening question

### ask
**Purpose:** Asks exactly one question selected by decide node.
**Example:** Decides to ask age → outputs "What is the patient's age?"

### workflow_complete
**Purpose:** Handles workflow completion, checks for OOP expenses, and requests confirmation.
**Example:** All questions answered → checks OOP, asks "There may be an out-of-pocket expense of $240. Would that be okay?"

### wait_for_user
**Purpose:** Marks turn boundary and ends the graph, waiting for next user input.
**Example:** Question asked → graph ends, waits for user response

---

## Edges

### Direct Edges (Always taken)

**__start__ → entry_router**
- **Purpose:** Entry point of the graph.
- **Example:** Conversation begins → always starts at entry_router

**parse → validate**
- **Purpose:** Always validate extracted data before proceeding.
- **Example:** Age extracted → always validates before storing

**validate → handoff_decision**
- **Purpose:** Always check for handoff after validation.
- **Example:** Data validated → checks if handoff needed

**resume → ask**
- **Purpose:** After resuming, always ask the interrupted question.
- **Example:** Resuming from clarification → asks the question that was interrupted

**ask → wait_for_user**
- **Purpose:** After asking, always wait for user response.
- **Example:** Question asked → ends turn, waits for user

**workflow_complete → wait_for_user**
- **Purpose:** After completion/OOP handling, always wait for user.
- **Example:** OOP question asked → ends turn, waits for confirmation

**human_handoff → wait_for_user**
- **Purpose:** After handoff, always wait for user.
- **Example:** Handoff message sent → ends turn

**wait_for_user → __end__**
- **Purpose:** Always ends the graph after waiting.
- **Example:** Turn complete → graph terminates

---

### Conditional Edges (Route based on state)

**entry_router → detect_intent | decide | workflow_complete**
- **Purpose:** Route based on whether user provided input or awaiting OOP confirmation.
- **Example:** User says "yes" while awaiting OOP → routes to `workflow_complete`

**detect_intent → clarify | parse | resume | human_handoff | wait_for_user**
- **Purpose:** Route based on detected intent (interruption, answer, continuation, escalation, done).
- **Example:** Intent is "interruption" → routes to `clarify`

**clarify → decide | wait_for_user | workflow_complete**
- **Purpose:** Route based on whether exam was selected, awaiting OOP, or just FAQ.
- **Example:** User selects "MRI Brain" from list → routes to `decide` to start workflow

**handoff_decision → human_handoff | decide**
- **Purpose:** Route based on whether handoff is needed.
- **Example:** Handoff flag set → routes to `human_handoff`, otherwise to `decide`

**decide → workflow_complete | ask**
- **Purpose:** Route based on whether workflow is complete or more questions remain.
- **Example:** Current node is "end" → routes to `workflow_complete`, otherwise to `ask`

---

## Key Design Principles

1. **One Turn = One Graph Invocation:** Each user message triggers a single graph execution that ends at `wait_for_user`
2. **Deterministic Control:** Workflow JSON defines all flow logic; LLMs only interpret language
3. **State Preservation:** Conversation state persists between turns via external state management
4. **Safe Escalation:** Multiple handoff triggers (low confidence, symptoms, workflow flags)
5. **Context Awareness:** Nodes use conversation history and workflow context for decisions

---

## State Flow Example

**Scenario:** User books MRI Brain, answers questions, encounters OOP expense

1. `entry_router` → User input detected → `detect_intent`
2. `detect_intent` → Intent: "answer" → `parse`
3. `parse` → Extracts exam: "MRI Brain" → `validate`
4. `validate` → Valid → `handoff_decision`
5. `handoff_decision` → No handoff → `decide`
6. `decide` → More questions → `ask`
7. `ask` → "What is the patient's age?" → `wait_for_user`
8. [User responds: "35"]
9. `entry_router` → User input → `detect_intent`
10. `detect_intent` → Intent: "answer" → `parse`
11. `parse` → Extracts age: 35 → `validate`
12. `validate` → Valid → `handoff_decision`
13. `handoff_decision` → No handoff → `decide`
14. `decide` → Workflow complete (current_node="end") → `workflow_complete`
15. `workflow_complete` → OOP > 0 → Asks OOP question → `wait_for_user`
16. [User responds: "But I have medicare"]
17. `entry_router` → Awaiting OOP + user input → `workflow_complete`
18. `workflow_complete` → Detects insurance mention → Provides detailed explanation → `wait_for_user`
