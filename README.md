# Radiology Appointment Booking System

A LangGraph-based radiology appointment booking system built in a Jupyter notebook.

## Setup

1. **Virtual Environment**: A virtual environment has been created at `venv/`

2. **Activate the environment**:
   ```bash
   source venv/bin/activate
   ```

3. **Jupyter Kernel**: The kernel `radiology_booking` has been registered. 
   - In your notebook, select the kernel: **Python (radiology_booking)**
   - Or use the kernel selector in Jupyter/VSCode/Cursor

## Environment Variables

Before running the system, make sure to set the following in your `.env` file:

### Required
- `ANTHROPIC_API_KEY`: Your Anthropic API key for Claude
- `OPENAI_API_KEY`: Your OpenAI API key for GPT models

### Optional - LangSmith Monitoring
- `LANGSMITH_API_KEY`: Your LangSmith API key (for monitoring and tracing)
- `LANGSMITH_TRACING_V2`: Set to `true` to enable tracing (default: `false`)
- `LANGSMITH_PROJECT`: Project name in LangSmith (default: `Olivia2`)

## Usage

### Interactive CLI
Run the interactive command-line interface:
```bash
python3 main.py
```

### LangSmith Monitoring
The system includes comprehensive LangSmith integration for monitoring and tracing:

**View Statistics:**
```bash
python3 langsmith_utils.py stats
```

**Test Connection:**
```bash
python3 langsmith_utils.py test
```

**Enable/Disable Tracing:**
```bash
python3 langsmith_utils.py enable   # Enable tracing
python3 langsmith_utils.py disable  # Disable tracing
```

**View Traces:**
Visit [LangSmith Dashboard](https://smith.langchain.com/) to see detailed traces of all conversations, including:
- User inputs and system responses
- Workflow progression and state changes
- Agent decisions (intent detection, parsing, validation)
- Handoff events and reasons
- Performance metrics and timing

## Features

### Core System
- **Workflow Runtime**: Deterministic control plane using LangGraph (turn-based)
- **Exam Router**: Routes user requests to appropriate workflows
- **Agentic Components**: Intent detection, parsing, and clarification agents
- **Workflow Registry**: Data-driven workflow definitions (JSON-based)
- **State Management**: Persistent conversation state with slot filling
- **Pricing & Insurance**: Intelligent clarification system with catalog-based answers

### Monitoring & Observability
- **LangSmith Integration**: Full tracing of conversations and agent decisions
- **Handoff Logging**: Track when and why human intervention is needed
- **Performance Monitoring**: Measure response times and system efficiency
- **Feedback Collection**: Capture user satisfaction and system quality

### Supported Radiology Procedures (10 Workflows)

**Ultrasound (3):**
- Ultrasound - Abdomen, Pelvic, Pregnancy

**CT & MRI (2):**
- MRI Brain, CT Scan Abdomen

**Other Imaging (5):**
- Mammography, X-Ray Chest, Bone Scan, Thyroid Scan, PET Scan

### Intelligent Routing
- **Greeting Detection**: Recognizes casual greetings vs. specific requests
- **Smart Routing**: Routes to correct workflow based on exam mentioned
- **Smart Suggestions**: Partial requests (e.g., "MRI") intelligently suggest specific exam (e.g., "MRI - Brain")
- **Unrecognized Exam Handling**: Detects unavailable exams, lists available options
- **Natural Start**: "Hello! How can I help you?" for greetings
- **Direct Routing**: Skips greeting if user specifies exam directly

### Clarification Features
- **Insurance-First Pricing**: Prioritizes insurance/bulk billing info over self-pay rates
- **Pricing Information**: Answers cost questions from pricing catalog
- **Insurance Coverage**: Details about coverage, copays, and requirements
- **Payment Options**: Information about HSA/FSA, payment plans, discounts
- **Catalog-Based**: Fast, consistent answers without LLM calls
- **Continuation Confirmation**: After clarification, asks if user wants to continue (natural flow)

## Project Structure

```
OliviaV2/
├── main.py                      # Main entry point & conversation orchestrator
├── workflow_runtime.py          # LangGraph workflow execution engine
├── workflow_registry.py         # Workflow definition loader
├── agents.py                    # Agentic components (parse, clarify, intent)
├── state.py                     # Conversation state definition
├── exam_router.py               # Exam routing logic
├── langsmith_integration.py     # LangSmith monitoring integration
├── langsmith_utils.py           # LangSmith CLI utilities
├── workflows/                   # Workflow definitions (JSON)
│   └── ultrasound_abdomen.json # Example workflow
├── test_enum_extraction.py      # Unit tests
├── venv/                        # Virtual environment
├── requirements.txt             # Python dependencies
├── .env                         # Environment variables (not in git)
└── README.md                    # This file
```

## Architecture

OLIVIA V2 uses a **turn-based, single-graph architecture** with three planes:

1. **Control Plane (Deterministic)**: Single LangGraph managing all workflow logic
2. **Interpretation Plane (Agentic)**: LLM-powered parsing and understanding
3. **Monitoring Plane**: LangSmith tracing and analytics

### Core Principle

**One graph.invoke() = One conversational turn**

The system asks one question, then stops and waits for user input. This is enforced by the `wait_for_user` node that creates explicit turn boundaries.

### Key Design Principles
- **Turn-Based Execution**: One invoke per conversational exchange
- **Workflows are Data**: Defined in JSON, not code
- **Deterministic Control**: Workflow logic is rule-based and predictable
- **Agentic Interpretation**: Natural language understanding uses LLMs
- **Explicit Wait Points**: System always stops after asking a question
- **Full Traceability**: Every decision and state change is logged

### Architecture Benefits
- ✅ Clean LangSmith traces (one trace per turn)
- ✅ Voice/IVR safe (never asks multiple questions)
- ✅ Easy to understand and debug
- ✅ Supports clarifications without breaking flow
- ✅ Auto-processes internal state changes


