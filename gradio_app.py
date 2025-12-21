"""
Gradio Chat Interface for OLIVIA V2 - Radiology Booking Assistant

Modern web-based chat interface using Gradio that connects to OLIVIA V2's
LLM-based intent classification system.
"""

import os
import uuid
import gradio as gr
from datetime import datetime

# Import OLIVIA V2 main conversation function
try:
    from main import run_conversation, initialize_system, _conversation_states
    print("✓ OLIVIA V2 system imported successfully")
    
    # Initialize the system
    registry, router, conversation_app = initialize_system()
    print("✓ OLIVIA V2 system initialized")
    
except Exception as e:
    print(f"✗ Error importing OLIVIA V2: {e}")
    import traceback
    traceback.print_exc()
    raise


# Session management: Store thread_id per Gradio session
session_threads = {}


def get_or_create_thread_id(session_id: str = None) -> str:
    """Get or create a thread ID for a session."""
    if session_id is None:
        session_id = "default"
    
    if session_id not in session_threads:
        session_threads[session_id] = str(uuid.uuid4())
        print(f"Created new thread: {session_threads[session_id]} for session: {session_id}")
    
    return session_threads[session_id]


def clear_session(session_id: str = None):
    """Clear a session's conversation state."""
    if session_id is None:
        session_id = "default"
    
    thread_id = session_threads.get(session_id)
    if thread_id and thread_id in _conversation_states:
        del _conversation_states[thread_id]
        print(f"Cleared state for thread: {thread_id}")
    
    # Create new thread for next conversation
    if session_id in session_threads:
        del session_threads[session_id]


def format_response(response_text: str) -> str:
    """Format the response text for better display."""
    # Already formatted by the system, just return as-is
    return response_text


def process_message(message: str, history: list, session_id: str = "default") -> tuple:
    """
    Process a user message and return the updated history.
    
    Args:
        message: User's message string
        history: List of [user_msg, bot_msg] tuples
        session_id: Session identifier for thread management
    
    Returns:
        Tuple of (updated_history, empty_string_for_textbox)
    """
    if not message or not message.strip():
        return history, ""
    
    # Get or create thread ID for this session
    thread_id = get_or_create_thread_id(session_id)
    
    try:
        # Run the conversation
        print(f"\n{'='*80}")
        print(f"[{datetime.now().strftime('%H:%M:%S')}] User: {message}")
        print(f"Thread ID: {thread_id}")
        
        result = run_conversation(message.strip(), thread_id)
        
        # Extract response
        response = result.get("response", "")
        state = result.get("state", {})
        
        # Log state info
        workflow_id = state.get("workflow_id")
        workflow_started = state.get("workflow_started", False)
        done = state.get("done", False)
        handoff = state.get("handoff", False)
        
        print(f"[{datetime.now().strftime('%H:%M:%S')}] OLIVIA: {response[:100]}...")
        print(f"Status: workflow={workflow_id}, started={workflow_started}, done={done}, handoff={handoff}")
        print(f"{'='*80}\n")
        
        # Format and add to history
        formatted_response = format_response(response)
        
        # Add to history (Gradio format: list of [user, bot] pairs)
        if history is None:
            history = []
        
        history.append([message, formatted_response])
        
        return history, ""
        
    except Exception as e:
        import traceback
        error_details = traceback.format_exc()
        error_msg = f"❌ Error: {str(e)}\n\nPlease try again or restart the conversation."
        
        print(f"\n{'='*80}")
        print(f"ERROR in process_message:")
        print(error_details)
        print(f"{'='*80}\n")
        
        if history is None:
            history = []
        history.append([message, error_msg])
        
        return history, ""


def create_chat_interface():
    """Create and configure the Gradio chat interface."""
    
    # Custom CSS for better styling
    custom_css = """
    .gradio-container {
        font-family: 'Inter', sans-serif;
    }
    .header {
        text-align: center;
        padding: 20px;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 10px;
        margin-bottom: 20px;
    }
    .header h1 {
        color: white;
        margin: 0;
        font-size: 2.5em;
        font-weight: 700;
    }
    .header p {
        color: rgba(255, 255, 255, 0.9);
        margin: 10px 0 0 0;
        font-size: 1.1em;
    }
    .info-box {
        background: #f8f9fa;
        border-left: 4px solid #667eea;
        padding: 15px;
        border-radius: 5px;
        margin: 10px 0;
    }
    """
    
    with gr.Blocks(title="OLIVIA V2 - Radiology Booking Assistant", css=custom_css, theme=gr.themes.Soft()) as demo:
        
        # Header
        gr.HTML("""
            <div class="header">
                <h1>🏥 OLIVIA V2</h1>
                <p>AI-Powered Radiology Booking Assistant</p>
            </div>
        """)
        
        # Info section
        with gr.Accordion("ℹ️ About OLIVIA", open=False):
            gr.Markdown("""
            ### Welcome to OLIVIA V2!
            
            OLIVIA is your intelligent assistant for radiology appointment booking. I can help you with:
            
            ✅ **Booking appointments** for various radiology exams (MRI, CT, Ultrasound, X-Ray, etc.)
            
            ✅ **Answering questions** about procedures, costs, and preparation
            
            ✅ **Handling interruptions** - Ask questions anytime during the booking process
            
            ✅ **Understanding natural language** - No need for specific keywords, just ask naturally!
            
            #### Supported Exams:
            - MRI (Brain, etc.)
            - CT Scans (Abdomen, etc.)
            - Ultrasound (Abdomen, Pelvic, Pregnancy)
            - X-Ray (Chest, etc.)
            - PET Scan, Bone Scan, Thyroid Scan, Mammography
            
            #### Example Questions:
            - "What is the cost of an MRI Brain?"
            - "I want to book an ultrasound"
            - "Tell me about mammography preparation"
            - "Is parking available at your facility?"
            
            **Note:** This is powered by LLM-based intent classification - I understand your intent, not just keywords!
            """)
        
        # Session ID (hidden, used for thread management)
        session_id = gr.State(value=str(uuid.uuid4()))
        
        # Chat interface
        chatbot = gr.Chatbot(
            label="Chat with OLIVIA",
            height=500,
            show_label=True,
            avatar_images=(None, "🤖"),
            bubble_full_width=False,
            show_copy_button=True
        )
        
        # Input area
        with gr.Row():
            msg = gr.Textbox(
                label="Your Message",
                placeholder="Type your message here... (Press Enter to send)",
                scale=4,
                show_label=False,
                lines=1
            )
            submit_btn = gr.Button("📤 Send", variant="primary", scale=1)
        
        # Control buttons
        with gr.Row():
            clear_btn = gr.Button("🗑️ Clear Chat", variant="secondary", scale=1)
            restart_btn = gr.Button("🔄 New Conversation", variant="secondary", scale=1)
        
        # Footer
        gr.Markdown("""
        ---
        <div style="text-align: center; color: #666; font-size: 0.9em;">
            <p>🔒 Your conversations are secure and private</p>
            <p>Powered by LangGraph + OpenAI GPT-4 | Built with ❤️ for better healthcare access</p>
        </div>
        """)
        
        # Event handlers
        def respond(message, chat_history, sess_id):
            """Handle message submission."""
            return process_message(message, chat_history, sess_id)
        
        def clear_chat():
            """Clear the chat display."""
            return []
        
        def restart_conversation(sess_id):
            """Start a completely new conversation."""
            clear_session(sess_id)
            new_sess_id = str(uuid.uuid4())
            return [], new_sess_id
        
        # Connect events
        msg.submit(respond, inputs=[msg, chatbot, session_id], outputs=[chatbot, msg])
        submit_btn.click(respond, inputs=[msg, chatbot, session_id], outputs=[chatbot, msg])
        clear_btn.click(clear_chat, outputs=[chatbot])
        restart_btn.click(restart_conversation, inputs=[session_id], outputs=[chatbot, session_id])
    
    return demo


def main():
    """Launch the Gradio interface."""
    print("\n" + "="*80)
    print("🚀 Starting OLIVIA V2 Gradio Interface")
    print("="*80)
    print("\n✓ System initialized successfully")
    print(f"✓ LangSmith monitoring: {os.getenv('LANGCHAIN_TRACING_V2', 'disabled')}")
    print("\n📍 The interface will open in your browser automatically")
    print("📍 If not, navigate to: http://localhost:7860")
    print("\n" + "="*80 + "\n")
    
    # Get configuration from environment
    server_port = int(os.getenv("GRADIO_SERVER_PORT", "7860"))
    share_link = os.getenv("GRADIO_SHARE", "false").lower() == "true"
    
    # Create and launch the interface
    demo = create_chat_interface()
    demo.launch(
        server_name="0.0.0.0",  # Allow external connections
        server_port=server_port,
        share=share_link,  # Set GRADIO_SHARE=true for public link
        show_error=True,
        show_api=False,
        favicon_emoji="🏥"
    )


if __name__ == "__main__":
    main()
