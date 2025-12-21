# 🏥 OLIVIA V2 - Gradio Web UI Guide

## 🚀 Quick Start

### Launch the UI (3 ways)

**Method 1: Quick Launch Script (Recommended)**
```bash
./start_ui.sh
```

**Method 2: Direct Python**
```bash
source venv/bin/activate
python gradio_app.py
```

**Method 3: Custom Port**
```bash
GRADIO_SERVER_PORT=8080 python gradio_app.py
```

Then open your browser to: **http://localhost:7860**

---

## ✨ Features

### 🎨 Beautiful Interface
- Modern gradient header design
- Clean chat bubbles with avatars
- Responsive layout (works on mobile!)
- Dark/Light theme support

### 💬 Smart Conversation
- **LLM-Powered Understanding** - No keywords needed, just natural language
- **Context Awareness** - Remembers your conversation history
- **Interrupt Anytime** - Ask questions during booking flow
- **Multi-User Support** - Each browser session gets its own thread

### 🔧 User Controls
- **📤 Send Button** - Submit messages (or press Enter)
- **🗑️ Clear Chat** - Remove conversation display
- **🔄 New Conversation** - Start completely fresh
- **Select & Copy** - Select any text to copy responses

---

## 💡 Example Usage

### Scenario 1: Direct Booking
```
👤 User: I want to book an MRI Brain scan

🤖 OLIVIA: What is the patient's age?

👤 User: 35

🤖 OLIVIA: Is the patient male or female?

👤 User: Male

🤖 OLIVIA: [Continues with booking questions...]
```

### Scenario 2: Question First
```
👤 User: What is the cost of an ultrasound?

🤖 OLIVIA: [Provides detailed pricing information]
           Would you like to book an ultrasound appointment?

👤 User: Yes please

🤖 OLIVIA: Great! What is the patient's age?
```

### Scenario 3: Mid-Booking Interruption
```
🤖 OLIVIA: What is the patient's age?

👤 User: Wait, is there parking at your facility?

🤖 OLIVIA: [Answers parking question]
           Now, what is the patient's age?

👤 User: 28

🤖 OLIVIA: [Continues booking...]
```

### Scenario 4: Natural Language Variations
```
# All these work equally well:
👤 "Tell me the MRI Brain price"
👤 "How much does an MRI cost?"
👤 "What's the cost for MRI?"
👤 "Cost of brain MRI?"

# No keywords required - LLM understands intent!
```

---

## 🎯 Supported Exams

The UI supports all OLIVIA V2 workflows:

- **MRI** - Brain and more
- **CT Scan** - Abdomen and more
- **Ultrasound** - Abdomen, Pelvic, Pregnancy
- **X-Ray** - Chest and more
- **PET Scan** - Full body imaging
- **Bone Scan** - Skeletal imaging
- **Thyroid Scan** - Thyroid evaluation
- **Mammography** - Breast screening

---

## ⚙️ Configuration

### Environment Variables

Create a `.env` file with:

```bash
# Required
OPENAI_API_KEY=your_openai_api_key_here

# Optional - LangSmith Monitoring
LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=your_langsmith_key_here
LANGCHAIN_PROJECT=olivia-v2

# Optional - Gradio Settings
GRADIO_SERVER_PORT=7860  # Default port
GRADIO_SHARE=false        # Set to 'true' for public link
```

### Custom Port

To run on a different port:
```bash
GRADIO_SERVER_PORT=8080 python gradio_app.py
```

### Public Access

To create a public shareable link:
```bash
GRADIO_SHARE=true python gradio_app.py
```

---

## 🔍 Technical Details

### Architecture
- **Frontend**: Gradio 4.0+ with custom CSS
- **Backend**: Direct integration with `main.py` → `run_conversation()`
- **Session Management**: UUID-based thread IDs per browser session
- **State Storage**: In-memory conversation states in `_conversation_states`

### Session Management
Each browser session gets a unique `session_id` that maps to a `thread_id`:
- Sessions persist across page refreshes
- "New Conversation" button creates a fresh thread
- Multiple users can use the UI simultaneously

### Error Handling
- Graceful error messages
- Full stack traces in logs for debugging
- Automatic retry suggestions

---

## 🐛 Troubleshooting

### UI won't start
```bash
# Check if port is in use
lsof -i :7860

# Kill process if needed
kill -9 <PID>

# Or use a different port
GRADIO_SERVER_PORT=8080 python gradio_app.py
```

### "No module named gradio"
```bash
source venv/bin/activate
pip install -r requirements.txt
```

### API Key errors
```bash
# Check .env file exists and has valid keys
cat .env

# Should show:
# OPENAI_API_KEY=sk-...
```

### Slow responses
- Check your internet connection
- Verify OpenAI API status
- Check LangSmith tracing overhead (disable if needed)

---

## 📊 Monitoring

View conversation logs in real-time:
```bash
# Terminal running gradio_app.py shows:
# - User inputs
# - OLIVIA responses
# - Thread IDs
# - Workflow states
```

Enable LangSmith for detailed tracing:
```bash
# In .env:
LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=your_key_here

# View traces at: https://smith.langchain.com
```

---

## 🎨 Customization

### Change Theme
Edit `gradio_app.py`:
```python
demo.launch(
    theme=gr.themes.Soft()  # Options: Soft, Base, Monochrome
)
```

### Modify CSS
Edit the `custom_css` variable in `gradio_app.py`:
```python
custom_css = """
.gradio-container {
    /* Your custom styles */
}
"""
```

### Change Colors
Modify the `.header` gradient in `custom_css`:
```css
background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
```

---

## 🚀 Deployment

### Local Network Access
Already enabled! Access from other devices on your network:
```
http://your-machine-ip:7860
```

### Production Deployment
For production, consider:
- **Docker container** with environment variables
- **Reverse proxy** (nginx) for HTTPS
- **Authentication** (add to Gradio Blocks)
- **Rate limiting** to prevent API abuse
- **Load balancing** for multiple instances

---

## 📝 Notes

- Each conversation is isolated by thread_id
- Clearing chat only clears the display, not the state
- "New Conversation" creates a fresh thread with clean state
- The UI is fully integrated with OLIVIA V2's LLM classification system
- No hardcoded responses - everything goes through the main conversation flow

---

## 🤝 Support

- Check logs for detailed error messages
- Test with simple queries first ("Hello", "What exams do you offer?")
- Verify .env file has correct API keys
- Use "New Conversation" if state seems stuck

**Enjoy using OLIVIA V2! 🎉**
