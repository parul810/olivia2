"""
Configuration file for OLIVIA V2 system messages and settings.
"""

import json
import os
from typing import Dict, Any


def load_system_messages() -> Dict[str, str]:
    """Load system messages from configuration file."""
    config_path = os.path.join(os.path.dirname(__file__), "system_messages.json")
    
    default_messages = {
        "no_scan_specified": "Alright, FOR ME TO PROCEED, I NEED A FEW DETAILS. PLEASE SPECIFY THE DETAILS OF THE SCAN AS MENTIONED IN YOUR REFERRAL LETTER",
        "scan_details_guidance": "PLEASE REFER TO THE REQUEST FROM YOUR DOCTOR. THERE WILL BE SECTION LIKE REQUESTED TEST OR REQUESTED SCAN OR EXAMINATION. PLEASE READ OUT WHAT IS WRITTEN THERE",
        "exit_message": "Thank you for contacting us. If you have any radiology-related questions in the future, feel free to ask!",
        "post_procedure_handoff": "I understand you're experiencing symptoms after your procedure. Please wait while I connect you with a staff member who shall attend to your concern."
    }
    
    try:
        if os.path.exists(config_path):
            with open(config_path, 'r') as f:
                config = json.load(f)
                return config.get("messages", default_messages)
    except Exception as e:
        print(f"Warning: Could not load system messages config: {e}")
    
    return default_messages


# Cache the messages
_system_messages_cache = None


def get_system_message(key: str) -> str:
    """Get a system message by key."""
    global _system_messages_cache
    if _system_messages_cache is None:
        _system_messages_cache = load_system_messages()
    return _system_messages_cache.get(key, "")
