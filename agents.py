"""
Reusable Agent Layer for OLIVIA V2

Agentic components that interpret natural language but do NOT control workflow flow.
Agents operate only in the interpretation plane.
"""

from typing import Dict, Any, Optional, Tuple
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage, AIMessage
from config import get_system_message


class ParseAgent:
    """Agent for extracting structured data from natural language."""
    
    def __init__(self):
        self.llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    
    def extract_slot_value(self, user_input: str, question_id: str, question_config: Dict[str, Any]) -> Tuple[Any, float]:
        """
        Extract structured value from natural language.
        
        Args:
            user_input: User's natural language response
            question_id: ID of the question being answered
            question_config: Question configuration from workflow JSON
        
        Returns:
            Tuple of (extracted_value, confidence_score)
        """
        answer_type = question_config.get("answer_type")
        question_text = question_config.get("question_text", "")
        
        if answer_type == "number":
            return self._extract_number(user_input, question_config)
        elif answer_type == "enum":
            return self._extract_enum(user_input, question_config)
        else:
            # Generic extraction
            return self._extract_generic(user_input, question_id, question_config)
    
    def _extract_number(self, user_input: str, question_config: Dict[str, Any]) -> Tuple[Optional[float], float]:
        """Extract numeric value using LLM - handles all cases including unit conversion."""
        question_text = question_config.get("question_text", "")
        question_id = question_config.get("id", "")
        validations = question_config.get("validations", {})
        min_val = validations.get("min", 0)
        max_val = validations.get("max", 120)
        
        prompt = ChatPromptTemplate.from_messages([
            ("system", f"""Extract and normalize the numeric value from the user's response.

Question: {question_text}
Question ID: {question_id}
Expected range: {min_val} to {max_val}

IMPORTANT - Unit Conversion Rules:
- If the user provides age in months, weeks, or days, convert to YEARS
- For age questions, return value in YEARS only
- If just a number is provided with no units, assume it's in the correct unit (years for age)

Conversion formulas:
- 1 year = 12 months → months ÷ 12 = years
- 1 year = 52 weeks → weeks ÷ 52 = years  
- 1 year = 365 days → days ÷ 365 = years

Examples:
- "40 months" → "3.33" (40÷12 = 3.33 years)
- "35" → "35" (assume years)
- "5 years old" → "5"
- "6 months" → "0.5" (6÷12 = 0.5 years)
- "104 weeks" → "2" (104÷52 = 2 years)
- "five" → "5" (convert words to numbers)

Return ONLY the numeric value (can be decimal) or "none" if you cannot extract a valid number."""),
            ("human", "User input: {user_input}")
        ])
        
        try:
            response = self.llm.invoke(prompt.format_messages(user_input=user_input))
            extracted = response.content.strip().lower()
            
            if extracted == "none":
                return None, 0.0
            
            # Parse the LLM response
            try:
                value = float(extracted)
                
                # Validate the extracted value
                if min_val <= value <= max_val:
                    return value, 0.95  # High confidence from LLM
                else:
                    # Value out of range - return with low confidence
                    return value, 0.3
            except ValueError:
                return None, 0.0
                
        except Exception as e:
            print(f"LLM extraction error: {e}")
            return None, 0.0
    
    def _extract_enum(self, user_input: str, question_config: Dict[str, Any]) -> Tuple[Optional[str], float]:
        """Extract enum value using LLM - handles all variations and edge cases."""
        question_text = question_config.get("question_text", "")
        question_id = question_config.get("id", "")
        options = question_config.get("options", [])
        validations = question_config.get("validations", {})
        
        # Check if this is a yes/no question
        has_yes = any(opt.lower() == "yes" for opt in options)
        has_no = any(opt.lower() == "no" for opt in options)
        is_yes_no = has_yes and has_no
        
        # Check if this is a confirmation question (only "yes" option)
        is_confirmation = len(options) == 1 and options[0].lower() == "yes"
        
        # Build appropriate prompt based on question type
        if is_confirmation:
            # Single "yes" confirmation questions - accept common affirmative responses
            prompt = ChatPromptTemplate.from_messages([
                ("system", f"""Extract the answer from the user's response to a confirmation question.

Question: {question_text}
Valid option: {options[0]}

IMPORTANT: The user is confirming they understand or agree. Accept any affirmative response:
- "yes", "ok", "okay", "sure", "understood", "got it", "fine", "alright", "yep", "yeah", "yup", "correct", "right", "agreed" → "yes"

Return ONLY "yes" if the response is affirmative, or "none" if clearly negative or unclear."""),
                ("human", "User response: {user_input}")
            ])
        elif is_yes_no:
            prompt = ChatPromptTemplate.from_messages([
                ("system", f"""Extract the answer from the user's response to a yes/no question.

Question: {question_text}
Valid options: {', '.join(options)}

IMPORTANT: Handle variations and normalize responses:
- Affirmative: "yes", "ok", "okay", "sure", "fine", "alright", "yep", "yeah", "yup", "absolutely", "definitely" → "yes"
- Pregnancy context: "possibly pregnant", "might be pregnant", "could be pregnant", "maybe pregnant" → "yes"
- Negative: "no", "nope", "nah", "not really", "not at all", "definitely not" → "no"
- Unsure: "not sure", "don't know", "unsure", "uncertain", "maybe" → "not sure" (if available)

Return ONLY one of the valid options (exact match, case-sensitive) or "none" if unclear."""),
                ("human", "User response: {user_input}")
            ])
        elif question_id == "gestational_age":
            # Special handling for gestational age - can be number or enum
            min_val = validations.get("min", 4)
            max_val = validations.get("max", 42)
            prompt = ChatPromptTemplate.from_messages([
                ("system", f"""Extract the gestational age from the user's response.

Question: {question_text}
Valid options: {', '.join(options)} OR a number between {min_val}-{max_val} weeks

IMPORTANT: If the user provides a NUMBER (with or without "weeks"), extract ONLY the number as a string.

Examples:
- "8 weeks" → "8" (just the number)
- "first trimester" → "first trimester" (exact option match)
- "I don't know" → "I don't know" (exact option match)
- "20" → "20" (just the number)
- "about 12 weeks" → "12" (just the number)

Return ONLY:
- A number as string (if user provides weeks)
- An exact option match (if user selects an option)
- "none" if invalid

DO NOT return "weeks" in your response, only the number."""),
                ("human", "User input: {user_input}")
            ])
        else:
            # Generic enum extraction
            prompt = ChatPromptTemplate.from_messages([
                ("system", f"""Extract the answer from the user's response.

Question: {question_text}
Valid options: {', '.join(options)}

Match the user's response to ONE of the valid options. Handle variations:
- "female", "woman", "girl", "she" → "female"
- "male", "man", "boy", "he" → "male"

Return ONLY one of the valid options (exact match, case-sensitive) or "none" if no match."""),
                ("human", "User input: {user_input}")
            ])
        
        try:
            response = self.llm.invoke(prompt.format_messages(user_input=user_input))
            extracted = response.content.strip()
            
            # Remove quotes if LLM returns quoted strings (e.g., '"8"' → '8')
            if extracted.startswith('"') and extracted.endswith('"'):
                extracted = extracted[1:-1]
            elif extracted.startswith("'") and extracted.endswith("'"):
                extracted = extracted[1:-1]
            
            if extracted.lower() == "none":
                return None, 0.0
            
            # For gestational_age, check if it's a valid number
            if question_id == "gestational_age":
                try:
                    num_value = int(extracted)
                    min_val = validations.get("min", 0)
                    max_val = validations.get("max", 100)
                    if min_val <= num_value <= max_val:
                        return str(num_value), 0.95
                except ValueError:
                    pass
            
            # Check if it matches a valid option (case-insensitive comparison, return original casing)
            extracted_lower = extracted.lower()
            for option in options:
                if option.lower() == extracted_lower:
                    return option, 0.95
            
            # If no match found, return None
            return None, 0.0
                
        except Exception as e:
            print(f"LLM extraction error: {e}")
            return None, 0.0
    
    def _extract_generic(self, user_input: str, question_id: str, question_config: Dict[str, Any]) -> Tuple[Any, float]:
        """Generic extraction using LLM."""
        prompt = ChatPromptTemplate.from_messages([
            ("system", f"Extract the answer for question '{question_id}'. Return only the extracted value."),
            ("human", "Question: {question_text}\nUser: {user_input}")
        ])
        
        try:
            response = self.llm.invoke(prompt.format_messages(
                question_text=question_config.get("question_text", ""),
                user_input=user_input
            ))
            return response.content.strip(), 0.7
        except Exception:
            return None, 0.0


class ClarifyAgent:
    """Agent for answering user questions without modifying workflow state."""
    
    def __init__(self):
        self.llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)
        self.pricing_catalog = self._load_pricing_catalog()
    
    def _load_pricing_catalog(self) -> Dict[str, Any]:
        """Load pricing catalog from JSON file."""
        import json
        import os
        
        catalog_path = os.path.join(os.path.dirname(__file__), "radiology_pricing_catalog.json")
        try:
            with open(catalog_path, 'r') as f:
                return json.load(f)
        except Exception as e:
            print(f"Warning: Could not load pricing catalog: {e}")
            return {}
    
    def _get_exam_pricing_info(self, workflow_id: str) -> Optional[Dict[str, Any]]:
        """Get pricing information for a specific exam."""
        if not self.pricing_catalog:
            return None
        
        # Map workflow_id to exam code
        exam_code_mapping = {
            "US_ABDOMEN_V1": "US_ABDOMEN",
            "US_PELVIC_V1": "US_PELVIC",
            "US_PREGNANCY_V1": "US_PREGNANCY",
            "MRI_BRAIN_V1": "MRI_BRAIN",
            "XRAY_CHEST_V1": "XRAY_CHEST",
            "PET_SCAN_V1": "PET_SCAN",
            "CT_ABDOMEN_V1": "CT_ABDOMEN",
            "THYROID_SCAN_V1": "THYROID_SCAN",
            "BONE_SCAN_V1": "BONE_SCAN",
            "MAMMOGRAPHY_V1": "MAMMOGRAPHY"
        }
        
        exam_code = exam_code_mapping.get(workflow_id, workflow_id)
        return self.pricing_catalog.get("exams", {}).get(exam_code)
    
    def _is_pricing_question(self, user_question: str) -> bool:
        """Detect if question is about pricing or insurance."""
        pricing_keywords = [
            "cost", "price", "pricing", "pay", "payment", "expensive",
            "insurance", "covered", "coverage", "copay", "deductible",
            "out of pocket", "bill", "charge", "fee", "afford",
            "money", "dollar", "amount", "hsa", "fsa"
        ]
        user_lower = user_question.lower()
        return any(keyword in user_lower for keyword in pricing_keywords)
    
    def answer_question(self, user_question: str, workflow_context: Dict[str, Any]) -> str:
        """
        Answer a user's question (universal interrupt handler).
        
        Handles all types of interruptions:
        - Contextual FAQ (cost, prep, insurance, procedure details)
        - Non-clinical FAQ (parking, hours, location, directions)
        - Out-of-context questions (anything else)
        
        Works at any point: before booking, during booking, after booking.
        
        Args:
            user_question: User's question/interruption
            workflow_context: Current workflow context (workflow_id, current_question, slots, workflow_started, messages)
        
        Returns:
            Helpful answer to the user's question
        """
        workflow_id = workflow_context.get("workflow_id", "")
        current_question = workflow_context.get("current_question", "")
        slots = workflow_context.get("slots", {})
        workflow_started = workflow_context.get("workflow_started", False)
        messages = workflow_context.get("messages", [])
        
        # Check if user is saying they don't understand after being asked for scan details
        user_lower = user_question.lower()
        confusion_phrases = [
            "i did not understand", "i don't understand", "i do not understand",
            "didn't understand", "don't understand", "do not understand",
            "not clear", "unclear", "confused", "what do you mean"
        ]
        
        is_confusion = any(phrase in user_lower for phrase in confusion_phrases)
        
        if is_confusion and not workflow_started:
            # Check if the previous AI message was asking for scan details
            # Look at recent AI messages to see if we asked for scan details
            for msg in reversed(messages):
                if isinstance(msg, AIMessage):
                    msg_content = msg.content
                    # Check if previous message was asking for scan details
                    if "referral letter" in msg_content.lower() or "scan as mentioned" in msg_content.lower() or "no_scan_specified" in str(msg_content).lower():
                        # User is confused after being asked for scan details - provide detailed guidance
                        guidance = get_system_message("scan_details_guidance")
                        return guidance
                    break
        
        # CRITICAL: If this looks like a specific exam selection (not a question), don't generate FAQ
        # This should have been caught in clarify_node, but as a safety net, check here too
        if not workflow_started:
            # Use LLM to classify if this is a question or exam selection
            from exam_router import ExamRouter
            router = ExamRouter(use_llm=True)
            routing_result = router.route_exam(user_question)
            exam_code = routing_result.get("exam_code", None)
            known_exams = ["US_ABDOMEN", "US_PELVIC", "US_PREGNANCY", "MRI_BRAIN", "XRAY_CHEST", 
                          "PET_SCAN", "CT_ABDOMEN", "THYROID_SCAN", "BONE_SCAN", "MAMMOGRAPHY"]
            
            if exam_code and exam_code in known_exams:
                # Use LLM to determine if it's a question or exam selection
                intent_agent = get_intent_agent()
                classification = intent_agent.classify_user_input(user_question, exam_code)
                
                if classification["type"] != "question":
                    # This is a specific exam selection, not a question - return empty to prevent FAQ
                    # The workflow should start via exam detection in clarify_node
                    return ""
        
        # Classify interruption type (internal, not graph-level)
        interruption_type = self._classify_interruption(user_question, workflow_context)
        is_pricing = self._is_pricing_question(user_question)
        
        # Handle pricing/insurance questions (contextual FAQ)
        if interruption_type == "contextual_faq" and is_pricing:
            exam_info = self._get_exam_pricing_info(workflow_id)
            if exam_info:
                answer = self._answer_pricing_question(user_question, exam_info, workflow_id)
                return answer
        
        # Build context-aware prompt with conversation history
        context_parts = []
        if workflow_started and workflow_id:
            context_parts.append(f"Current exam: {workflow_id}")
        if current_question:
            context_parts.append(f"Current question: {current_question}")
        if not context_parts:
            context_parts.append("No active booking")
        
        # Include recent conversation history (last 3-4 messages for context)
        conversation_history = []
        for msg in messages[-6:]:  # Last 6 messages (3 turns)
            if hasattr(msg, 'content'):
                if hasattr(msg, '__class__') and 'Human' in msg.__class__.__name__:
                    conversation_history.append(f"User: {msg.content}")
                elif hasattr(msg, '__class__') and 'AI' in msg.__class__.__name__:
                    conversation_history.append(f"Assistant: {msg.content[:150]}...")  # Truncate long messages
        
        context_str = "\n".join(context_parts)
        history_str = "\n".join(conversation_history[-4:]) if conversation_history else "No previous conversation"
        
        # Universal prompt that handles all question types
        prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a helpful radiology assistant. Answer the user's question helpfully and concisely.

You can answer questions about:
- Exam costs, insurance, and payment options
- Exam preparation and what to expect
- Procedure details and duration
- Facility information (parking, hours, location, directions)
- General radiology questions

IMPORTANT: If the user says they don't understand after being asked to specify scan details from their referral letter, provide clear guidance on where to find this information in their referral letter (look for sections like "Requested Test", "Requested Scan", or "Examination").

For questions you cannot answer (e.g., unrelated topics like restaurants, daycare), politely explain you don't have that information and offer to help with radiology-related questions.

Do NOT provide medical advice - only explain procedures and preparation requirements.

Be friendly, concise, and helpful. Do NOT add extra text like "Is there anything else I can help you with?" unless the user explicitly asks for more help."""),
            ("human", "Recent conversation:\n{history}\n\nCurrent context: {context}\n\nUser question: {user_question}")
        ])
        
        try:
            response = self.llm.invoke(prompt.format_messages(
                user_question=user_question,
                context=context_str,
                history=history_str
            ))
            return response.content.strip()
        except Exception as e:
            return "I apologize, I'm having trouble answering that question right now. Please contact our staff for assistance."
    
    def _classify_interruption(self, user_question: str, workflow_context: Dict[str, Any]) -> str:
        """
        Classify interruption type (internal classification, not graph-level).
        
        Returns:
            "contextual_faq": Related to current exam/booking
            "non_clinical_faq": Facility/operational questions
            "out_of_context": Unrelated questions
        """
        user_lower = user_question.lower()
        
        # Contextual FAQ keywords (exam-related)
        contextual_keywords = [
            "cost", "price", "insurance", "covered", "prep", "preparation",
            "fast", "fasting", "procedure", "scan", "exam", "test", "duration",
            "how long", "what to expect", "results", "report"
        ]
        
        # Non-clinical FAQ keywords (facility-related)
        facility_keywords = [
            "parking", "hours", "location", "address", "directions", "phone",
            "contact", "appointment", "schedule", "cancel", "reschedule"
        ]
        
        if any(keyword in user_lower for keyword in contextual_keywords):
            return "contextual_faq"
        elif any(keyword in user_lower for keyword in facility_keywords):
            return "non_clinical_faq"
        else:
            return "out_of_context"
    
    def _answer_pricing_question(self, user_question: str, exam_info: Dict[str, Any], workflow_id: str) -> str:
        """Answer pricing and insurance related questions using catalog data."""
        user_lower = user_question.lower()
        
        exam_name = exam_info.get("exam_name", "this exam")
        pricing = exam_info.get("pricing", {})
        insurance_coverage = exam_info.get("insurance_coverage", {})
        additional_info = exam_info.get("additional_info", {})
        general_info = self.pricing_catalog.get("general_information", {})
        
        # Build comprehensive response
        response_parts = []
        
        # Determine if user is asking about cost/pricing
        asking_about_cost = any(word in user_lower for word in ["cost", "price", "pay", "how much", "expensive"])
        asking_about_insurance = any(word in user_lower for word in ["insurance", "covered", "coverage"])
        asking_about_oop = any(word in user_lower for word in ["out of pocket", "copay", "coinsurance", "deductible"])
        
        # Check if insurance is available for this exam
        insurance_available = insurance_coverage.get("generally_covered", False)
        
        # PRIORITY: If insurance is available and user asks about cost, show insurance info first
        if asking_about_cost or asking_about_insurance:
            if insurance_available:
                # Check out-of-pocket cost
                in_network = pricing.get("insurance_estimate", {}).get("in_network", {})
                typical_oop = in_network.get("typical_out_of_pocket", 0) if in_network else None
                
                # Show insurance coverage as primary option
                if typical_oop == 0:
                    # Bulk billed - no cost
                    response_parts.append(
                        f"An {exam_name.lower()} is bulk billed and there is no out-of-pocket cost for this scan.\n"
                    )
                else:
                    # Has some cost
                    response_parts.append(
                        f"**{exam_name} - Insurance Coverage:**\n"
                        f"• This exam is generally covered by most insurance plans\n"
                    )
                    if typical_oop:
                        copay_range = in_network.get("copay_range", [])
                        response_parts.append(
                            f"• Typical out-of-pocket: ~${typical_oop} (copay range: ${copay_range[0]}-${copay_range[1]})\n"
                        )
                
                # Show commonly covered by (only if not bulk billed or if asking specifically about insurance)
                if typical_oop > 0 or asking_about_insurance:
                    response_parts.append(
                        f"\n**Commonly covered by:**\n"
                        f"• {', '.join(insurance_coverage.get('commonly_covered_by', [])[:3])}\n"
                    )
                
                requirements = insurance_coverage.get("common_requirements", [])
                if requirements and asking_about_insurance:
                    response_parts.append(f"\n**Requirements:**\n")
                    for req in requirements[:2]:
                        response_parts.append(f"• {req}\n")
            
            else:
                # No insurance - show self-pay only
                self_pay = pricing.get("self_pay", {})
                if self_pay:
                    amount = self_pay.get("amount")
                    response_parts.append(
                        f"**{exam_name} Pricing:**\n"
                        f"• Self-pay rate: ${amount}\n"
                    )
        
        # Additional out-of-pocket details if specifically asked
        if asking_about_oop and insurance_available:
            in_network = pricing.get("insurance_estimate", {}).get("in_network", {})
            if in_network and not asking_about_cost:  # Only if not already shown above
                typical_oop = in_network.get("typical_out_of_pocket")
                copay_range = in_network.get("copay_range", [])
                response_parts.append(
                    f"**Typical Out-of-Pocket Costs:**\n"
                    f"• In-network: ~${typical_oop} (copay range: ${copay_range[0]}-${copay_range[1]})\n"
                )
        
        # Payment options
        if any(word in user_lower for word in ["payment", "pay", "afford", "hsa", "fsa"]):
            if additional_info.get("payment_plans_available"):
                response_parts.append(
                    f"**Payment Options:**\n"
                    f"• Payment plans available (interest-free)\n"
                )
            if additional_info.get("financial_assistance_available"):
                response_parts.append(f"• Financial assistance available for qualifying patients\n")
            
            prompt_discount = additional_info.get("prompt_pay_discount")
            if prompt_discount:
                response_parts.append(f"• {prompt_discount}% discount if paid in full at time of service\n")
        
        return "\n".join(response_parts).strip() if response_parts else self._fallback_pricing_answer(exam_name)
    
    def _fallback_pricing_answer(self, exam_name: str) -> str:
        """Fallback response when specific pricing info is not available."""
        return (
            f"For detailed pricing and insurance information about {exam_name}, "
            f"please contact our billing department at (555) 123-4567. "
            f"We can verify your insurance coverage and provide accurate cost estimates "
            f"based on your specific plan."
        )


class IntentDetectionAgent:
    """
    Agent for classifying user intent using LLM (no keyword matching).
    
    Determines intent type to route conversation appropriately.
    """
    
    def __init__(self):
        self.llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    
    def detect_intent(self, user_input: str, current_question: Optional[str] = None) -> str:
        """
        Classify user input as "answer", "interruption", or "escalation".
        
        This is workflow-agnostic - it doesn't care if we're booking or not.
        It only asks: "Is this input trying to answer the last question, or interrupt it?"
        
        Uses LLM-based classification for all cases to avoid keyword matching errors.
        
        Args:
            user_input: User's input text
            current_question: Current question being asked (if any, None if no active question)
        
        Returns:
            "answer", "interruption", or "escalation"
        """
        # Use LLM for all intent classification
        prompt = ChatPromptTemplate.from_messages([
            ("system", """You are an intent classifier for a radiology booking assistant system.

Classify the user's input as one of:
- "answer": User is trying to answer the current question (if there is one)
- "interruption": User is asking a question, seeking information, or interrupting the flow
- "escalation": User reports symptoms/complications AFTER a radiology procedure

CRITICAL - This is a RADIOLOGY BOOKING ASSISTANT, not emergency medical services:
- General medical emergencies (heart attack, stroke, severe bleeding, can't breathe) → "interruption" (will redirect to 911)
- General health complaints with NO radiology context (headache, fever, nausea) → "interruption" (out-of-scope)
- Symptoms AFTER a radiology procedure (pain after MRI, fever since scan, reaction to contrast) → "escalation" (radiology staff)
- Explicit request for radiology staff help about a procedure → "escalation"

Guidelines:
1. If there's a current question and the user input directly answers it (e.g., "35" for age, "female" for gender), classify as "answer"
2. If the user is asking a question (FAQ, clarification, information request), classify as "interruption"
3. If the user mentions symptoms/issues AFTER a radiology procedure, classify as "escalation" (radiology staff can help)
4. If the user mentions general health complaints or medical emergencies with NO radiology context, classify as "interruption" (will be redirected appropriately)
5. Booking requests (e.g., "I want to book an MRI") when there's no active question should be "interruption" (will be handled by clarify_node)
6. Facility questions (parking, hours, location) should be "interruption"
7. Questions about existing appointments (e.g., "I have an appointment tomorrow, is there parking?") should be "interruption", not "answer"

Examples:
- "35" when asked "What is the patient's age?" → "answer"
- "female" when asked "Is the patient male or female?" → "answer"
- "What is the cost?" → "interruption"
- "Why do you need this?" → "interruption"
- "Is there parking?" → "interruption"
- "I have an appointment tomorrow. Is there free parking around?" → "interruption"
- "I want to book an MRI" → "interruption"
- "I have a headache" → "interruption" (general health, no radiology context)
- "I'm not feeling well" → "interruption" (general health, no radiology context)
- "I have chest pain" → "interruption" (general health, no radiology context)
- "I am having a heart attack" → "interruption" (medical emergency, not radiology-related)
- "I can't breathe" → "interruption" (medical emergency, not radiology-related)
- "I'm bleeding heavily" → "interruption" (medical emergency, not radiology-related)
- "I'm having fever after my scan yesterday" → "escalation" (post-procedure symptom, radiology can help)
- "I have pain after my MRI" → "escalation" (post-procedure symptom, radiology can help)
- "I'm bleeding since the injection" → "escalation" (post-procedure symptom, radiology can help)
- "I had a reaction to the contrast dye" → "escalation" (post-procedure issue, radiology can help)

Return ONLY: "answer", "interruption", or "escalation"."""),
            ("human", "Current question: {current_question}\nUser input: {user_input}")
        ])
        
        try:
            response = self.llm.invoke(prompt.format_messages(
                current_question=current_question or "None (no active question)",
                user_input=user_input
            ))
            intent = response.content.strip().lower()
            if "escalation" in intent:
                return "escalation"
            elif "interruption" in intent or "clarification" in intent:
                return "interruption"
            else:
                return "answer"
        except Exception:
            # Default based on whether there's an active question
            return "interruption" if not current_question else "answer"
    
    def classify_user_input(self, user_input: str, exam_detected: Optional[str] = None) -> Dict[str, Any]:
        """
        Classify user input into detailed categories using LLM (NO keyword matching).
        
        Returns classification type and metadata to route conversation appropriately.
        
        Args:
            user_input: User's input text
            exam_detected: Exam code if detected by router (e.g., "MRI_BRAIN"), or None
        
        Returns:
            {
                "type": "question" | "booking_request" | "exam_selection" | "repeat_request" | "other",
                "confidence": float,
                "exam_mentioned": bool,
                "details": str (additional context)
            }
        """
        prompt = ChatPromptTemplate.from_messages([
            ("system", f"""You are classifying user input for a radiology booking system.

Context: {f"System detected exam: {exam_detected}" if exam_detected else "No exam detected yet"}

Classify the user's input into ONE of these categories:

1. **question** - User is asking for information or clarification
   Examples: 
   - "What is the cost of MRI Brain?" (asking about cost)
   - "Tell me about ultrasound" (requesting information)
   - "How much does it cost?" (pricing question)
   - "Is parking available?" (facility question)
   - "MRI Brain cost?" (short form question)
   
2. **booking_request** - User explicitly wants to start booking/scheduling
   Examples: 
   - "I want to book an MRI" (explicit booking intent)
   - "Schedule ultrasound for tomorrow" (scheduling intent)
   - "I need to make an appointment" (appointment request)
   - "Book MRI Brain" (command to book)
   
3. **exam_selection** - User is stating/confirming a specific exam WITHOUT asking about it
   Examples: 
   - "MRI Brain" (just the exam name, no question or booking words)
   - "Ultrasound pregnancy" (selecting from a list)
   - "X-Ray chest" (choosing an exam when system asked)
   Note: If they say "Tell me about X" or "What is X cost", that's a QUESTION, not exam_selection
   
4. **repeat_request** - User asking to repeat/clarify the current question
   Examples: 
   - "Can you repeat that?" (asking to repeat)
   - "Say that again" (repeat request)
   - "What was the question?" (asking what was asked)
   - "Repeat instructions" (wants instructions repeated)
   - "What?" (short repeat request)
   - "I didn't understand" (implies repeat needed)
   
5. **other** - None of the above (greetings, acknowledgments, unclear)
   Examples: 
   - "Hello" (greeting)
   - "Thank you" (acknowledgment)
   - "I don't know" (unclear response)

CRITICAL RULES:
- If exam name + question/information words (what/how/cost/price/tell me/about) → "question"
- If just exam name alone with no context → "exam_selection"
- If explicit booking words (book/schedule/appointment) → "booking_request"  
- If asking to repeat/clarify current question → "repeat_request"

Return ONLY valid JSON:
{{
  "type": "question" | "booking_request" | "exam_selection" | "repeat_request" | "other",
  "confidence": 0.0-1.0,
  "exam_mentioned": true/false,
  "details": "brief explanation"
}}"""),
            ("human", "User input: {user_input}")
        ])
        
        try:
            response = self.llm.invoke(prompt.format_messages(user_input=user_input))
            result_text = response.content.strip()
            
            # Parse JSON response
            import json
            # Extract JSON from response (in case LLM adds extra text)
            if "```json" in result_text:
                result_text = result_text.split("```json")[1].split("```")[0].strip()
            elif "```" in result_text:
                result_text = result_text.split("```")[1].split("```")[0].strip()
            
            result = json.loads(result_text)
            return result
            
        except Exception as e:
            # Fallback: basic classification
            user_lower = user_input.lower()
            
            # Check for questions
            if "?" in user_input or any(word in user_lower for word in ["what", "how", "why", "when", "where", "cost", "price"]):
                return {
                    "type": "question",
                    "confidence": 0.6,
                    "exam_mentioned": exam_detected is not None,
                    "details": "Fallback: detected question indicators"
                }
            
            # Check for booking
            if any(word in user_lower for word in ["book", "schedule", "appointment", "make an appointment"]):
                return {
                    "type": "booking_request",
                    "confidence": 0.6,
                    "exam_mentioned": exam_detected is not None,
                    "details": "Fallback: detected booking keywords"
                }
            
            # Default
            return {
                "type": "exam_selection" if exam_detected else "other",
                "confidence": 0.5,
                "exam_mentioned": exam_detected is not None,
                "details": "Fallback: default classification"
            }


# Global agent instances
_parse_agent: Optional[ParseAgent] = None
_clarify_agent: Optional[ClarifyAgent] = None
_intent_agent: Optional[IntentDetectionAgent] = None


def get_parse_agent() -> ParseAgent:
    """Get or create the global parse agent."""
    global _parse_agent
    if _parse_agent is None:
        _parse_agent = ParseAgent()
    return _parse_agent


def get_clarify_agent() -> ClarifyAgent:
    """Get or create the global clarify agent."""
    global _clarify_agent
    if _clarify_agent is None:
        _clarify_agent = ClarifyAgent()
    return _clarify_agent


def get_intent_agent() -> IntentDetectionAgent:
    """Get or create the global intent detection agent."""
    global _intent_agent
    if _intent_agent is None:
        _intent_agent = IntentDetectionAgent()
    return _intent_agent
