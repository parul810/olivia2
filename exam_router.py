"""
Exam Router for OLIVIA V2

Identifies which radiology exam is being requested before workflow execution begins.
This happens once, before LangGraph workflow execution.
"""

import re
from typing import Dict, Optional
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate


class ExamRouter:
    """Routes user input to the appropriate exam workflow."""
    
    # Simple rule-based mapping (can be extended)
    EXAM_KEYWORDS = {
        "US_ABDOMEN": [
            "ultrasound abdomen", "abdominal ultrasound", "abdomen scan",
            "abdominal scan", "ultrasound abdomen", "US abdomen", "KUB scan"
        ],
        "US_PELVIC": [
            "pelvic ultrasound", "pelvic scan", "ultrasound pelvic"
        ],
        "US_PREGNANCY": [
            "pregnancy scan",
            "prenatal ultrasound",
            "obstetric ultrasound",
            "ultrasound pregnancy",
            "ultrasound - pregnancy",
            "pregnancy ultrasound",
            "ultrasound for pregnancy",
            "pregnancy test"
        ],
        "MRI_BRAIN": [
            "mri brain", "brain mri", "head mri", "mri head", "mri of brain",
            "mri of my brain", "mri scan brain", "brain scan mri", "brain scan",
            "mri brain scan", "magnetic resonance imaging brain"
        ],
        "XRAY_CHEST": [
            "xray chest", "chest xray", "chest x-ray", "x-ray chest",
            "chest x ray", "x ray chest", "chest radiograph", "chest film"
        ],
        "PET_SCAN": [
            "pet scan", "pet", "positron emission tomography", "pet imaging",
            "pet/ct", "pet ct scan"
        ],
        "CT_ABDOMEN": [
            "ct abdomen", "ct scan abdomen", "abdominal ct", "abdomen ct scan",
            "ct abdominal", "computed tomography abdomen", "cat scan abdomen"
        ],
        "THYROID_SCAN": [
            "thyroid scan", "thyroid imaging", "thyroid nuclear scan",
            "thyroid uptake scan", "radioactive iodine scan"
        ],
        "BONE_SCAN": [
            "bone scan", "bone imaging", "skeletal scintigraphy",
            "bone scintigraphy", "nuclear bone scan"
        ],
        "MAMMOGRAPHY": [
            "mammography", "mammogram", "breast screening", "breast imaging",
            "mammo", "breast xray", "breast x-ray"
        ],
    }
    
    def __init__(self, use_llm: bool = False):
        """
        Initialize the exam router.
        
        Args:
            use_llm: If True, use LLM for classification; otherwise use rules
        """
        self.use_llm = use_llm
        if use_llm:
            self.llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
            self.prompt = ChatPromptTemplate.from_messages([
                ("system", """You are an exam router for a radiology system. 
                Identify which exam the user is requesting from their input.
                
                Return ONLY ONE of the following codes:
                - Specific exams: US_ABDOMEN, US_PELVIC, US_PREGNANCY, MRI_BRAIN, 
                  XRAY_CHEST, PET_SCAN, CT_ABDOMEN, THYROID_SCAN, BONE_SCAN, MAMMOGRAPHY
                - Generic modality (when body part is unclear): 
                  US_GENERIC, MRI_GENERIC, XRAY_GENERIC, CT_GENERIC, NUCMED_GENERIC, MAMMO_GENERIC
                - UNKNOWN (when it is not a radiology exam request)
                
                Examples:
                - "I need an abdominal ultrasound" -> US_ABDOMEN
                - "Doctor asked for KUB scan" -> US_ABDOMEN
                - "Pregnancy scan" -> US_PREGNANCY
                - "ultrasound pregnancy" -> US_PREGNANCY
                - "pregnancy ultrasound" -> US_PREGNANCY
                - "I want to book an ultrasound appointment" -> US_GENERIC
                - "I want to book an MRI" -> MRI_GENERIC
                - "I need an x-ray" -> XRAY_GENERIC
                - "xray leg" -> XRAY_GENERIC (specific body part, but not chest)
                - "x-ray of my hand" -> XRAY_GENERIC (specific body part, but not chest)
                - "I want to book a Brain MRI" -> MRI_BRAIN
                - "brain mri" -> MRI_BRAIN
                - "chest xray" -> XRAY_CHEST (only chest x-rays)
                - "x-ray chest" -> XRAY_CHEST (only chest x-rays)
                - "pet scan" -> PET_SCAN
                - "ct abdomen" -> CT_ABDOMEN
                - "thyroid scan" -> THYROID_SCAN
                - "bone scan" -> BONE_SCAN
                - "mammogram" -> MAMMOGRAPHY
                - "What are your opening hours?" -> UNKNOWN
                """),
                ("human", "{user_input}")
            ])
    
    def _infer_modality(self, exam_code: str) -> Optional[str]:
        """Infer modality from exam code or generic code."""
        if not exam_code:
            return None
        if exam_code.startswith("US_"):
            return "US"
        if exam_code.startswith("MRI_"):
            return "MRI"
        if exam_code.startswith("XRAY_"):
            return "XRAY"
        if exam_code.startswith("CT_"):
            return "CT"
        if exam_code in {"PET_SCAN", "THYROID_SCAN", "BONE_SCAN"}:
            return "NUCMED"
        if exam_code == "MAMMOGRAPHY":
            return "MAMMO"
        if exam_code.endswith("_GENERIC"):
            return exam_code.split("_", 1)[0]
        return None
    
    def _looks_like_exam_request(self, user_input: str) -> bool:
        """Heuristic to detect if the text is about booking an exam."""
        text = user_input.lower()
        booking_words = [
            "book", "booking", "appointment", "schedule", "scan", "test",
            "ultrasound", "xray", "x-ray", "mri", "ct", "pet", "thyroid",
            "bone scan", "mammogram", "mammography", "radiology", "imaging"
        ]
        return any(word in text for word in booking_words)
    
    def route_exam(self, user_input: str) -> Dict[str, str]:
        """
        Hybrid routing:
        1) Try deterministic rules
        2) If UNKNOWN and input looks like an exam request and LLM is enabled, use LLM
        3) Otherwise return UNKNOWN
        
        Returns a dictionary with at least:
          - exam_code
          - modality
          - confidence
          - source: "RULE" or "LLM"
        """
        # Tier 1: deterministic rules
        rules_result = self._route_with_rules(user_input)
        if rules_result["exam_code"] != "UNKNOWN":
            return rules_result
        
        # Tier 2: LLM classification for likely exam/booking requests
        if self.use_llm and self._looks_like_exam_request(user_input):
            llm_result = self._route_with_llm(user_input)
            return llm_result
        
        # Tier 3: Unknown / not an exam request
        return {
            "exam_code": "UNKNOWN",
            "modality": None,
            "confidence": 0.0,
            "source": "RULE"
        }
    
    def _route_with_rules(self, user_input: str) -> Dict[str, str]:
        """Route using keyword matching rules."""
        user_input_lower = user_input.lower()
        
        # Check each exam type
        for exam_code, keywords in self.EXAM_KEYWORDS.items():
            for keyword in keywords:
                if keyword.lower() in user_input_lower:
                    modality = self._infer_modality(exam_code)
                    return {
                        "exam_code": exam_code,
                        "modality": modality,
                        "confidence": 1.0,
                        "source": "RULE"
                    }
        
        # Return UNKNOWN if no match found (let main.py handle default)
        return {
            "exam_code": "UNKNOWN",
            "modality": None,
            "confidence": 0.0,
            "source": "RULE"
        }
    
    def _route_with_llm(self, user_input: str) -> Dict[str, str]:
        """Route using LLM classification."""
        try:
            response = self.llm.invoke(self.prompt.format_messages(user_input=user_input))
            exam_code = response.content.strip().upper()
            
            # Accept specific exams, generic modality codes, or UNKNOWN
            valid_codes = set(self.EXAM_KEYWORDS.keys()) | {
                "US_GENERIC", "MRI_GENERIC", "XRAY_GENERIC",
                "CT_GENERIC", "NUCMED_GENERIC", "MAMMO_GENERIC",
                "UNKNOWN"
            }
            if exam_code not in valid_codes:
                exam_code = "UNKNOWN"
            
            modality = self._infer_modality(exam_code)
            confidence = 0.8 if exam_code != "UNKNOWN" else 0.3
            return {
                "exam_code": exam_code,
                "modality": modality,
                "confidence": confidence,
                "source": "LLM"
            }
        except Exception as e:
            print(f"LLM routing error: {e}, falling back to rules")
            return self._route_with_rules(user_input)


def route_exam(user_input: str, use_llm: bool = False) -> Dict[str, str]:
    """
    Convenience function to route an exam.
    
    Args:
        user_input: User's input text
        use_llm: Whether to use LLM for routing
    
    Returns:
        Dictionary with "exam_code" key
    """
    router = ExamRouter(use_llm=use_llm)
    return router.route_exam(user_input)
