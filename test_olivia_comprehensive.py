"""
OLIVIA V2 - Comprehensive Test Suite

Tests various conversation scenarios including:
- Booking with cost inquiry and context resumption
- Medical symptom escalation
- FAQ handling and graceful exit
- Confusion escalation
- Booking without scan specification
- Exam selection without FAQ
- Basic workflow completion
"""

import sys
import uuid
from langchain_core.messages import HumanMessage, AIMessage
from main import run_conversation, _conversation_states, initialize_system


def get_last_ai_message(messages):
    """Get the last AI message from conversation."""
    for msg in reversed(messages):
        if isinstance(msg, AIMessage):
            return msg.content
    return None


# =============================================================================
# SCENARIO TESTS
# =============================================================================

def test_scenario_booking_with_cost_inquiry():
    """
    Sample-1: Booking with cost inquiry and context resumption
    
    Expected flow:
    1. User wants to book US Abdomen
    2. Agent asks if patient is below 6yrs
    3. User says "No, what would the cost?" (interruption with cost question)
    4. Agent should infer: patient is not below 6 yrs & wants to know the cost
    5. Agent responds with cost info
    6. User says "Alright"
    7. Agent should continue booking from where it left (ask about age again)
    """
    print("\n" + "=" * 80)
    print("TEST SCENARIO: Booking with cost inquiry and context resumption")
    print("=" * 80)
    
    thread_id = "test_scenario_1"
    if thread_id in _conversation_states:
        del _conversation_states[thread_id]
    
    # Step 1: User wants to book US Abdomen
    print("\n[Step 1] User: 'I want to booking an appointment for US Abdomen'")
    result1 = run_conversation("I want to booking an appointment for US Abdomen", thread_id=thread_id)
    response1 = result1.get("response", "")
    print(f"  → Agent: {response1[:200]}...")
    
    # Step 2: User interrupts with "No, what would the cost?"
    print("\n[Step 2] User: 'No, what would the cost?'")
    result2 = run_conversation("No, what would the cost?", thread_id=thread_id)
    response2 = result2.get("response", "")
    print(f"  → Agent: {response2[:200]}...")
    
    # Verify: Should mention cost and that patient is not below 6yrs
    checks = []
    if "cost" in response2.lower() or "bulk billed" in response2.lower() or "out of pocket" in response2.lower():
        checks.append("✓ Cost information provided")
    else:
        checks.append("✗ Cost information NOT provided")
    
    # Step 3: User says "Alright" - should resume booking
    print("\n[Step 3] User: 'Alright'")
    result3 = run_conversation("Alright", thread_id=thread_id)
    response3 = result3.get("response", "")
    state3 = result3.get("state", {})
    print(f"  → Agent: {response3[:200]}...")
    
    # Verify: Should continue booking (ask about age or next question)
    if "age" in response3.lower() or "6" in response3.lower() or state3.get("current_node"):
        checks.append("✓ Booking resumed correctly")
    else:
        checks.append("✗ Booking NOT resumed")
    
    print("\n  Results:")
    for check in checks:
        print(f"    {check}")
    
    return all("✓" in check for check in checks)


def test_scenario_medical_symptom():
    """
    Sample-2: Medical symptom after procedure - should escalate
    
    Expected flow:
    1. User has redness in elbow after steroid injection
    2. Should trigger escalation/handoff
    """
    print("\n" + "=" * 80)
    print("TEST SCENARIO: Medical symptom after procedure - escalation")
    print("=" * 80)
    
    thread_id = "test_scenario_2"
    if thread_id in _conversation_states:
        del _conversation_states[thread_id]
    
    # Step 1: User reports medical symptom
    print("\n[Step 1] User: 'I am having redness in my elbow. I had come for a steroid injection last week.'")
    result1 = run_conversation("I am having redness in my elbow. I had come for a steroid injection last week.", thread_id=thread_id)
    response1 = result1.get("response", "")
    state1 = result1.get("state", {})
    print(f"  → Agent: {response1[:200]}...")
    
    # Verify: Should trigger handoff/escalation
    checks = []
    if state1.get("handoff") or "connect you" in response1.lower() or "staff member" in response1.lower():
        checks.append("✓ Handoff/escalation triggered")
    else:
        checks.append("✗ Handoff/escalation NOT triggered")
    
    print("\n  Results:")
    for check in checks:
        print(f"    {check}")
    
    return all("✓" in check for check in checks)


def test_scenario_faq_and_exit():
    """
    Sample-3: FAQ and graceful exit
    
    Expected flow:
    1. User asks about parking (FAQ)
    2. Agent responds
    3. User says "No, thank you" - should exit gracefully
    """
    print("\n" + "=" * 80)
    print("TEST SCENARIO: FAQ and graceful exit")
    print("=" * 80)
    
    thread_id = "test_scenario_3"
    if thread_id in _conversation_states:
        del _conversation_states[thread_id]
    
    # Step 1: User asks about parking
    print("\n[Step 1] User: 'I have an appointment tomorrow, is there free parking available?'")
    result1 = run_conversation("I have an appointment tomorrow, is there free parking available?", thread_id=thread_id)
    response1 = result1.get("response", "")
    print(f"  → Agent: {response1[:200]}...")
    
    # Verify: Should answer parking question
    checks = []
    if "parking" in response1.lower():
        checks.append("✓ Parking question answered")
    else:
        checks.append("✗ Parking question NOT answered")
    
    # Step 2: User says "No, thank you" - should exit
    print("\n[Step 2] User: 'No, thank you'")
    result2 = run_conversation("No, thank you", thread_id=thread_id)
    response2 = result2.get("response", "")
    state2 = result2.get("state", {})
    print(f"  → Agent: {response2[:200]}...")
    
    # Verify: Should exit gracefully
    if state2.get("done") or "thank you" in response2.lower() or "contact" in response2.lower():
        checks.append("✓ Graceful exit")
    else:
        checks.append("✗ NOT exited gracefully")
    
    print("\n  Results:")
    for check in checks:
        print(f"    {check}")
    
    return all("✓" in check for check in checks)


def test_scenario_confusion():
    """
    Sample-4: Confusion escalation
    
    Expected flow:
    1. User wants to book US Abdomen
    2. User answers "Yes" multiple times (confusion)
    3. Should trigger escalation
    """
    print("\n" + "=" * 80)
    print("TEST SCENARIO: Confusion escalation")
    print("=" * 80)
    
    thread_id = "test_scenario_4"
    if thread_id in _conversation_states:
        del _conversation_states[thread_id]
    
    # Step 1: User wants to book US Abdomen
    print("\n[Step 1] User: 'I want to booking an appointment for US Abdomen'")
    result1 = run_conversation("I want to booking an appointment for US Abdomen", thread_id=thread_id)
    response1 = result1.get("response", "")
    print(f"  → Agent: {response1[:200]}...")
    
    # Step 2-4: User says "Yes" multiple times
    print("\n[Step 2-4] User: 'Yes' (multiple times)")
    result2 = run_conversation("Yes", thread_id=thread_id)
    result3 = run_conversation("Yes", thread_id=thread_id)
    result4 = run_conversation("Yes", thread_id=thread_id)
    
    response4 = result4.get("response", "")
    state4 = result4.get("state", {})
    print(f"  → Agent (after multiple 'Yes'): {response4[:200]}...")
    
    # Verify: Should eventually trigger escalation or show confusion handling
    checks = []
    if state4.get("handoff") or "connect you" in response4.lower() or "staff member" in response4.lower() or "sorry" in response4.lower():
        checks.append("✓ Escalation or confusion handling triggered")
    else:
        checks.append("✗ Escalation NOT triggered")
    
    print("\n  Results:")
    for check in checks:
        print(f"    {check}")
    
    return all("✓" in check for check in checks)


def test_scenario_no_scan_specified():
    """
    Sample-5: Booking without scan specification - detailed guidance flow
    
    Expected flow:
    1. User wants to book for tomorrow (no scan specified)
    2. Agent asks for scan details from referral letter
    3. User says "I DID NOT UNDERSTAND"
    4. Agent provides detailed guidance
    5. User says "HOLD ON" - agent should wait
    6. User eventually provides scan name
    7. Agent confirms and starts workflow
    """
    print("\n" + "=" * 80)
    print("TEST SCENARIO: Booking without scan specification - detailed guidance")
    print("=" * 80)
    
    thread_id = "test_scenario_5"
    if thread_id in _conversation_states:
        del _conversation_states[thread_id]
    
    # Step 1: User wants to book for tomorrow
    print("\n[Step 1] User: 'I want to booking an appointment FOR TOMORROW'")
    result1 = run_conversation("I want to booking an appointment FOR TOMORROW", thread_id=thread_id)
    response1 = result1.get("response", "")
    print(f"  → Agent: {response1[:200]}...")
    
    # Verify: Should ask for scan details
    checks = []
    if "referral letter" in response1.lower() or "scan as mentioned" in response1.lower():
        checks.append("✓ Asked for scan details from referral letter")
    else:
        checks.append("✗ Did NOT ask for scan details")
    
    # Step 2: User says "I DID NOT UNDERSTAND"
    print("\n[Step 2] User: 'I DID NOT UNDERSTAND'")
    result2 = run_conversation("I DID NOT UNDERSTAND", thread_id=thread_id)
    response2 = result2.get("response", "")
    print(f"  → Agent: {response2[:200]}...")
    
    # Verify: Should provide detailed guidance
    if "request from your doctor" in response2.lower() or "requested test" in response2.lower() or "requested scan" in response2.lower():
        checks.append("✓ Provided detailed guidance")
    else:
        checks.append("✗ Did NOT provide detailed guidance")
    
    # Step 3: User says "HOLD ON"
    print("\n[Step 3] User: 'HOLD ON'")
    result3 = run_conversation("HOLD ON", thread_id=thread_id)
    response3 = result3.get("response", "")
    print(f"  → Agent: {response3[:200]}...")
    
    # Verify: Should acknowledge and wait
    if "wait" in response3.lower() or "sure" in response3.lower() or "take your time" in response3.lower():
        checks.append("✓ Acknowledged and waiting")
    else:
        checks.append("✗ Did NOT acknowledge wait request")
    
    # Step 4: User provides scan name
    print("\n[Step 4] User: 'YES PLEASE. IT IS ULTRASOUND ABDOMEN'")
    result4 = run_conversation("YES PLEASE. IT IS ULTRASOUND ABDOMEN", thread_id=thread_id)
    response4 = result4.get("response", "")
    state4 = result4.get("state", {})
    print(f"  → Agent: {response4[:200]}...")
    
    # Verify: Should confirm scan and start workflow
    if "ultrasound abdomen" in response4.lower() or state4.get("workflow_started") or state4.get("current_node"):
        checks.append("✓ Confirmed scan and started workflow")
    else:
        checks.append("✗ Did NOT confirm scan or start workflow")
    
    print("\n  Results:")
    for check in checks:
        print(f"    {check}")
    
    return all("✓" in check for check in checks)


def test_exam_selection_no_faq():
    """
    Test that selecting a specific exam (e.g., "MRI Brain") does NOT generate FAQ
    """
    print("\n" + "=" * 80)
    print("TEST SCENARIO: Exam selection should NOT trigger FAQ")
    print("=" * 80)
    
    thread_id = "test_exam_selection"
    if thread_id in _conversation_states:
        del _conversation_states[thread_id]
    
    # Step 1: User says "I want to book an MRI"
    print("\n[Step 1] User: 'I want to book an MRI'")
    result1 = run_conversation("I want to book an MRI", thread_id=thread_id)
    response1 = result1.get("response", "")
    print(f"  → Agent: {response1[:200]}...")
    
    # Step 2: User selects "MRI Brain"
    print("\n[Step 2] User: 'MRI Brain'")
    result2 = run_conversation("MRI Brain", thread_id=thread_id)
    response2 = result2.get("response", "")
    state2 = result2.get("state", {})
    print(f"  → Agent: {response2[:200]}...")
    
    # Check for FAQ keywords
    faq_keywords = [
        "non-invasive", "magnets and radio waves", "preparation",
        "what to expect", "procedure details", "typically takes",
        "lie on a table", "slides into"
    ]
    
    faq_detected = any(keyword in response2.lower() for keyword in faq_keywords)
    
    checks = []
    if not faq_detected:
        checks.append("✓ No FAQ detected")
    else:
        checks.append("✗ FAQ detected (should NOT appear for exam selection)")
    
    if state2.get("workflow_started") and state2.get("workflow_id") == "MRI_BRAIN_V1":
        checks.append("✓ Workflow started correctly")
    else:
        checks.append("✗ Workflow did NOT start correctly")
    
    print("\n  Results:")
    for check in checks:
        print(f"    {check}")
    
    return all("✓" in check for check in checks)


def test_basic_workflow():
    """
    Test basic workflow completion for abdominal ultrasound
    """
    print("\n" + "=" * 80)
    print("TEST SCENARIO: Basic workflow completion")
    print("=" * 80)
    
    thread_id = str(uuid.uuid4())
    
    conversation = [
        ("I need an abdominal ultrasound", "User requests exam"),
        ("35", "User provides age"),
        ("female", "User provides gender"),
        ("yes", "User consents to male sonographer"),
        ("yes", "User confirms fasting is okay"),
    ]
    
    checks = []
    for i, (user_input, description) in enumerate(conversation, 1):
        print(f"\n[Turn {i}] {description}")
        print(f"  User: {user_input}")
        
        try:
            result = run_conversation(user_input, thread_id)
            response = result.get('response', '')
            print(f"  → Agent: {response[:150]}...")
            
            if result.get('done'):
                checks.append("✓ Workflow completed successfully")
                print("\n  ✓ Workflow completed!")
                break
                
        except Exception as e:
            checks.append(f"✗ Error: {e}")
            print(f"  ✗ Error: {e}")
            break
    
    print("\n  Results:")
    for check in checks:
        print(f"    {check}")
    
    return all("✓" in check for check in checks) and any("completed" in check for check in checks)


# =============================================================================
# TEST RUNNER
# =============================================================================

def run_all_tests():
    """Run all test scenarios."""
    print("\n" + "=" * 80)
    print("OLIVIA V2 - COMPREHENSIVE TEST SUITE")
    print("=" * 80)
    
    # Initialize system
    try:
        registry, router, app = initialize_system()
        print(f"\n✓ System initialized")
        print(f"✓ Loaded {len(registry.list_workflows())} workflow(s)")
    except Exception as e:
        print(f"\n✗ System initialization failed: {e}")
        return False
    
    results = {}
    
    tests = [
        ("Booking with Cost Inquiry", test_scenario_booking_with_cost_inquiry),
        ("Medical Symptom Escalation", test_scenario_medical_symptom),
        ("FAQ and Graceful Exit", test_scenario_faq_and_exit),
        ("Confusion Handling", test_scenario_confusion),
        ("No Scan Specified", test_scenario_no_scan_specified),
        ("Exam Selection (No FAQ)", test_exam_selection_no_faq),
        ("Basic Workflow", test_basic_workflow),
    ]
    
    for test_name, test_func in tests:
        try:
            results[test_name] = test_func()
        except Exception as e:
            print(f"\n✗ {test_name} failed with error: {e}")
            import traceback
            traceback.print_exc()
            results[test_name] = False
    
    # Print summary
    print("\n" + "=" * 80)
    print("TEST SUMMARY")
    print("=" * 80)
    
    passed = sum(1 for v in results.values() if v)
    total = len(results)
    
    for test_name, result in results.items():
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"  {test_name}: {status}")
    
    print(f"\n  Total: {passed}/{total} tests passed")
    print("=" * 80)
    
    return passed == total


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
