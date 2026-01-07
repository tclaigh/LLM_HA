import requests
import json
import time

# Defined test cases based on adjustment_rules.json
TEST_CASES = [
    {
        "input": "這裡好吵，我根本聽不到朋友說話，背景噪音太大了。", # Triggers #37
        "expected_problem": "#37",
        "expected_params": {
          "noise_reduction": "max",
          "directionality": "narrow"
        }
    },
    {
        "input": "我在開車，聽不到後座的人說話。", # Triggers #51
        "expected_problem": "#51",
        "expected_params": {
          "directionality": "omnidirectional"
        }
    },
    {
        "input": "風好大，呼呼聲蓋過了所有聲音。", # Triggers #76
        "expected_problem": "#76",
        "expected_params": {
          "wind_block": "max"
        }
    },
    {
        "input": "這音樂聽起來破破的，失真很嚴重。", # Triggers #11
        "expected_problem": "#11",
        "expected_params": {
          "program": "music",
          "compression": "linear"
        }
    }
]

API_URL = "http://localhost:8000/process-text"

def run_tests():
    print("Starting verification tests...")
    passed_count = 0
    
    for i, test in enumerate(TEST_CASES):
        print(f"\n--- Test Case {i+1} ---")
        print(f"Input: {test['input']}")
        
        try:
            response = requests.post(API_URL, json={"text": test['input']})
            if response.status_code != 200:
                print(f"FAILED: API Error {response.status_code} - {response.text}")
                continue
                
            result = response.json()
            
            # 1. Verify Problem Identification
            detected_id = result.get("analysis", {}).get("detected_problem", {}).get("id")
            print(f"Detected Problem: {detected_id}")
            
            if detected_id != test["expected_problem"]:
                print(f"WARNING: Problem ID mismatch. Expected {test['expected_problem']}, got {detected_id}")
                # We continue to check parameters regardless, as LLM might infer correctly anyway
            
            # 2. Verify Key Parameters
            actual_params = result.get("adjustment", {}).get("parameters", {})
            print(f"Actual Params: {json.dumps(actual_params, ensure_ascii=False)}")
            
            all_params_match = True
            for key, expected_val in test["expected_params"].items():
                actual_val = actual_params.get(key)
                # Loose string matching (ignore case)
                if str(actual_val).lower() != str(expected_val).lower():
                     print(f"MISMATCH: {key} -> Expected '{expected_val}', Got '{actual_val}'")
                     all_params_match = False
            
            if all_params_match:
                print("PASSED: Parameters match rules.")
                passed_count += 1
            else:
                print("FAILED: Parameter mismatch.")

        except Exception as e:
            print(f"EXCEPTION: {e}")

    print(f"\nSummary: {passed_count}/{len(TEST_CASES)} tests passed.")

if __name__ == "__main__":
    # Ensure server is running before executing this script
    run_tests()
