
import sys
import os
from pathlib import Path
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "voice_to_json_app"))

dotenv_path = PROJECT_ROOT / "voice_to_json_app" / ".env"
load_dotenv(dotenv_path, override=True)

from dspy_trainset import trainset
from dspy_modules import load_compiled_expert

def run_targeted_test():
    print("Loading Compiled Expert...")
    try:
        expert = load_compiled_expert()
    except Exception as e:
        print(f"Failed to load expert: {e}")
        return

    # Indices of interest (0-based)
    # Failures: 4(#3), 18(#17), 22(#21), 27(#26), 28(#27)
    # New: 31(#30), 32(#31), 33(#32)
    indices = [3, 17, 21, 26, 27, 30, 31, 32]
    
    print(f"\nRunning Targeted Test on {len(indices)} examples...")
    
    passed = 0
    
    for idx in indices:
        if idx >= len(trainset):
            print(f"Index {idx} out of range")
            continue
            
        ex = trainset[idx]
        print(f"\n--- Test {idx+1}: {ex.scenario_id} + {ex.problem_id} ---")
        print(f"Input: {ex.user_input[:50]}...")
        
        try:
            pred = expert(user_input=ex.user_input)
            
            print(f"Pred: {pred.scenario_id} + {pred.problem_id}")
            print(f"Reasoning: {pred.reasoning[:100]}...")
            
            # Simple validation
            sc_match = ex.scenario_id in pred.scenario_id
            pr_match = ex.problem_id in pred.problem_id
            
            if sc_match and pr_match:
                print("✅ PASS")
                passed += 1
            else:
                print(f"❌ FAIL (Exp: {ex.scenario_id}/{ex.problem_id} vs Act: {pred.scenario_id}/{pred.problem_id})")
                
        except Exception as e:
            print(f"Error: {e}")

    print(f"\nTotal Passed: {passed}/{len(indices)}")

if __name__ == "__main__":
    run_targeted_test()
