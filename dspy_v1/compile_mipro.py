# -*- coding: utf-8 -*-
"""
MIPROv2 Compilation Script

使用 MIPROv2 優化器自動優化 Signature 指令與 Few-shot 範例。
Teacher: gemini-3-flash-preview (統一模型設定)
Student: gemini-3-flash-preview (執行任務)
"""

import os
import sys
import json
import argparse
from pathlib import Path
from dotenv import load_dotenv

# 設定 Console 輸出為 UTF-8
if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')
if sys.stderr.encoding != 'utf-8':
    sys.stderr.reconfigure(encoding='utf-8')

LEGACY_ROOT = Path(__file__).resolve().parent
REPO_ROOT = LEGACY_ROOT.parent

# 載入環境變數
load_dotenv(REPO_ROOT / "voice_to_json_app" / ".env")

import dspy

# 將 voice_to_json_app 加入路徑以匯入 dspy_modules
sys.path.insert(0, str(REPO_ROOT / "voice_to_json_app"))
from dspy_modules import HearingAidExpert
from dspy_trainset import trainset
from dspy_metrics import assess_hearing_aid_response
from safe_mipro import SafeMIPROv2

# ============================================================================
# 設定常數
# ============================================================================

PROJECT_ROOT = LEGACY_ROOT
OUTPUT_PATH = PROJECT_ROOT / "compiled_expert_mipro.json"

TEACHER_MODEL = "gemini/gemini-3-flash-preview"
STUDENT_MODEL = "gemini/gemini-3-flash-preview"

# ============================================================================
# Metric 函式
# ============================================================================

def combined_metric(example, prediction, trace=None) -> float:
    return float(assess_hearing_aid_response(example, prediction, trace))

# ============================================================================
# 編譯函式
# ============================================================================

def compile_with_mipro(
    num_trials: int = 10,
    max_bootstrapped_demos: int = 2,
    max_labeled_demos: int = 4,
    verbose: bool = True
):
    print("=" * 60)
    print(f"DSPy MIPROv2 Compilation: HearingAidExpert")
    print(f"Trials: {num_trials}")
    print("=" * 60)
    
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY not found")
    
    # 設定 Teacher 與 Student LM
    teacher_lm = dspy.LM(TEACHER_MODEL, api_key=api_key, max_tokens=4096, temperature=1.0)
    student_lm = dspy.LM(STUDENT_MODEL, api_key=api_key, max_tokens=4096, temperature=1.0)
    
    # 全域配置為 Student
    dspy.configure(lm=student_lm)
    
    print(f"[OK] Teacher: {TEACHER_MODEL}")
    print(f"[OK] Student: {STUDENT_MODEL}")
    
    # 準備訓練集
    dspy_trainset = []
    for ex in trainset:
        dspy_ex = dspy.Example(
            user_input=ex.user_input,
            scenario_id=ex.scenario_id,
            problem_id=ex.problem_id,
            emotion="Neutral",
            reasoning=ex.reasoning,
            adjustment_json=json.dumps(ex.adjustment, ensure_ascii=False)
        ).with_inputs("user_input")
        dspy_trainset.append(dspy_ex)
    
    print(f"[OK] Prepared {len(dspy_trainset)} training examples")
    
    # 建立基礎 Module
    base_expert = HearingAidExpert()
    
    # 設定 MIPROv2
    teleprompter = SafeMIPROv2(
        teacher_settings={'lm': teacher_lm},
        metric=combined_metric,
        num_candidates=10, # 指令候選量
        max_bootstrapped_demos=max_bootstrapped_demos,
        max_labeled_demos=max_labeled_demos,
    )
    
    print(f"[*] Starting MIPROv2 optimization (this will take a while)...")
    
    compiled_expert = teleprompter.compile(
        base_expert,
        trainset=dspy_trainset,
        num_trials=num_trials,
        max_bootstrapped_demos=max_bootstrapped_demos,
        max_labeled_demos=max_labeled_demos,
        requires_permission_to_run=False # 在腳本中自動執行
    )
    
    print("\n[OK] MIPROv2 Compilation complete!")
    return compiled_expert

def main():
    parser = argparse.ArgumentParser(description="Compile with MIPROv2")
    parser.add_argument("--trials", "-t", type=int, default=10, help="Number of trials")
    parser.add_argument("--output", "-o", type=str, default=str(OUTPUT_PATH))
    args = parser.parse_args()
    
    compiled_expert = compile_with_mipro(num_trials=args.trials)
    
    output_path = Path(args.output)
    compiled_expert.save(str(output_path))
    print(f"[OK] Saved to {output_path}")

if __name__ == "__main__":
    main()
