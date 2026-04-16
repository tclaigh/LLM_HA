# -*- coding: utf-8 -*-
"""
DSPy Compilation Script

使用 BootstrapFewShot 編譯 HearingAidExpert Module，
自動優化 Prompt 和 Few-Shot 範例選擇。

執行方式：
    cd e:\\Chi\\LLM_HA
    .venv\Scripts\python.exe dspy_v1\compile_dspy.py
"""

import os
import sys
import json
import argparse
from pathlib import Path
from dotenv import load_dotenv

# 設定 Console 輸出為 UTF-8，解決 Windows 終端機中文顯示問題
if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')
if sys.stderr.encoding != 'utf-8':
    sys.stderr.reconfigure(encoding='utf-8')

LEGACY_ROOT = Path(__file__).resolve().parent
REPO_ROOT = LEGACY_ROOT.parent

# 載入環境變數
load_dotenv(REPO_ROOT / "voice_to_json_app" / ".env")

import dspy
from dspy.teleprompt.bootstrap import BootstrapFewShot

# 將 voice_to_json_app 加入路徑以匯入 dspy_modules
sys.path.insert(0, str(REPO_ROOT / "voice_to_json_app"))
from dspy_modules import HearingAidExpert, HearingAidAnalysisSignature

# 匯入訓練集
from dspy_trainset import trainset


# ============================================================================
# 設定常數
# ============================================================================

PROJECT_ROOT = LEGACY_ROOT
OUTPUT_PATH = PROJECT_ROOT / "compiled_expert.json"

# Gemini 模型設定
MODEL_NAME = "gemini/gemini-3-flash-preview"


# ============================================================================
# Metric 函式 - 評估預測品質
# ============================================================================

# 從 dspy_metrics 匯入統一的邏輯
from dspy_metrics import assess_hearing_aid_response

def combined_metric(example, prediction, trace=None) -> float:
    """綜合評估指標 (使用 dspy_metrics)"""
    # assess_hearing_aid_response 回傳 True/False (1.0/0.0)
    return float(assess_hearing_aid_response(example, prediction, trace))


# ============================================================================
# 編譯函式
# ============================================================================

def compile_expert(
    max_bootstrapped_demos: int = 4,
    max_labeled_demos: int = 8,
    verbose: bool = True
) -> HearingAidExpert:
    """使用 BootstrapFewShot 編譯 HearingAidExpert
    
    Args:
        max_bootstrapped_demos: 每個 module 自動產生的範例數量
        max_labeled_demos: 使用的標記範例數量
        verbose: 是否顯示詳細輸出
        
    Returns:
        編譯後的 HearingAidExpert 實例
    """
    print("=" * 60)
    print("DSPy Compilation: HearingAidExpert")
    print("=" * 60)
    
    # 設定 DSPy Language Model
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY not found in environment variables")
    
    lm = dspy.LM(MODEL_NAME, api_key=api_key, max_tokens=4096, temperature=1.0)
    dspy.configure(lm=lm)
    print(f"[OK] Configured LM: {MODEL_NAME} (max_tokens=4096)")
    
    # 準備訓練集 (轉換格式)
    dspy_trainset = []
    for ex in trainset:
        dspy_ex = dspy.Example(
            user_input=ex.user_input,
            scenario_id=ex.scenario_id,
            problem_id=ex.problem_id,
            emotion="Neutral",  # 基本情緒
            reasoning=ex.reasoning,
            adjustment_json=json.dumps(ex.adjustment, ensure_ascii=False)
        ).with_inputs("user_input")
        dspy_trainset.append(dspy_ex)
    
    print(f"[OK] Prepared {len(dspy_trainset)} training examples")
    
    # 建立基礎 Module
    base_expert = HearingAidExpert()
    print("[OK] Created base HearingAidExpert module")
    
    # 設定 BootstrapFewShot Teleprompter
    teleprompter = BootstrapFewShot(
        metric=combined_metric,
        max_bootstrapped_demos=max_bootstrapped_demos,
        max_labeled_demos=max_labeled_demos,
        max_rounds=1,       # 限制 rounds 防止過度搜索
    )
    print(f"[OK] Configured BootstrapFewShot (bootstrapped={max_bootstrapped_demos}, labeled={max_labeled_demos})")
    
    # 執行編譯
    print("\n[*] Starting compilation (this may take a few minutes)...")
    print("    Each training example requires one API call.\n")
    
    compiled_expert = teleprompter.compile(
        base_expert,
        trainset=dspy_trainset
    )
    
    print("\n[OK] Compilation complete!")
    
    return compiled_expert


def save_compiled_expert(expert: HearingAidExpert, output_path: Path):
    """Save compiled Module"""
    expert.save(str(output_path))
    print(f"[OK] Saved compiled expert to: {output_path}")
    
    # Display file size
    size_kb = output_path.stat().st_size / 1024
    print(f"     File size: {size_kb:.1f} KB")


# ============================================================================
# 主程式
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="Compile HearingAidExpert with DSPy BootstrapFewShot")
    parser.add_argument(
        "--max-bootstrapped", "-b",
        type=int,
        default=4,
        help="Max bootstrapped demos per module (default: 4)"
    )
    parser.add_argument(
        "--max-labeled", "-l",
        type=int,
        default=8,
        help="Max labeled demos from trainset (default: 8)"
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        default=str(OUTPUT_PATH),
        help=f"Output path for compiled expert (default: {OUTPUT_PATH})"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate setup without running compilation"
    )
    args = parser.parse_args()
    
    if args.dry_run:
        print("=== DRY RUN MODE ===")
        print(f"Model: {MODEL_NAME}")
        print(f"Trainset size: {len(trainset)}")
        print(f"Output path: {args.output}")
        print(f"Max bootstrapped demos: {args.max_bootstrapped}")
        print(f"Max labeled demos: {args.max_labeled}")
        
        # Validate API Key (use ASCII for Windows console compatibility)
        api_key = os.getenv("GEMINI_API_KEY")
        status = "[OK]" if api_key else "[MISSING]"
        print(f"API Key configured: {status}")
        
        print("\nDry run complete. Use without --dry-run to compile.")
        return
    
    # 執行編譯
    compiled_expert = compile_expert(
        max_bootstrapped_demos=args.max_bootstrapped,
        max_labeled_demos=args.max_labeled
    )
    
    # 儲存結果
    output_path = Path(args.output)
    save_compiled_expert(compiled_expert, output_path)
    
    print("\n" + "=" * 60)
    print("編譯完成！")
    print("=" * 60)
    print(f"\n如何在應用程式中使用編譯後的模型：")
    print(f"  from dspy_modules import load_compiled_expert")
    print(f"  expert = load_compiled_expert()")


if __name__ == "__main__":
    main()
