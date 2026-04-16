# -*- coding: utf-8 -*-
"""
測試 DSPy Prompt 長度

檢查編譯時實際發送給 LLM 的 Prompt 有多長
"""

import os
import sys
from pathlib import Path
from dotenv import load_dotenv

# 設定 Console 輸出為 UTF-8
if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')

# 載入環境變數
load_dotenv(Path(__file__).parent / "voice_to_json_app" / ".env")

import dspy

# 匯入模組
sys.path.insert(0, str(Path(__file__).parent / "voice_to_json_app"))
from dspy_modules import HearingAidExpert

# 匯入訓練集
from dspy_trainset import trainset

# 配置 DSPy LM
API_KEY = os.getenv("GEMINI_API_KEY")
lm = dspy.LM("gemini/gemini-3-flash-preview", api_key=API_KEY, max_tokens=4096, temperature=1.0)
dspy.configure(lm=lm)

print("=" * 80)
print("DSPy Prompt 長度診斷工具")
print("=" * 80)
print()

# 建立基礎 Module
base_expert = HearingAidExpert()
print(f"✓ 建立 HearingAidExpert 實例")
print(f"✓ 訓練集大小: {len(trainset)} 個範例")
print()

# 測試第一個訓練範例
test_input = trainset[0].user_input
print(f"測試輸入: {test_input}")
print()

# 執行推論
print("執行推論中...")
try:
    result = base_expert(user_input=test_input)
    print("✓ 推論完成")
    print()
    
    # 顯示結果
    print("推論結果:")
    print(f"  scenario_id: {result.scenario_id}")
    print(f"  problem_id: {result.problem_id}")
    print(f"  emotion: {result.emotion}")
    print()
    
except Exception as e:
    print(f"✗ 推論失敗: {e}")
    print()

# 檢查 LM 歷史記錄
print("=" * 80)
print("檢查最後一次 API 調用的 Prompt")
print("=" * 80)
print()

# 取得最後一次調用
history = lm.history
if history:
    last_call = history[-1]
    
    # 提取 prompt
    if 'prompt' in last_call:
        prompt = last_call['prompt']
    elif 'messages' in last_call:
        # Gemini API 可能使用 messages 格式
        messages = last_call['messages']
        if isinstance(messages, list) and len(messages) > 0:
            prompt = messages[0].get('content', '')
        else:
            prompt = str(messages)
    else:
        prompt = str(last_call)
    
    # 計算長度
    prompt_length = len(prompt)
    prompt_chars = len(prompt)
    prompt_tokens_estimate = prompt_chars // 4  # 粗略估算 (1 token ≈ 4 chars)
    
    print(f"Prompt 統計:")
    print(f"  字元數: {prompt_chars:,}")
    print(f"  預估 Token 數: {prompt_tokens_estimate:,}")
    print()
    
    # 顯示 Prompt 前 500 字元
    print("Prompt 前 500 字元:")
    print("-" * 80)
    print(prompt[:500])
    print("-" * 80)
    print()
    
    # 顯示 Prompt 後 500 字元
    print("Prompt 後 500 字元:")
    print("-" * 80)
    print(prompt[-500:])
    print("-" * 80)
    print()
    
    # 儲存完整 prompt 到檔案
    output_file = Path(__file__).parent / "prompt_inspection.txt"
    with open(output_file, "w", encoding="utf-8") as f:
        f.write("=" * 80 + "\n")
        f.write("完整 Prompt 內容\n")
        f.write("=" * 80 + "\n\n")
        f.write(prompt)
    
    print(f"✓ 完整 Prompt 已儲存至: {output_file}")
    print()
    
else:
    print("✗ 未找到歷史記錄")
    print()

print("=" * 80)
print("診斷完成")
print("=" * 80)
