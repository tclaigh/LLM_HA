# -*- coding: utf-8 -*-
"""
DSPy 獨立測試集生成器

基於現有的 dspy_trainset.py，為每個範例生成語言變體，
用於驗證模型的泛化能力 (Generalization)。
"""

import os
import sys
import json
from pathlib import Path
from dotenv import load_dotenv

# 設定 UTF-8 輸出
if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')

# 載入環境變數
load_dotenv(Path(__file__).parent / "voice_to_json_app" / ".env")

from google import genai

# 初始化 Gemini client
API_KEY = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
client = genai.Client(api_key=API_KEY)

# 匯入現有 trainset
sys.path.insert(0, str(Path(__file__).parent))
from dspy_trainset import trainset


def generate_variants(original_input: str, scenario_id: str, problem_id: str, num_variants: int = 3) -> list[str]:
    """為單一輸入生成語言變體
    
    Args:
        original_input: 原始用戶輸入
        scenario_id: 場景 ID (用於提供上下文)
        problem_id: 問題 ID (用於提供上下文)
        num_variants: 要生成的變體數量
        
    Returns:
        變體列表
    """
    prompt = f"""你是一位語言專家。請為以下助聽器使用者的抱怨生成 {num_variants} 個變體。

原始輸入："{original_input}"
場景：{scenario_id}
問題類型：{problem_id}

## 嚴格要求：
1. **保持核心意思**：變體必須描述相同的問題與場景
2. **改變表達方式**：使用不同的詞彙、語氣、句式
3. **三種風格**：
   - 變體1：極簡版（5-10字，如：「太吵了」）
   - 變體2：口語版（15-25字，如日常對話）
   - 變體3：詳細版（30-50字，完整描述情境）
4. **繁體中文**：不要使用台語、英文或其他語言

## 好的變體範例：
原始：「餐廳太吵，聽不清楚朋友說話」
變體1：「吃飯太吵」（極簡）
變體2：「餐廳吵到我聽不到朋友講話」（口語）
變體3：「跟朋友在餐廳聚餐的時候，背景噪音實在太大聲了，他們說什麼我都聽不清楚」（詳細）

每個變體一行，不要編號，不要說明："""

    try:
        response = client.models.generate_content(
            model="gemini-3-flash-preview",
            contents=prompt
        )
        
        # 解析回應
        lines = response.text.strip().split('\n')
        variants = [line.strip() for line in lines if line.strip()]
        return variants[:num_variants]
    except Exception as e:
        print(f"[ERROR] Failed to generate variants for: {original_input[:30]}... - {e}")
        return []


def generate_testset(output_file: str = "dspy_testset.py", variants_per_example: int = 3):
    """生成完整的測試集
    
    Args:
        output_file: 輸出檔案名稱
        variants_per_example: 每個範例的變體數量
    """
    print("=" * 80)
    print("DSPy 獨立測試集生成器")
    print("=" * 80)
    print(f"訓練集大小: {len(trainset)}")
    print(f"每個範例生成變體數: {variants_per_example}")
    print(f"預期測試集大小: {len(trainset) * variants_per_example}")
    print()
    
    testset_examples = []
    
    for idx, example in enumerate(trainset, 1):
        print(f"[{idx}/{len(trainset)}] 處理範例: {example.user_input[:40]}...")
        
        # 生成變體
        variants = generate_variants(
            example.user_input,
            example.scenario_id,
            example.problem_id,
            num_variants=variants_per_example
        )
        
        if not variants:
            print(f"  ⚠️  生成失敗，跳過此範例")
            continue
        
        # 為每個變體創建測試案例
        for v_idx, variant_input in enumerate(variants, 1):
            testset_examples.append({
                "user_input": variant_input,
                "scenario_id": example.scenario_id,
                "problem_id": example.problem_id,
                "reasoning": f"Variant {v_idx} of Example {idx}",
                "adjustment": example.adjustment,
                "source_example_id": idx
            })
            print(f"  ✓ 變體 {v_idx}: {variant_input[:50]}...")
        
        print()
    
    # 寫入檔案
    output_path = Path(__file__).parent / output_file
    with open(output_path, "w", encoding="utf-8") as f:
        f.write('# -*- coding: utf-8 -*-\n')
        f.write('"""\n')
        f.write('DSPy 獨立測試集 (Independent Test Set)\n')
        f.write('\n')
        f.write(f'此測試集包含 {len(testset_examples)} 個範例，\n')
        f.write('由訓練集的語言變體自動生成，用於驗證模型泛化能力。\n')
        f.write('"""\n\n')
        f.write('import dspy\n\n')
        f.write('testset = [\n')
        
        for ex in testset_examples:
            f.write('    dspy.Example(\n')
            f.write(f'        user_input="{ex["user_input"]}",\n')
            f.write(f'        scenario_id="{ex["scenario_id"]}",\n')
            f.write(f'        problem_id="{ex["problem_id"]}",\n')
            f.write(f'        reasoning="{ex["reasoning"]}",\n')
            f.write(f'        adjustment={json.dumps(ex["adjustment"], ensure_ascii=False)}\n')
            f.write('    ).with_inputs("user_input"),\n\n')
        
        f.write(']\n')
    
    print("=" * 80)
    print(f"✅ 測試集生成完成！")
    print(f"   檔案位置: {output_path}")
    print(f"   測試案例數: {len(testset_examples)}")
    print("=" * 80)


if __name__ == "__main__":
    generate_testset()
