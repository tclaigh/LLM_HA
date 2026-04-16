# -*- coding: utf-8 -*-
"""
Trainset Variant Generator

使用 Gemini API 為現有 trainset 生成語言變體。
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
API_KEY = os.getenv("GEMINI_API_KEY")
client = genai.Client(api_key=API_KEY)

# 匯入現有 trainset
sys.path.insert(0, str(Path(__file__).parent))
from dspy_trainset import trainset


def generate_variants(original_input: str, num_variants: int = 3) -> list[str]:
    """為單一輸入生成語言變體
    
    Args:
        original_input: 原始用戶輸入
        num_variants: 要生成的變體數量
        
    Returns:
        變體列表
    """
    prompt = f"""你是一位語言專家。請為以下助聽器使用者的抱怨生成 {num_variants} 個變體。

原始輸入："{original_input}"

## 嚴格要求：
1. **必須簡短**：每個變體最多 15 個字
2. **必須口語化**：用日常生活中老人家會說的話
3. **只用中文**：不要使用台語、英文或其他語言
4. **保持核心問題**：但用不同的表達方式
5. **風格變化**：
   - 一個極簡版（如：「太吵了」）
   - 一個情緒版（如：「吵死了！」）
   - 一個平淡版（如：「有點吵」）

## 好的範例：
- 「聽不到」
- 「耳朵痛」  
- 「太大聲」
- 「嗡嗡響」
- 「講話聽不清楚」
- 「聲音破破的」

## 不要的範例：
❌ 「吵甲聽無」（台語）
❌ 「我在餐廳吃飯的時候發現背景的聲音太吵導致我聽不清楚」（太長）

每個變體一行，不要編號，不要說明："""

    try:
        response = client.models.generate_content(
            model="gemini-3-flash-preview",
            contents=prompt
        )
        
        # 解析回應
        lines = response.text.strip().split('\n')
        # 過濾掉太長的變體
        variants = [line.strip() for line in lines if line.strip() and len(line.strip()) <= 30]
        return variants[:num_variants]
    except Exception as e:
        print(f"[ERROR] Failed to generate variants: {e}")
        return []


def generate_all_variants(sample_size: int = 10, variants_per_example: int = 2):
    """為部分 trainset 生成變體
    
    Args:
        sample_size: 要處理的範例數量
        variants_per_example: 每個範例的變體數量
    """
    print("=" * 60)
    print("Trainset Variant Generator")
    print("=" * 60)
    print(f"Total trainset size: {len(trainset)}")
    print(f"Sample size: {sample_size}")
    print(f"Variants per example: {variants_per_example}")
    print()
    
    # 選取樣本（避免重複的 problem_id）
    seen_problems = set()
    samples = []
    for ex in trainset:
        if ex.problem_id not in seen_problems:
            samples.append(ex)
            seen_problems.add(ex.problem_id)
        if len(samples) >= sample_size:
            break
    
    results = []
    
    for i, ex in enumerate(samples):
        print(f"[{i+1}/{len(samples)}] Processing: {ex.user_input[:30]}...")
        
        variants = generate_variants(ex.user_input, variants_per_example)
        
        for variant in variants:
            results.append({
                "original": ex.user_input,
                "variant": variant,
                "scenario_id": ex.scenario_id,
                "problem_id": ex.problem_id,
                "reasoning": ex.reasoning,
                "adjustment": ex.adjustment
            })
            print(f"    → {variant[:50]}...")
    
    # 儲存結果
    output_path = Path(__file__).parent / "generated_variants.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    print()
    print(f"[OK] Generated {len(results)} variants")
    print(f"[OK] Saved to: {output_path}")
    
    return results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Generate trainset variants using LLM")
    parser.add_argument("--sample", "-s", type=int, default=10, 
                        help="Number of examples to process (default: 10)")
    parser.add_argument("--variants", "-v", type=int, default=2,
                        help="Variants per example (default: 2)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Show what would be processed without calling API")
    args = parser.parse_args()
    
    if args.dry_run:
        print("=== DRY RUN ===")
        print(f"Would process {args.sample} examples")
        print(f"Would generate {args.variants} variants each")
        print(f"Estimated API calls: {args.sample}")
        print(f"Estimated new examples: {args.sample * args.variants}")
    else:
        generate_all_variants(args.sample, args.variants)
