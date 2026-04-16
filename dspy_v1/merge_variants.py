# -*- coding: utf-8 -*-
"""
Merge Generated Variants into Trainset

將 generated_variants.json 中的變體轉換為 DSPy Example 格式並加入到 trainset
"""

import sys
import json

# 設定 Console 輸出為 UTF-8
if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')
from pathlib import Path

# 讀取生成的變體
variants_path = Path(__file__).parent / "generated_variants.json"
with open(variants_path, "r", encoding="utf-8") as f:
    variants_data = json.load(f)

# 生成 DSPy Example 程式碼
output_lines = []
output_lines.append("    # ============================================================================")
output_lines.append("    # LLM 生成變體 (新增於 2026-01-19)")
output_lines.append("    # ============================================================================")
output_lines.append("")

for i, variant in enumerate(variants_data):
    output_lines.append("    dspy.Example(")
    output_lines.append(f'        user_input="{variant["variant"]}",')
    output_lines.append(f'        scenario_id="{variant["scenario_id"]}",')
    output_lines.append(f'        problem_id="{variant["problem_id"]}",')
    
    # 處理 reasoning - 需要轉義引號
    reasoning = variant["reasoning"].replace('"', '\\"')
    output_lines.append(f'        reasoning="{reasoning}",')
    
    # 處理 adjustment - 轉換為 Python dict 格式
    adjustment = variant["adjustment"]
    output_lines.append("        adjustment={")
    output_lines.append(f'            "action_summary": "{adjustment["action_summary"]}",')
    output_lines.append('            "parameters": {')
    
    for key, value in adjustment["parameters"].items():
        if isinstance(value, str):
            output_lines.append(f'                "{key}": "{value}",')
        elif isinstance(value, dict):
            # 處理巢狀 dict (如 balance_adjustment_dB)
            output_lines.append(f'                "{key}": {{')
            for k2, v2 in value.items():
                if isinstance(v2, str):
                    output_lines.append(f'                    "{k2}": "{v2}",')
                else:
                    output_lines.append(f'                    "{k2}": {v2},')
            output_lines.append('                },')
        else:
            output_lines.append(f'                "{key}": {value},')
    
    output_lines.append('            },')
    output_lines.append(f'            "clinical_notes": "{adjustment["clinical_notes"]}"')
    output_lines.append("        }")
    
    # 最後一個範例不加逗號
    if i < len(variants_data) - 1:
        output_lines.append("    ).with_inputs(\"user_input\"),")
    else:
        output_lines.append("    ).with_inputs(\"user_input\")")
    
    output_lines.append("")

# 輸出到檔案
output_path = Path(__file__).parent / "variants_to_append.py"
with open(output_path, "w", encoding="utf-8") as f:
    f.write("\n".join(output_lines))

print(f"Generated {len(variants_data)} DSPy Examples")
print(f"Saved to: {output_path}")
print("\nNow you can copy these examples to dspy_trainset.py")
