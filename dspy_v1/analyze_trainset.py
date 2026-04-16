# -*- coding: utf-8 -*-
"""
Trainset 分析與評估工具

分析 dspy_trainset.py 的組成、分布和品質
"""

import sys
from pathlib import Path
from collections import Counter, defaultdict

# 設定 UTF-8 輸出
if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')

# 先匯入 dspy
import dspy

# 匯入訓練集
sys.path.insert(0, str(Path(__file__).parent))
from dspy_trainset import trainset

print("=" * 80)
print("DSPy Trainset 分析報告")
print("=" * 80)
print()

# 基本統計
total_examples = len(trainset)
print(f"📊 基本統計")
print(f"   總範例數: {total_examples}")
print()

# 分析 Problem ID 分布
problem_ids = [ex.problem_id for ex in trainset]
problem_counter = Counter(problem_ids)

print(f"📋 Problem ID 分布 (共 {len(problem_counter)} 種)")
print(f"   {'Problem ID':<15} {'數量':<8} {'百分比':<10} {'視覺化'}")
print(f"   {'-'*60}")
for pid, count in problem_counter.most_common():
    percentage = (count / total_examples) * 100
    bar = '█' * int(percentage / 2)
    print(f"   {pid:<15} {count:<8} {percentage:>6.1f}%    {bar}")
print()

# 分析 Scenario ID 分布
scenario_ids = [ex.scenario_id for ex in trainset]
scenario_counter = Counter(scenario_ids)

print(f"🌍 Scenario ID 分布 (共 {len(scenario_counter)} 種)")
print(f"   {'Scenario ID':<15} {'數量':<8} {'百分比':<10} {'視覺化'}")
print(f"   {'-'*60}")
for sid, count in scenario_counter.most_common():
    percentage = (count / total_examples) * 100
    bar = '█' * int(percentage / 2)
    print(f"   {sid:<15} {count:<8} {percentage:>6.1f}%    {bar}")
print()

# 分析輸入長度分布
input_lengths = [len(ex.user_input) for ex in trainset]
avg_length = sum(input_lengths) / len(input_lengths)
min_length = min(input_lengths)
max_length = max(input_lengths)

print(f"📏 User Input 長度分析")
print(f"   平均長度: {avg_length:.1f} 字元")
print(f"   最短: {min_length} 字元")
print(f"   最長: {max_length} 字元")
print()

# 找出最短和最長的範例
shortest_ex = min(trainset, key=lambda x: len(x.user_input))
longest_ex = max(trainset, key=lambda x: len(x.user_input))

print(f"   最短範例 ({len(shortest_ex.user_input)} 字):")
print(f"   「{shortest_ex.user_input}」")
print()
print(f"   最長範例 ({len(longest_ex.user_input)} 字):")
print(f"   「{longest_ex.user_input[:80]}...」")
print()

# 長度分布統計
length_ranges = {
    '極短 (1-10字)': 0,
    '短 (11-20字)': 0,
    '中等 (21-40字)': 0,
    '長 (41-80字)': 0,
    '極長 (80+字)': 0
}

for length in input_lengths:
    if length <= 10:
        length_ranges['極短 (1-10字)'] += 1
    elif length <= 20:
        length_ranges['短 (11-20字)'] += 1
    elif length <= 40:
        length_ranges['中等 (21-40字)'] += 1
    elif length <= 80:
        length_ranges['長 (41-80字)'] += 1
    else:
        length_ranges['極長 (80+字)'] += 1

print(f"📊 長度分布")
print(f"   {'範圍':<20} {'數量':<8} {'百分比':<10} {'視覺化'}")
print(f"   {'-'*60}")
for range_name, count in length_ranges.items():
    percentage = (count / total_examples) * 100
    bar = '█' * int(percentage / 2)
    print(f"   {range_name:<20} {count:<8} {percentage:>6.1f}%    {bar}")
print()

# 分析覆蓋率
print(f"🎯 覆蓋率分析")
print(f"   Problem ID 覆蓋: {len(problem_counter)} 種")
print(f"   Scenario 覆蓋: {len(scenario_counter)} 種")
print()

# 找出代表性不足的 Problem ID (< 3 個範例)
underrepresented = [pid for pid, count in problem_counter.items() if count < 3]
if underrepresented:
    print(f"⚠️  代表性不足的 Problem ID (< 3 個範例):")
    for pid in underrepresented:
        count = problem_counter[pid]
        print(f"   {pid}: {count} 個範例")
    print()

# 檢查是否有重複的 user_input
user_inputs = [ex.user_input for ex in trainset]
input_counter = Counter(user_inputs)
duplicates = {inp: count for inp, count in input_counter.items() if count > 1}

if duplicates:
    print(f"⚠️  發現重複的 User Input:")
    for inp, count in sorted(duplicates.items(), key=lambda x: x[1], reverse=True):
        print(f"   「{inp[:50]}...」 出現 {count} 次")
    print()
else:
    print(f"✅ 無重複的 User Input")
    print()

# Problem ID 與 Scenario 的對應關係
pid_scenario_map = defaultdict(set)
for ex in trainset:
    pid_scenario_map[ex.problem_id].add(ex.scenario_id)

print(f"🔗 Problem ID 與 Scenario 對應")
multi_scenario_pids = {pid: scenarios for pid, scenarios in pid_scenario_map.items() if len(scenarios) > 1}
if multi_scenario_pids:
    print(f"   以下 Problem ID 出現在多個 Scenario 中:")
    for pid, scenarios in sorted(multi_scenario_pids.items()):
        print(f"   {pid}: {', '.join(sorted(scenarios))}")
else:
    print(f"   每個 Problem ID 只對應單一 Scenario")
print()

# 總結評估
print("=" * 80)
print("📝 總結評估")
print("=" * 80)
print()

quality_score = 0
max_score = 5

# 評估 1: 總量
if total_examples >= 80:
    print("✅ 訓練集總量充足 (≥80)")
    quality_score += 1
elif total_examples >= 50:
    print("⚠️  訓練集總量中等 (50-79)")
    quality_score += 0.5
else:
    print("❌ 訓練集總量不足 (<50)")

# 評估 2: 分布均衡性
max_count = max(problem_counter.values())
min_count = min(problem_counter.values())
balance_ratio = min_count / max_count if max_count > 0 else 0

if balance_ratio >= 0.5:
    print("✅ Problem ID 分布均衡 (比例 ≥0.5)")
    quality_score += 1
elif balance_ratio >= 0.3:
    print("⚠️  Problem ID 分布尚可 (比例 0.3-0.5)")
    quality_score += 0.5
else:
    print("❌ Problem ID 分布不均衡 (比例 <0.3)")

# 評估 3: 長度多樣性
if len(length_ranges) >= 4 and all(count > 0 for count in length_ranges.values()):
    print("✅ 輸入長度多樣化")
    quality_score += 1
elif sum(1 for count in length_ranges.values() if count > 0) >= 3:
    print("⚠️  輸入長度多樣性中等")
    quality_score += 0.5
else:
    print("❌ 輸入長度缺乏多樣性")

# 評估 4: 無重複
if not duplicates:
    print("✅ 無重複範例")
    quality_score += 1
else:
    print(f"❌ 存在 {len(duplicates)} 個重複範例")

# 評估 5: 覆蓋率
if len(problem_counter) >= 12:
    print("✅ Problem ID 覆蓋率高 (≥12)")
    quality_score += 1
elif len(problem_counter) >= 8:
    print("⚠️  Problem ID 覆蓋率中等 (8-11)")
    quality_score += 0.5
else:
    print("❌ Problem ID 覆蓋率不足 (<8)")

print()
print(f"📊 總體品質評分: {quality_score:.1f} / {max_score}")
print()

# 品質評級
if quality_score >= 4.5:
    grade = "優秀 (A)"
    emoji = "🌟"
elif quality_score >= 3.5:
    grade = "良好 (B)"
    emoji = "✨"
elif quality_score >= 2.5:
    grade = "尚可 (C)"
    emoji = "⚡"
else:
    grade = "需改進 (D)"
    emoji = "⚠️"

print(f"{emoji} 品質評級: {grade}")
print()

print("=" * 80)
