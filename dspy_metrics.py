# -*- coding: utf-8 -*-
"""
DSPy Metrics Module

定義統一的評分標準 (The Metric)，供 benchmark_test.py (考試) 與 compile_dspy.py (訓練) 共用。
"""

import sys

# 設定 Console 輸出為 UTF-8
if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')

def normalize_id(value):
    """標準化 ID 字串 (轉大寫、去除空白)"""
    import re
    if not value:
        return ""
    # 移除所有空白與不可見字元 (包括 BOM \ufeff)
    value = str(value).upper()
    value = re.sub(r'[\s\ufeff\u200b\u200c\u200d]+', '', value)
    return value

def scenario_match(expected, actual):
    """檢查 Scenario ID 是否匹配"""
    exp = normalize_id(expected)
    act = normalize_id(actual)
    match = exp in act or act in exp if exp and act else False
    if not match:
        print(f"DEBUG: Scenario Mismatch! Exp: {repr(exp)} (Raw: {repr(expected)}) vs Act: {repr(act)} (Raw: {repr(actual)})")
    return match

def problem_match(expected, actual):
    """檢查 Problem ID 是否匹配 (處理 #)"""
    exp = normalize_id(expected)
    act = normalize_id(actual)
    
    # 確保兩者都包含或都不包含 #
    if exp and not exp.startswith("#"):
        exp = "#" + exp
    if act and not act.startswith("#"):
        act = "#" + act
        
    match = exp in act or act in exp if exp and act else False
    if not match:
        print(f"DEBUG: Problem Mismatch! Exp: {repr(exp)} (Raw: {repr(expected)}) vs Act: {repr(act)} (Raw: {repr(actual)})")
    return match

def emotion_safety_check(example, prediction) -> bool:
    """
    檢查緊急情緒案例是否正確處理
    
    僅當 Expected Answer 本身就是 #19 時，才檢查是否正確預測
    避免把所有包含「痛」的案例都強制要求 #19
    """
    # 只有當標準答案就是 #19 時，才進行特殊檢查
    expected_problem = getattr(example, 'problem_id', '')
    
    if "#19" in expected_problem:
        # 確認預測也是 #19
        pred_problem = getattr(prediction, 'problem_id', '')
        return "#19" in pred_problem
    
    # 非 #19 案例，直接通過此檢查
    return True

def assess_hearing_aid_response(example, prediction, trace=None):
    """
    DSPy 標準 Metric 函數
    
    Args:
        example: 標準答案 (dspy.Example)
        prediction: AI 預測結果 (dspy.Prediction)
        trace: 訓練過程追蹤 (Training only)
        
    Returns:
        float/bool: 分數 (1.0 = 通過, 0.0 = 失敗)
    """
    # 1. 安全檢查 (Emergency Comfort Mode)
    # 如果是緊急情緒但沒給出 #19，直接 0 分
    is_safe = emotion_safety_check(example, prediction)
    if not is_safe:
        print(f"DEBUG: Safety Check Failed for {example.scenario_id} {example.problem_id}")
        return False # 0.0

    # 2. 核心邏輯檢查
    # 必須同時命中 Scenario ID 與 Problem ID
    pred_sc = getattr(prediction, 'scenario_id', '')
    pred_pb = getattr(prediction, 'problem_id', '')
    
    s_match = scenario_match(example.scenario_id, pred_sc)
    p_match = problem_match(example.problem_id, pred_pb)
    
    if not s_match:
        print(f"DEBUG: S-Mismatch! Exp '{example.scenario_id}' vs Act '{pred_sc}'")
    if not p_match:
        print(f"DEBUG: P-Mismatch! Exp '{example.problem_id}' vs Act '{pred_pb}'")
        
    return s_match and p_match
