# -*- coding: utf-8 -*-
"""
DSPy Metrics Module

定義統一的評分標準 (The Metric)，供 benchmark_test.py (考試) 與 compile_dspy.py (訓練) 共用。
"""

import sys
from pathlib import Path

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

def normalize_problem_id(value):
    """標準化 Problem ID，並統一成 # 開頭格式。"""
    normalized = normalize_id(value)
    if normalized and not normalized.startswith("#"):
        normalized = "#" + normalized
    return normalized

def exact_normalized_match(expected, actual):
    """以正規化後的完全相等比較 ID。"""
    exp = normalize_id(expected)
    act = normalize_id(actual)
    return bool(exp and act and exp == act)

def scenario_match(expected, actual):
    """檢查 Scenario ID 是否匹配"""
    exp = normalize_id(expected)
    act = normalize_id(actual)
    match = exact_normalized_match(expected, actual)
    if not match:
        print(f"DEBUG: Scenario Mismatch! Exp: {repr(exp)} (Raw: {repr(expected)}) vs Act: {repr(act)} (Raw: {repr(actual)})")
    return match

def problem_match(expected, actual):
    """檢查 Problem ID 是否匹配 (處理 #)"""
    exp = normalize_problem_id(expected)
    act = normalize_problem_id(actual)
    match = bool(exp and act and exp == act)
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


# ============================================================================
# ASIR 版 Metric — 包含物理約束與 confidence 檢查
# ============================================================================

# 物理約束常數（基於 NAL-NL2 與 AAA 指引）
PHYSICAL_CONSTRAINTS = {
    "MPO_change_dB": {"min": -15, "max": 5},        # MPO 調整範圍
    "G50_all_channels_dB": {"min": -10, "max": 10},  # 軟聲增益調整
    "G65_all_channels_dB": {"min": -10, "max": 10},  # 中等增益調整
    "G65_low_freq_dB": {"min": -10, "max": 5},       # 低頻增益
    "G65_high_freq_dB": {"min": -10, "max": 5},      # 高頻增益
    "G80_all_channels_dB": {"min": -10, "max": 5},   # 大聲增益調整
    "compression_ratio": {"min": 1.0, "max": 4.0},   # 壓縮比範圍
    "noise_reduction_level": {"min": 0, "max": 5},   # 降噪等級
}


def check_physical_constraints(adjustment_json: str) -> tuple:
    """
    檢查調整參數是否違反物理約束

    Returns:
        (violations_count, violation_messages)
    """
    import json
    violations = []

    try:
        adj = json.loads(adjustment_json) if isinstance(adjustment_json, str) else adjustment_json
        params = adj.get("parameters", {})
    except (json.JSONDecodeError, AttributeError):
        return 0, []  # 無法解析時不扣分（由格式檢查處理）

    for param_name, limits in PHYSICAL_CONSTRAINTS.items():
        if param_name in params:
            value = params[param_name]
            if isinstance(value, (int, float)):
                if value < limits["min"] or value > limits["max"]:
                    violations.append(
                        f"物理約束違反: {param_name}={value}，"
                        f"允許範圍 [{limits['min']}, {limits['max']}]"
                    )

    return len(violations), violations


def assess_asir_response(example, prediction, trace=None):
    """
    ASIR 版 Metric：包含物理約束與 confidence 檢查

    評分結構（滿分 1.0）：
    - 0.4 分：scenario_id 匹配
    - 0.4 分：problem_id 匹配
    - 0.1 分：confidence >= 0.5（信心度合格獎勵）
    - 0.1 分：物理約束無違反
    - -0.1 分/條：物理約束違反扣分

    Args:
        example: 標準答案 (dspy.Example)
        prediction: ASIR 預測結果 (dspy.Prediction)
        trace: 訓練過程追蹤

    Returns:
        float: 分數 [0, 1]
    """
    score = 0.0

    # 1. 安全檢查（繼承）
    is_safe = emotion_safety_check(example, prediction)
    if not is_safe:
        return 0.0

    # 2. 核心匹配（scenario + problem = 0.8 分）
    pred_sc = getattr(prediction, 'scenario_id', '')
    pred_pb = getattr(prediction, 'problem_id', '')

    s_match = scenario_match(example.scenario_id, pred_sc)
    p_match = problem_match(example.problem_id, pred_pb)

    if s_match:
        score += 0.4
    if p_match:
        score += 0.4

    # 3. Confidence 檢查（0.1 分）
    confidence = getattr(prediction, 'confidence', None)
    if confidence is not None:
        try:
            conf_val = float(confidence)
            if conf_val >= 0.5:
                score += 0.1
        except (ValueError, TypeError):
            pass

    # 4. 物理約束檢查（0.1 分，有違反則扣分）
    adj_json = getattr(prediction, 'adjustment_json', '')
    n_violations, violation_msgs = check_physical_constraints(adj_json)
    if n_violations == 0:
        score += 0.1
    else:
        score -= 0.1 * n_violations
        for msg in violation_msgs:
            print(f"DEBUG: {msg}")

    # 限制在 [0, 1] 範圍
    score = max(0.0, min(1.0, score))

    # 訓練模式下返回 float，benchmark 模式返回 bool
    if trace is not None:
        return score
    else:
        # 向後相容：benchmark 用 bool 判斷（核心匹配通過即可）
        return s_match and p_match


# ============================================================================
# ASIR deterministic helpers
# ============================================================================

def _load_asir_module():
    """
    Lazy-load the ASIR module from voice_to_json_app without requiring callers
    to manage import paths themselves.
    """
    app_dir = Path(__file__).resolve().parent / "voice_to_json_app"
    if app_dir.exists():
        app_path = str(app_dir)
        if app_path not in sys.path:
            sys.path.insert(0, app_path)

    import asir_modules  # type: ignore

    return asir_modules


def asir_build_expert_stub(
    *,
    strategy_templates=None,
    slot_catalog=None,
    judge_rules=None,
    rules=None,
    conversation_store=None,
):
    """Build a lightweight ASIR expert shell for deterministic tests."""
    am = _load_asir_module()
    expert = am.ASIRHearingAidExpert.__new__(am.ASIRHearingAidExpert)
    expert.rules = rules if rules is not None else am._ADJUSTMENT_RULES.get("mappings", {})
    expert.strategy_templates = (
        strategy_templates if strategy_templates is not None else am._STRATEGY_TEMPLATES.get("templates", [])
    )
    expert.slot_catalog = slot_catalog if slot_catalog is not None else am._STRATEGY_TEMPLATES.get("slot_catalog", {})
    expert.judge_rules = judge_rules if judge_rules is not None else am._JUDGE_RULES
    expert.conversation_store = conversation_store if conversation_store is not None else am.ConversationStateStore()
    return expert


def asir_extract_slot_values(text: str):
    """Expose the ASIR slot extraction helper for deterministic validation."""
    am = _load_asir_module()
    return am._extract_slot_values(text)


def asir_parse_slot_answer(slot_name: str, answer_text: str):
    """Expose the ASIR slot-answer parser for deterministic validation."""
    am = _load_asir_module()
    return am._parse_slot_answer(slot_name, answer_text)


def asir_normalize_problem_with_slots(scene_id: str, problem_id: str, slot_values: dict) -> str:
    """Resolve SC-22 special cases through the same normalization path as ASIR."""
    expert = asir_build_expert_stub()
    return expert._normalize_problem_with_slots(scene_id, problem_id, slot_values)


def asir_resolve_template(
    scene_id: str,
    problem_id: str,
    slot_values: dict,
    *,
    strategy_templates=None,
):
    """Resolve the best ASIR strategy template with the production matching rules."""
    expert = asir_build_expert_stub(strategy_templates=strategy_templates)
    return expert._resolve_template(scene_id, problem_id, slot_values)


def asir_run_rule_judge(
    user_input: str,
    problem_id: str,
    adjustment: dict,
    evidence: list[str] | None = None,
    actionability: str = "parameterizable",
    is_emergency: bool = False,
    *,
    judge_rules=None,
):
    """Run the ASIR rule judge without needing a live model."""
    expert = asir_build_expert_stub(judge_rules=judge_rules)
    return expert._run_rule_judge(
        user_input=user_input,
        problem_id=problem_id,
        adjustment=adjustment,
        evidence=evidence or [],
        actionability=actionability,
        is_emergency=is_emergency,
    )


def asir_adjustment_parameter_issues(problem_id: str, adjustment: dict, *, judge_rules=None):
    """Return unknown parameters and physical constraint violations for an adjustment."""
    expert = asir_build_expert_stub(judge_rules=judge_rules)
    issues: list[str] = []

    params = adjustment.get("parameters", {}) if isinstance(adjustment, dict) else {}
    allowlist = expert.judge_rules.get("problem_parameter_allowlist", {}).get(problem_id, [])
    if isinstance(params, dict) and allowlist:
        unknown_params = sorted([key for key in params.keys() if key not in allowlist])
        if unknown_params:
            issues.append(f"unknown_params:{','.join(unknown_params)}")

    violation_count, violation_messages = check_physical_constraints(adjustment)
    if violation_count:
        issues.extend(violation_messages)

    return issues


def asir_response_consistency_issues(response: dict) -> list[str]:
    """Check response shape/invariants for deterministic ASIR validation."""
    issues: list[str] = []

    if not isinstance(response, dict):
        return ["response is not a dict"]

    status = response.get("status")
    decision = response.get("decision") or {}
    adjustment = response.get("adjustment") or {}
    analysis = response.get("analysis") or {}
    detected_problem = analysis.get("detected_problem") or {}

    params = adjustment.get("parameters", {}) if isinstance(adjustment, dict) else {}
    actionability = decision.get("actionability")
    domain = detected_problem.get("domain")

    if status == "guidance_only" and actionability != "guidance_only":
        issues.append("guidance_only status must carry guidance_only actionability")
    if status == "follow_up_required" and actionability != "needs_follow_up":
        issues.append("follow_up_required status must carry needs_follow_up actionability")
    if status == "completed" and actionability != "parameterizable":
        issues.append("completed status must carry parameterizable actionability")
    if actionability in {"guidance_only", "needs_follow_up", "clinician_escalation"} and params:
        issues.append("non-parameterizable response must not expose parameters")
    if actionability == "guidance_only" and domain != "information_and_training":
        issues.append("guidance_only responses must be rooted in information_and_training")

    return issues


def asir_response_is_consistent(response: dict) -> bool:
    """Convenience wrapper for response consistency checks."""
    return not asir_response_consistency_issues(response)
