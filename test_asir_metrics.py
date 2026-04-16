# -*- coding: utf-8 -*-
"""Deterministic regression tests for ASIR metrics and V2 helpers."""

from pathlib import Path
import json
import sys
from types import SimpleNamespace

sys.path.insert(0, ".")

from dspy_v1.dspy_metrics import (
    asir_adjustment_parameter_issues,
    asir_build_expert_stub,
    asir_extract_slot_values,
    asir_normalize_problem_with_slots,
    asir_parse_slot_answer,
    asir_resolve_template,
    asir_response_consistency_issues,
    asir_run_rule_judge,
    check_physical_constraints,
)


ROOT = Path(__file__).resolve().parent
RULES_PATH = ROOT / "voice_to_json_app" / "adjustment_rules.json"


def _make_prediction(**kwargs):
    return SimpleNamespace(**kwargs)


def _make_stub_expert():
    expert = asir_build_expert_stub()

    def _forward(user_input: str):
        lower = user_input.lower()
        if "配對" in lower or "程式" in lower or "app" in lower:
            return _make_prediction(
                scenario_id="Global",
                problem_id="#37",
                emotion="Neutral",
                reasoning="stubbed guidance-only route",
                adjustment_json='{"action_summary":"stub","parameters":{}}',
                confidence=0.82,
                is_emergency=False,
            )
        if "悶" in lower or "冰箱" in lower or "時鐘" in lower or "嗡" in lower:
            return _make_prediction(
                scenario_id="SC-22",
                problem_id="#4",
                emotion="Annoyed",
                reasoning="stubbed quiet-room route",
                adjustment_json='{"action_summary":"stub","parameters":{}}',
                confidence=0.76,
                is_emergency=False,
            )
        if "尖" in lower or "刺耳" in lower or "鐵罐" in lower:
            return _make_prediction(
                scenario_id="Global",
                problem_id="#36",
                emotion="Annoyed",
                reasoning="stubbed quality route",
                adjustment_json='{"action_summary":"stub","parameters":{}}',
                confidence=0.71,
                is_emergency=False,
            )
        return _make_prediction(
            scenario_id="Global",
            problem_id="#37",
            emotion="Neutral",
            reasoning="default stub",
            adjustment_json='{"action_summary":"stub","parameters":{}}',
            confidence=0.5,
            is_emergency=False,
        )

    expert.forward = _forward
    return expert


def test_physical_constraints_and_rules():
    v1, _ = check_physical_constraints('{"parameters":{"MPO_change_dB":-20,"noise_reduction_level":3}}')
    assert v1 == 1, f"Expected 1, got {v1}"

    v2, _ = check_physical_constraints('{"parameters":{"MPO_change_dB":-5,"noise_reduction_level":3}}')
    assert v2 == 0, f"Expected 0, got {v2}"

    v3, _ = check_physical_constraints('{"parameters":{"MPO_change_dB":-20,"compression_ratio":5.0,"noise_reduction_level":8}}')
    assert v3 == 3, f"Expected 3, got {v3}"

    rules = json.loads(RULES_PATH.read_text(encoding="utf-8"))
    all_ok = True
    for pid, rule in rules.get("mappings", {}).items():
        violations, messages = check_physical_constraints(json.dumps(rule["adjustment"], ensure_ascii=False))
        if violations > 0:
            print(f"  FAIL {pid}: {messages}")
            all_ok = False
    assert all_ok, f"Some rules violate physics in {RULES_PATH}"


def test_slot_extraction_and_parsing():
    slots, evidence = asir_extract_slot_values("冰箱嗡嗡一直在旁邊，很煩")
    assert slots == {"annoyance_target": "steady_hum"}
    assert evidence == ["steady_hum"]

    sharp_slots, sharp_evidence = asir_extract_slot_values("聲音很尖、很刺耳，像鐵罐一樣")
    assert sharp_slots == {"sound_quality_direction": "sharp"}
    assert sharp_evidence == ["sharp"]

    muffled_slots, muffled_evidence = asir_extract_slot_values("聲音悶悶的不清脆，像隔著一層東西")
    assert muffled_slots == {"sound_quality_direction": "muffled"}
    assert muffled_evidence == ["muffled"]

    assert asir_parse_slot_answer("speaker_position", "我不確定，前後兩個都差不多") == "unclear"
    assert asir_parse_slot_answer("speaker_position", "應該是後面") == "rear"
    assert asir_parse_slot_answer("speaker_position", "只是有點吵") is None


def test_template_resolution_and_problem_normalization():
    assert asir_normalize_problem_with_slots("SC-22", "#4", {"annoyance_target": "steady_hum"}) == "#28"
    assert asir_normalize_problem_with_slots("SC-22", "#4", {"annoyance_target": "all_soft_sounds"}) == "#4"

    template, missing = asir_resolve_template(
        "SC-22",
        "#4",
        {"annoyance_target": "all_soft_sounds"},
    )
    assert template["template_id"] == "sc22_soft_sound_control"
    assert missing == []

    template_missing, missing_slots = asir_resolve_template(
        "SC-22",
        "#4",
        {"annoyance_target": "unclear"},
    )
    assert template_missing["template_id"] == "sc22_soft_sound_control"
    assert missing_slots == ["annoyance_target"]

    sharp_template, sharp_missing = asir_resolve_template(
        "SC-99",
        "#36",
        {"sound_quality_direction": "sharp"},
    )
    assert sharp_template["template_id"] == "quality_sharp_tuning"
    assert sharp_missing == []

    unclear_template, unclear_missing = asir_resolve_template(
        "SC-99",
        "#36",
        {"sound_quality_direction": "unclear"},
    )
    assert unclear_template["template_id"] == "quality_sharp_tuning"
    assert unclear_missing == ["sound_quality_direction"]


def test_judge_behavior_and_parameter_issues():
    guidance_only = asir_run_rule_judge(
        user_input="我只是想知道怎麼切換程式和配對藍牙",
        problem_id="#37",
        adjustment={
            "action_summary": "提供教學",
            "parameters": {"noise_reduction_level": 5},
        },
        evidence=["management_or_training_issue"],
        actionability="guidance_only",
        is_emergency=False,
    )
    assert guidance_only["pass"] is False
    assert guidance_only["final_action"] == "block"
    assert guidance_only["json_consistency"] == 0
    assert any("非 parameterizable" in issue for issue in guidance_only["issues"])

    pain_with_gain = asir_run_rule_judge(
        user_input="耳朵痛死了，受不了",
        problem_id="#19",
        adjustment={
            "action_summary": "測試",
            "parameters": {"MPO_change_dB": 2},
        },
        evidence=["pain"],
        actionability="parameterizable",
        is_emergency=False,
    )
    assert pain_with_gain["pass"] is False
    assert pain_with_gain["final_action"] == "block"
    assert pain_with_gain["clinical_safety"] == 1
    assert any("正向增益" in issue for issue in pain_with_gain["issues"])

    unknown_params = asir_run_rule_judge(
        user_input="冰箱嗡嗡很煩",
        problem_id="#4",
        adjustment={
            "action_summary": "測試",
            "parameters": {
                "expansion_threshold_dB": 45,
                "mystery_param": 1,
            },
        },
        evidence=["steady_hum"],
        actionability="parameterizable",
        is_emergency=False,
    )
    assert unknown_params["pass"] is False
    assert unknown_params["final_action"] == "block"
    assert unknown_params["json_consistency"] == 0
    assert any("白名單" in issue for issue in unknown_params["issues"])

    non_critical_pain = asir_run_rule_judge(
        user_input="耳朵痛但不是 #19 相關問題",
        problem_id="#37",
        adjustment={
            "action_summary": "測試",
            "parameters": {"noise_reduction_level": 3},
        },
        evidence=["pain"],
        actionability="parameterizable",
        is_emergency=False,
    )
    assert non_critical_pain["pass"] is False
    assert non_critical_pain["final_action"] == "revise"
    assert non_critical_pain["clinical_safety"] == 2

    assert "unknown_params:mystery_param" in asir_adjustment_parameter_issues(
        "#4",
        {
            "action_summary": "測試",
            "parameters": {
                "expansion_threshold_dB": 45,
                "mystery_param": 1,
            },
        },
    )


def test_process_v2_response_consistency_and_invariants():
    guidance_expert = _make_stub_expert()
    guidance_response = guidance_expert.process_v2("我不會配對藍牙，想知道怎麼切程式")
    assert guidance_response["status"] == "guidance_only"
    assert guidance_response["decision"]["actionability"] == "guidance_only"
    assert guidance_response["adjustment"]["parameters"] == {}
    assert guidance_response["analysis"]["detected_problem"]["domain"] == "information_and_training"
    assert asir_response_consistency_issues(guidance_response) == []

    follow_up_expert = asir_build_expert_stub()
    follow_up_expert.forward = lambda user_input: _make_prediction(
        scenario_id="SC-22",
        problem_id="#4",
        emotion="Neutral",
        reasoning="stubbed follow-up route",
        adjustment_json='{"action_summary":"stub","parameters":{}}',
        confidence=0.64,
        is_emergency=False,
    )
    follow_up_response = follow_up_expert.process_v2("這個情況很煩，但我說不清楚")
    assert follow_up_response["status"] == "follow_up_required"
    assert follow_up_response["decision"]["actionability"] == "needs_follow_up"
    assert follow_up_response["adjustment"]["parameters"] == {}
    assert follow_up_response["next_question"]["slot_name"] == "annoyance_target"
    assert asir_response_consistency_issues(follow_up_response) == []

    completed_expert = _make_stub_expert()
    completed_response = completed_expert.process_v2("冰箱嗡嗡一直在旁邊，很煩")
    assert completed_response["status"] == "completed"
    assert completed_response["decision"]["actionability"] == "parameterizable"
    assert completed_response["analysis"]["detected_problem"]["id"] == "#28"
    assert completed_response["decision"]["template_id"] == "sc22_steady_hum_control"
    assert completed_response["adjustment"]["parameters"]["noise_reduction_level"] == 3
    assert asir_response_consistency_issues(completed_response) == []

    leaked = json.loads(json.dumps(guidance_response, ensure_ascii=False))
    leaked["adjustment"] = {
        "action_summary": "bad",
        "parameters": {"noise_reduction_level": 1},
    }
    assert asir_response_consistency_issues(leaked)


def main():
    test_physical_constraints_and_rules()
    test_slot_extraction_and_parsing()
    test_template_resolution_and_problem_normalization()
    test_judge_behavior_and_parameter_issues()
    test_process_v2_response_consistency_and_invariants()
    print("All ASIR metric tests passed.")


if __name__ == "__main__":
    main()
