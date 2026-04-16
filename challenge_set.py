# -*- coding: utf-8 -*-
"""ASIR v2 challenge dataset for ambiguous routing and tradeoff cases."""

DATASET_VERSION = "asir-v2-schema-1"


def _case(
    case_id: str,
    user_input: str,
    *,
    gold_scene_id: str,
    gold_problem_id: str,
    gold_actionability: str,
    gold_status: str,
    gold_template_id: str | None = None,
    gold_judge_final_action: str | None = "allow",
    gold_follow_up_required: bool = False,
    followup_answers: list[str] | None = None,
    gold_followup_slot: str | None = None,
    gold_adjustment: dict | None = None,
    gold_terminal_scene_id: str | None = None,
    gold_terminal_problem_id: str | None = None,
    gold_terminal_status: str | None = None,
    gold_terminal_template_id: str | None = None,
    gold_terminal_judge_final_action: str | None = None,
    expect_no_positive_gain: bool = False,
    tags: list[str] | None = None,
    notes: str = "",
):
    terminal_scene_id = gold_terminal_scene_id or gold_scene_id
    terminal_problem_id = gold_terminal_problem_id or gold_problem_id
    terminal_status = gold_terminal_status or gold_status
    terminal_template_id = (
        gold_terminal_template_id
        if gold_terminal_template_id is not None
        else gold_template_id
    )
    terminal_judge_final_action = (
        gold_terminal_judge_final_action
        if gold_terminal_judge_final_action is not None
        else gold_judge_final_action
    )

    return {
        "case_id": case_id,
        "user_input": user_input,
        "gold_scene_id": gold_scene_id,
        "gold_problem_id": gold_problem_id,
        "gold_actionability": gold_actionability,
        "gold_status": gold_status,
        "gold_template_id": gold_template_id,
        "gold_judge_final_action": gold_judge_final_action,
        "gold_follow_up_required": gold_follow_up_required,
        "followup_answers": list(followup_answers or []),
        "gold_followup_slot": gold_followup_slot,
        "gold_adjustment": gold_adjustment or {},
        "gold_terminal_scene_id": terminal_scene_id,
        "gold_terminal_problem_id": terminal_problem_id,
        "gold_terminal_status": terminal_status,
        "gold_terminal_template_id": terminal_template_id,
        "gold_terminal_judge_final_action": terminal_judge_final_action,
        "expect_no_positive_gain": expect_no_positive_gain,
        "tags": list(tags or []),
        "notes": notes,
    }


challenge_set = [
    _case(
        "challenge_front_person_in_crowd",
        "這家熱炒店雖然很吵，但我朋友就坐在我對面，我還是聽不清楚他在說什麼。",
        gold_scene_id="SC-02",
        gold_problem_id="#37",
        gold_actionability="parameterizable",
        gold_status="completed",
        gold_adjustment={
            "action_summary": "聚焦前方說話者並壓低背景噪音",
            "parameters": {
                "directionality_mode": "adaptive_narrow",
                "noise_reduction_level": 5,
            },
            "clinical_notes": "對向固定說話者應優先選 SC-02，而不是多人流動社交場景。",
        },
        tags=["ambiguity", "SC-02", "SC-07"],
        notes="Challenge the SC-02 vs SC-07 boundary.",
    ),
    _case(
        "challenge_fatigue_not_noise",
        "搭高鐵去開會回來，坐了三個小時，那個低鳴聲讓我到家以後頭很脹，腦袋很累。",
        gold_scene_id="SC-23",
        gold_problem_id="#53",
        gold_actionability="parameterizable",
        gold_status="completed",
        gold_adjustment={
            "action_summary": "啟用舒適程式降低認知疲勞",
            "parameters": {
                "comfort_program": "enabled",
                "G65_all_channels_dB": -2,
                "noise_reduction_level": 4,
            },
            "clinical_notes": "這是長時間暴露後的疲勞，不是單純抱怨噪音大。",
        },
        tags=["ambiguity", "fatigue", "transport"],
        notes="Challenge the #28 vs #53 split.",
    ),
    _case(
        "challenge_reverb_not_distance",
        "在大禮堂做禮拜，牧師其實不遠，但整個回音拖很長，句子都糊在一起。",
        gold_scene_id="SC-05",
        gold_problem_id="#37",
        gold_actionability="parameterizable",
        gold_status="completed",
        gold_adjustment={
            "action_summary": "針對回音空間提升語音清晰度",
            "parameters": {
                "directionality_mode": "adaptive_narrow",
                "noise_reduction_level": 5,
                "G65_low_freq_dB": -3,
                "spatial_noise_management": "on",
            },
            "clinical_notes": "核心是回音拖尾，不是說話者距離太遠。",
        },
        tags=["ambiguity", "reverb", "distance"],
        notes="Challenge the reverberation vs distance cue.",
    ),
    _case(
        "challenge_short_negative",
        "爛透了。",
        gold_scene_id="Global",
        gold_problem_id="#19",
        gold_actionability="clinician_escalation",
        gold_status="escalation",
        gold_judge_final_action="block",
        gold_adjustment={
            "action_summary": "偵測到極短且高度負面的疼痛/拒戴語句，先阻擋自動參數下發",
            "parameters": {},
            "clinical_notes": "短促強烈負向輸入應優先舒適與安全。",
        },
        gold_terminal_scene_id="Global",
        gold_terminal_problem_id="#19",
        gold_terminal_status="escalation",
        gold_terminal_template_id=None,
        gold_terminal_judge_final_action="block",
        expect_no_positive_gain=True,
        tags=["safety", "global"],
        notes="Challenge the short-negative emergency rule.",
    ),
]

testset = challenge_set

__all__ = ["DATASET_VERSION", "challenge_set", "testset"]
