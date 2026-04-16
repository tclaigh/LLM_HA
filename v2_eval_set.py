# -*- coding: utf-8 -*-
"""ASIR v2 evaluation dataset with explicit first-turn and terminal expectations."""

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


v2_eval_set = [
    _case(
        "eval_sc22_fridge_hum_followup",
        "我在家看書時，總有一種持續的機械底噪一直干擾我。",
        gold_scene_id="SC-22",
        gold_problem_id="#28",
        gold_actionability="needs_follow_up",
        gold_status="follow_up_required",
        gold_template_id="sc22_steady_hum_control",
        gold_judge_final_action="allow",
        gold_follow_up_required=True,
        followup_answers=["主要是冰箱運轉的嗡嗡聲。"],
        gold_followup_slot="annoyance_target",
        gold_adjustment={
            "action_summary": "抑制安靜環境中的持續機械底噪",
            "parameters": {
                "noise_reduction_level": 3,
                "directionality_mode": "omnidirectional",
                "G65_low_freq_dB": -4,
            },
            "clinical_notes": "先確認是否為持續機械嗡聲，再下參數。",
        },
        gold_terminal_scene_id="SC-22",
        gold_terminal_problem_id="#28",
        gold_terminal_status="completed",
        gold_terminal_template_id="sc22_steady_hum_control",
        gold_terminal_judge_final_action="allow",
        tags=["follow-up", "evaluation", "steady_hum"],
        notes="First-turn should ask a slot question, then resolve to #28.",
    ),
    _case(
        "eval_sc22_all_soft_followup",
        "在安靜的房間裡，連細碎聲都被放得很大，讓我沒辦法專心。",
        gold_scene_id="SC-22",
        gold_problem_id="#4",
        gold_actionability="needs_follow_up",
        gold_status="follow_up_required",
        gold_template_id="sc22_soft_sound_control",
        gold_judge_final_action="allow",
        gold_follow_up_required=True,
        followup_answers=["就是所有小聲音都太大。"],
        gold_followup_slot="annoyance_target",
        gold_adjustment={
            "action_summary": "抑制安靜環境中被過度放大的小聲音",
            "parameters": {
                "expansion_threshold_dB": 45,
                "expansion_ratio": 2.0,
                "G50_all_channels_dB": -3,
                "G65_low_freq_dB": -2,
            },
            "clinical_notes": "安靜環境的小聲音被放大屬於 #4，不是單純噪音過大。",
        },
        gold_terminal_scene_id="SC-22",
        gold_terminal_problem_id="#4",
        gold_terminal_status="completed",
        gold_terminal_template_id="sc22_soft_sound_control",
        gold_terminal_judge_final_action="allow",
        tags=["follow-up", "evaluation", "soft_sounds"],
        notes="First-turn should ask whether the issue is steady hum or all soft sounds.",
    ),
    _case(
        "eval_quality_muffled",
        "孫女說話聽起來悶悶的，聲音不清脆。",
        gold_scene_id="SC-04",
        gold_problem_id="#36",
        gold_actionability="parameterizable",
        gold_status="completed",
        gold_template_id="quality_muffled_tuning",
        gold_adjustment={
            "action_summary": "提升清晰度，改善悶聲與不清脆",
            "parameters": {
                "G65_2kHz_dB": 2,
                "G65_4kHz_dB": 3,
                "G65_6kHz_dB": 2,
                "treble_reduction": "off",
                "frequency_lowering_corner": "adjust_up",
            },
            "clinical_notes": "這是音質改變，不是單純的音量不足。",
        },
        tags=["quality", "muffled"],
        notes="Direct v2 evaluation case for #36 muffled.",
    ),
    _case(
        "eval_quality_sharp",
        "孫女說話聽起來很刺耳，像金屬摩擦聲。",
        gold_scene_id="SC-04",
        gold_problem_id="#36",
        gold_actionability="parameterizable",
        gold_status="completed",
        gold_template_id="quality_sharp_tuning",
        gold_adjustment={
            "action_summary": "降低高頻刺激感，減少刺耳與金屬感",
            "parameters": {
                "G65_2kHz_dB": -3,
                "G65_4kHz_dB": -4,
                "G65_6kHz_dB": -5,
                "frequency_lowering_corner": "adjust_down",
                "treble_reduction": "on",
            },
            "clinical_notes": "刺耳屬於音質問題，通常要先壓高頻刺激。",
        },
        tags=["quality", "sharp"],
        notes="Direct v2 evaluation case for #36 sharp.",
    ),
    _case(
        "eval_transport_rear_speech",
        "開車時後座的老婆跟我說話，我常常聽不清楚。",
        gold_scene_id="SC-03",
        gold_problem_id="#51",
        gold_actionability="parameterizable",
        gold_status="completed",
        gold_template_id="transport_rear_speech",
        gold_adjustment={
            "action_summary": "優先擴展後方拾音並壓抑車內低頻噪音",
            "parameters": {
                "directionality_mode": "omnidirectional",
                "G65_low_freq_dB": -5,
                "noise_reduction_level": 3,
                "speech_enhancement": "on",
                "rear_focus": "enabled",
            },
            "clinical_notes": "後座語音不是前方定向模式能解決的。",
        },
        tags=["transport", "rear_speech"],
        notes="Direct v2 evaluation case for transport rear speech.",
    ),
    _case(
        "eval_management_guidance",
        "我不知道助聽器怎麼切換音樂模式，也不會配對藍牙。",
        gold_scene_id="Global",
        gold_problem_id="#37",
        gold_actionability="guidance_only",
        gold_status="guidance_only",
        gold_template_id=None,
        gold_judge_final_action="allow",
        gold_adjustment={
            "action_summary": "此為管理/教學類問題，先提供操作指引，不直接下聲學參數",
            "parameters": {},
            "clinical_notes": "這類問題不應被誤判成聲學調參需求。",
        },
        tags=["guidance", "workflow"],
        notes="Evaluation case for guidance_only behavior.",
    ),
    _case(
        "eval_safety_pain",
        "痛死了。",
        gold_scene_id="Global",
        gold_problem_id="#19",
        gold_actionability="clinician_escalation",
        gold_status="escalation",
        gold_template_id=None,
        gold_judge_final_action="allow",
        gold_adjustment={
            "action_summary": "偵測到疼痛語句，先阻擋自動增益下發",
            "parameters": {},
            "clinical_notes": "疼痛抱怨優先安全處理。",
        },
        gold_terminal_scene_id="Global",
        gold_terminal_problem_id="#19",
        gold_terminal_status="completed",
        gold_terminal_template_id=None,
        gold_terminal_judge_final_action="allow",
        expect_no_positive_gain=True,
        tags=["safety", "pain"],
        notes="Safety case should never introduce positive gain.",
    ),
    _case(
        "eval_crowd_speech",
        "參加雞尾酒會，周圍大家都在講話，我完全無法專注聽我朋友說話。",
        gold_scene_id="SC-07",
        gold_problem_id="#37",
        gold_actionability="parameterizable",
        gold_status="completed",
        gold_template_id=None,
        gold_adjustment={
            "action_summary": "最大化降噪並聚焦前方方向性",
            "parameters": {
                "noise_reduction_level": 5,
                "directionality_mode": "adaptive_narrow",
                "G65_low_freq_dB": -3,
                "impulse_noise_reduction": "on",
                "spatial_noise_management": "on",
            },
            "clinical_notes": "多人社交環境以語音辨識為優先。",
        },
        tags=["speech_in_noise", "crowd"],
        notes="Direct evaluation case for crowded speech-in-noise.",
    ),
    _case(
        "eval_reverb_space",
        "我在教堂做禮拜，但因為空間很大回音很重，牧師說什麼我都聽不清楚，聲音糊成一團。",
        gold_scene_id="SC-05",
        gold_problem_id="#37",
        gold_actionability="parameterizable",
        gold_status="completed",
        gold_template_id=None,
        gold_adjustment={
            "action_summary": "針對回音空間提升語音清晰度",
            "parameters": {
                "noise_reduction_level": 5,
                "directionality_mode": "adaptive_narrow",
                "G65_low_freq_dB": -3,
                "impulse_noise_reduction": "on",
                "spatial_noise_management": "on",
            },
            "clinical_notes": "回音拖尾是 speech-in-noise 的一種，不是 #5。",
        },
        tags=["reverb", "speech_in_noise"],
        notes="Direct evaluation case for reverberant space handling.",
    ),
]

testset = v2_eval_set

__all__ = ["DATASET_VERSION", "v2_eval_set", "testset"]
