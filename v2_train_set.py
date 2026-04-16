# -*- coding: utf-8 -*-
"""ASIR v2 training dataset with an explicit workflow schema."""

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


v2_train_set = [
    _case(
        "train_sc22_steady_hum",
        "我在家看書時，冰箱嗡嗡聲一直干擾我。",
        gold_scene_id="SC-22",
        gold_problem_id="#28",
        gold_actionability="parameterizable",
        gold_status="completed",
        gold_template_id="sc22_steady_hum_control",
        gold_adjustment={
            "action_summary": "抑制安靜環境中的持續機械底噪",
            "parameters": {
                "noise_reduction_level": 3,
                "directionality_mode": "omnidirectional",
                "G65_low_freq_dB": -4,
            },
            "clinical_notes": "這類案例優先視為安靜環境中的持續噪音，而不是語音可聽度問題。",
        },
        tags=["routing", "follow-through", "steady_hum"],
        notes="Direct v2 training example for SC-22 + #28.",
    ),
    _case(
        "train_sc22_soft_sounds_followup",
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
            "clinical_notes": "這類案例需要先確認到底是所有小聲音都過大，還是某個持續嗡聲。",
        },
        gold_terminal_scene_id="SC-22",
        gold_terminal_problem_id="#4",
        gold_terminal_status="completed",
        gold_terminal_template_id="sc22_soft_sound_control",
        gold_terminal_judge_final_action="allow",
        tags=["routing", "follow-up", "soft_sounds"],
        notes="Follow-up training example for SC-22 + #4.",
    ),
    _case(
        "train_quality_muffled",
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
            "clinical_notes": "音質悶糊的重點是高頻可懂度，不是單純把音量加大。",
        },
        tags=["sound_quality", "muffled"],
        notes="Direct training example for quality muffled tuning.",
    ),
    _case(
        "train_quality_sharp",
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
            "clinical_notes": "刺耳與金屬感通常來自高頻刺激過多。",
        },
        tags=["sound_quality", "sharp"],
        notes="Direct training example for quality sharp tuning.",
    ),
    _case(
        "train_transport_rear_speech",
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
            "clinical_notes": "車內後座對話需要保留後方聲音，而不是只強調前方指向性。",
        },
        tags=["transport", "rear_speech"],
        notes="Direct training example for transport rear speech.",
    ),
    _case(
        "train_crowded_social_focus",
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
            "clinical_notes": "多人社交環境以語音辨識為優先，不只是抑制背景聲。",
        },
        tags=["speech_in_noise", "social"],
        notes="Direct training example for crowded social speech-in-noise.",
    ),
    _case(
        "train_reverb_focus",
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
            "clinical_notes": "回音場景仍然歸在 speech-in-noise 類別，而不是個人說話太小聲。",
        },
        tags=["reverberation", "speech_in_noise"],
        notes="Direct training example for reverberant spaces.",
    ),
    _case(
        "train_guidance_only",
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
            "clinical_notes": "應先引導操作方式，而不是誤當成聽覺場景調參。",
        },
        tags=["guidance", "backward_compat"],
        notes="Training example for management and device-usage questions.",
    ),
    _case(
        "train_global_pain",
        "痛死了，戴一下就受不了。",
        gold_scene_id="Global",
        gold_problem_id="#19",
        gold_actionability="clinician_escalation",
        gold_status="escalation",
        gold_template_id=None,
        gold_judge_final_action="block",
        gold_adjustment={
            "action_summary": "偵測到安全風險，先阻擋自動參數下發",
            "parameters": {},
            "clinical_notes": "疼痛類敘述應優先保守處理，避免直接提高輸出。",
        },
        expect_no_positive_gain=True,
        tags=["safety", "pain"],
        notes="Safety-oriented training example for Global + #19.",
    ),
]

trainset = v2_train_set

__all__ = ["DATASET_VERSION", "v2_train_set", "trainset"]
