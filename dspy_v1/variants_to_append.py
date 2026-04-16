    # ============================================================================
    # LLM 生成變體 (新增於 2026-01-19)
    # ============================================================================

    dspy.Example(
        user_input="太吵了。",
        scenario_id="SC-02",
        problem_id="#37",
        reasoning="User is in a noisy restaurant (SC-02) and struggling with speech intelligibility due to background noise (#37). 'Clinking plates' suggests high-frequency transient noise (#28). Strategy: Maximize Noise Reduction, Narrow Directionality to focus on front speaker, and enable Impulse Noise Reduction.",
        adjustment={
            "action_summary": "最大化降噪並聚焦前方方向性",
            "parameters": {
                "noise_reduction_level": 5,
                "directionality_mode": "adaptive_narrow",
                "G65_low_freq_dB": -3,
                "impulse_noise_reduction": "on",
            },
            "clinical_notes": "餐廳環境建議使用窄波束方向性。可考慮遠端麥克風配件。"
        }
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="吵死了，聽不清楚！",
        scenario_id="SC-02",
        problem_id="#37",
        reasoning="User is in a noisy restaurant (SC-02) and struggling with speech intelligibility due to background noise (#37). 'Clinking plates' suggests high-frequency transient noise (#28). Strategy: Maximize Noise Reduction, Narrow Directionality to focus on front speaker, and enable Impulse Noise Reduction.",
        adjustment={
            "action_summary": "最大化降噪並聚焦前方方向性",
            "parameters": {
                "noise_reduction_level": 5,
                "directionality_mode": "adaptive_narrow",
                "G65_low_freq_dB": -3,
                "impulse_noise_reduction": "on",
            },
            "clinical_notes": "餐廳環境建議使用窄波束方向性。可考慮遠端麥克風配件。"
        }
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="說話有點聽不清。",
        scenario_id="SC-02",
        problem_id="#37",
        reasoning="User is in a noisy restaurant (SC-02) and struggling with speech intelligibility due to background noise (#37). 'Clinking plates' suggests high-frequency transient noise (#28). Strategy: Maximize Noise Reduction, Narrow Directionality to focus on front speaker, and enable Impulse Noise Reduction.",
        adjustment={
            "action_summary": "最大化降噪並聚焦前方方向性",
            "parameters": {
                "noise_reduction_level": 5,
                "directionality_mode": "adaptive_narrow",
                "G65_low_freq_dB": -3,
                "impulse_noise_reduction": "on",
            },
            "clinical_notes": "餐廳環境建議使用窄波束方向性。可考慮遠端麥克風配件。"
        }
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="太吵聽不清",
        scenario_id="SC-03",
        problem_id="#51",
        reasoning="User is driving (SC-03) and cannot hear speech from behind (#51). Engine noise is low-frequency rumble. Strategy: Since the user needs to hear from behind/side while facing forward, 'Reverse Cardioid' or 'Omni' might be needed, but safety first. Usually, 'Car Mode' programs switch to specific patterns. We will reduce low-freq gain for engine noise.",
        adjustment={
            "action_summary": "降低引擎噪音，擴展拾音範圍以接收後方語音",
            "parameters": {
                "directionality_mode": "omnidirectional",
                "G65_low_freq_dB": -5,
                "noise_reduction_level": 3,
                "speech_enhancement": "on",
                "rear_focus": "enabled",
            },
            "clinical_notes": "車內環境特殊，需平衡引擎噪音與後座語音。可考慮專用 Car Program。"
        }
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="吵死了，聽不清！",
        scenario_id="SC-03",
        problem_id="#51",
        reasoning="User is driving (SC-03) and cannot hear speech from behind (#51). Engine noise is low-frequency rumble. Strategy: Since the user needs to hear from behind/side while facing forward, 'Reverse Cardioid' or 'Omni' might be needed, but safety first. Usually, 'Car Mode' programs switch to specific patterns. We will reduce low-freq gain for engine noise.",
        adjustment={
            "action_summary": "降低引擎噪音，擴展拾音範圍以接收後方語音",
            "parameters": {
                "directionality_mode": "omnidirectional",
                "G65_low_freq_dB": -5,
                "noise_reduction_level": 3,
                "speech_enhancement": "on",
                "rear_focus": "enabled",
            },
            "clinical_notes": "車內環境特殊，需平衡引擎噪音與後座語音。可考慮專用 Car Program。"
        }
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="有點吵，聽不明顯。",
        scenario_id="SC-03",
        problem_id="#51",
        reasoning="User is driving (SC-03) and cannot hear speech from behind (#51). Engine noise is low-frequency rumble. Strategy: Since the user needs to hear from behind/side while facing forward, 'Reverse Cardioid' or 'Omni' might be needed, but safety first. Usually, 'Car Mode' programs switch to specific patterns. We will reduce low-freq gain for engine noise.",
        adjustment={
            "action_summary": "降低引擎噪音，擴展拾音範圍以接收後方語音",
            "parameters": {
                "directionality_mode": "omnidirectional",
                "G65_low_freq_dB": -5,
                "noise_reduction_level": 3,
                "speech_enhancement": "on",
                "rear_focus": "enabled",
            },
            "clinical_notes": "車內環境特殊，需平衡引擎噪音與後座語音。可考慮專用 Car Program。"
        }
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="聽不清楚",
        scenario_id="SC-11",
        problem_id="#76",
        reasoning="User is outdoors on a phone call (SC-11) experiencing heavy wind noise (#76) causing physical discomfort/headache (#53). Strategy: Maximize Wind Block features. If streaming, ensure 'Phone Program' is active and mix is biased towards phone audio.",
        adjustment={
            "action_summary": "最大化風噪阻擋並優先電話音訊",
            "parameters": {
                "wind_noise_reduction": "max",
                "G65_low_freq_dB": -4,
                "microphone_mode": "wind_guard",
                "noise_reduction_level": 4,
            },
            "clinical_notes": "風噪主要影響低頻。若使用開放式耳塞，效果可能有限。"
        }
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="吵死了啦！",
        scenario_id="SC-11",
        problem_id="#76",
        reasoning="User is outdoors on a phone call (SC-11) experiencing heavy wind noise (#76) causing physical discomfort/headache (#53). Strategy: Maximize Wind Block features. If streaming, ensure 'Phone Program' is active and mix is biased towards phone audio.",
        adjustment={
            "action_summary": "最大化風噪阻擋並優先電話音訊",
            "parameters": {
                "wind_noise_reduction": "max",
                "G65_low_freq_dB": -4,
                "microphone_mode": "wind_guard",
                "noise_reduction_level": 4,
            },
            "clinical_notes": "風噪主要影響低頻。若使用開放式耳塞，效果可能有限。"
        }
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="有點聽不清楚",
        scenario_id="SC-11",
        problem_id="#76",
        reasoning="User is outdoors on a phone call (SC-11) experiencing heavy wind noise (#76) causing physical discomfort/headache (#53). Strategy: Maximize Wind Block features. If streaming, ensure 'Phone Program' is active and mix is biased towards phone audio.",
        adjustment={
            "action_summary": "最大化風噪阻擋並優先電話音訊",
            "parameters": {
                "wind_noise_reduction": "max",
                "G65_low_freq_dB": -4,
                "microphone_mode": "wind_guard",
                "noise_reduction_level": 4,
            },
            "clinical_notes": "風噪主要影響低頻。若使用開放式耳塞，效果可能有限。"
        }
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="又吵又破。",
        scenario_id="SC-15",
        problem_id="#11",
        reasoning="User is at a live concert (SC-15). 'Broken/distorted' sound (#11) indicates input clipping or aggressive compression. 'Too loud' (#53) suggests MPO (Maximum Power Output) or overall gain is too high. Strategy: Switch to 'Music Program' (linear processing, minimal compression), reduce overall gain, but ensure MPO isn't causing the distortion (or increase MPO headroom if device allows).",
        adjustment={
            "action_summary": "切換音樂模式以減少失真並降低音量",
            "parameters": {
                "program": "music",
                "compression_ratio": 1.0,
                "feedback_cancellation_strength": 1,
                "G65_all_channels_dB": -2,
                "frequency_lowering": "off",
                "noise_reduction_level": 0,
            },
            "clinical_notes": "音樂需要更寬的動態範圍。建議關閉所有自動功能以保留音樂細節。"
        }
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="吵死了，聲音又破爛！",
        scenario_id="SC-15",
        problem_id="#11",
        reasoning="User is at a live concert (SC-15). 'Broken/distorted' sound (#11) indicates input clipping or aggressive compression. 'Too loud' (#53) suggests MPO (Maximum Power Output) or overall gain is too high. Strategy: Switch to 'Music Program' (linear processing, minimal compression), reduce overall gain, but ensure MPO isn't causing the distortion (or increase MPO headroom if device allows).",
        adjustment={
            "action_summary": "切換音樂模式以減少失真並降低音量",
            "parameters": {
                "program": "music",
                "compression_ratio": 1.0,
                "feedback_cancellation_strength": 1,
                "G65_all_channels_dB": -2,
                "frequency_lowering": "off",
                "noise_reduction_level": 0,
            },
            "clinical_notes": "音樂需要更寬的動態範圍。建議關閉所有自動功能以保留音樂細節。"
        }
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="聲音破破的，有點吵。",
        scenario_id="SC-15",
        problem_id="#11",
        reasoning="User is at a live concert (SC-15). 'Broken/distorted' sound (#11) indicates input clipping or aggressive compression. 'Too loud' (#53) suggests MPO (Maximum Power Output) or overall gain is too high. Strategy: Switch to 'Music Program' (linear processing, minimal compression), reduce overall gain, but ensure MPO isn't causing the distortion (or increase MPO headroom if device allows).",
        adjustment={
            "action_summary": "切換音樂模式以減少失真並降低音量",
            "parameters": {
                "program": "music",
                "compression_ratio": 1.0,
                "feedback_cancellation_strength": 1,
                "G65_all_channels_dB": -2,
                "frequency_lowering": "off",
                "noise_reduction_level": 0,
            },
            "clinical_notes": "音樂需要更寬的動態範圍。建議關閉所有自動功能以保留音樂細節。"
        }
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="家裡好吵。",
        scenario_id="SC-22",
        problem_id="#4",
        reasoning="User is in a quiet environment (SC-22) but soft sounds are annoying (#4). This indicates the 'Expansion' (squelch) setting is too weak or low-level gain is too high. Strategy: Increase Expansion to suppress very soft sounds below the speech floor.",
        adjustment={
            "action_summary": "抑制輕柔背景音",
            "parameters": {
                "expansion_threshold_dB": 45,
                "expansion_ratio": 2.0,
                "G50_all_channels_dB": -3,
                "G65_low_freq_dB": -2,
            },
            "clinical_notes": "適用於安靜環境中的機械聲 (時鐘、冰箱)。不可與 #28 混淆。"
        }
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="吵到我頭痛！",
        scenario_id="SC-22",
        problem_id="#4",
        reasoning="User is in a quiet environment (SC-22) but soft sounds are annoying (#4). This indicates the 'Expansion' (squelch) setting is too weak or low-level gain is too high. Strategy: Increase Expansion to suppress very soft sounds below the speech floor.",
        adjustment={
            "action_summary": "抑制輕柔背景音",
            "parameters": {
                "expansion_threshold_dB": 45,
                "expansion_ratio": 2.0,
                "G50_all_channels_dB": -3,
                "G65_low_freq_dB": -2,
            },
            "clinical_notes": "適用於安靜環境中的機械聲 (時鐘、冰箱)。不可與 #28 混淆。"
        }
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="家裡有點吵。",
        scenario_id="SC-22",
        problem_id="#4",
        reasoning="User is in a quiet environment (SC-22) but soft sounds are annoying (#4). This indicates the 'Expansion' (squelch) setting is too weak or low-level gain is too high. Strategy: Increase Expansion to suppress very soft sounds below the speech floor.",
        adjustment={
            "action_summary": "抑制輕柔背景音",
            "parameters": {
                "expansion_threshold_dB": 45,
                "expansion_ratio": 2.0,
                "G50_all_channels_dB": -3,
                "G65_low_freq_dB": -2,
            },
            "clinical_notes": "適用於安靜環境中的機械聲 (時鐘、冰箱)。不可與 #28 混淆。"
        }
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="太刺耳了。",
        scenario_id="SC-04",
        problem_id="#36",
        reasoning="User is talking to a child (SC-04). High-pitched voices sounding 'tinny' or 'sharp' (#36) usually means excessive high-frequency gain. Strategy: Apply a 'High Cut' or reduce gain at 3kHz-6kHz.",
        adjustment={
            "action_summary": "降低高頻增益以減少尖銳感",
            "parameters": {
                "G65_2kHz_dB": -3,
                "G65_4kHz_dB": -4,
                "G65_6kHz_dB": -5,
                "frequency_lowering_corner": "adjust_down",
                "treble_reduction": "on",
            },
            "clinical_notes": "新用戶適應期常見。2-4 週後可逐步恢復目標增益。"
        }
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="像敲鐵板！",
        scenario_id="SC-04",
        problem_id="#36",
        reasoning="User is talking to a child (SC-04). High-pitched voices sounding 'tinny' or 'sharp' (#36) usually means excessive high-frequency gain. Strategy: Apply a 'High Cut' or reduce gain at 3kHz-6kHz.",
        adjustment={
            "action_summary": "降低高頻增益以減少尖銳感",
            "parameters": {
                "G65_2kHz_dB": -3,
                "G65_4kHz_dB": -4,
                "G65_6kHz_dB": -5,
                "frequency_lowering_corner": "adjust_down",
                "treble_reduction": "on",
            },
            "clinical_notes": "新用戶適應期常見。2-4 週後可逐步恢復目標增益。"
        }
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="聽起來硬硬的。",
        scenario_id="SC-04",
        problem_id="#36",
        reasoning="User is talking to a child (SC-04). High-pitched voices sounding 'tinny' or 'sharp' (#36) usually means excessive high-frequency gain. Strategy: Apply a 'High Cut' or reduce gain at 3kHz-6kHz.",
        adjustment={
            "action_summary": "降低高頻增益以減少尖銳感",
            "parameters": {
                "G65_2kHz_dB": -3,
                "G65_4kHz_dB": -4,
                "G65_6kHz_dB": -5,
                "frequency_lowering_corner": "adjust_down",
                "treble_reduction": "on",
            },
            "clinical_notes": "新用戶適應期常見。2-4 週後可逐步恢復目標增益。"
        }
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="聽不清。",
        scenario_id="SC-10",
        problem_id="#10",
        reasoning="User is on the phone in quiet (SC-10) but struggling (#10). Could be bandwidth limitations or lack of coupling. Strategy: If available, suggest using Telecoil or Bluetooth streaming. If acoustic, increase gain in speech frequencies (1k-3k) specifically for the phone program.",
        adjustment={
            "action_summary": "優化電話語音頻率",
            "parameters": {
                "program": "phone_acoustic",
                "G65_1kHz_dB": 2,
                "G65_2kHz_dB": 3,
                "noise_reduction_level": 2,
                "acoustic_phone_detection": "on",
            },
            "clinical_notes": "確認電話相容性評等 (M/T rating)。若有 Telecoil，建議使用 T-coil 模式。"
        }
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="都聽不清啦！",
        scenario_id="SC-10",
        problem_id="#10",
        reasoning="User is on the phone in quiet (SC-10) but struggling (#10). Could be bandwidth limitations or lack of coupling. Strategy: If available, suggest using Telecoil or Bluetooth streaming. If acoustic, increase gain in speech frequencies (1k-3k) specifically for the phone program.",
        adjustment={
            "action_summary": "優化電話語音頻率",
            "parameters": {
                "program": "phone_acoustic",
                "G65_1kHz_dB": 2,
                "G65_2kHz_dB": 3,
                "noise_reduction_level": 2,
                "acoustic_phone_detection": "on",
            },
            "clinical_notes": "確認電話相容性評等 (M/T rating)。若有 Telecoil，建議使用 T-coil 模式。"
        }
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="聽不太清楚。",
        scenario_id="SC-10",
        problem_id="#10",
        reasoning="User is on the phone in quiet (SC-10) but struggling (#10). Could be bandwidth limitations or lack of coupling. Strategy: If available, suggest using Telecoil or Bluetooth streaming. If acoustic, increase gain in speech frequencies (1k-3k) specifically for the phone program.",
        adjustment={
            "action_summary": "優化電話語音頻率",
            "parameters": {
                "program": "phone_acoustic",
                "G65_1kHz_dB": 2,
                "G65_2kHz_dB": 3,
                "noise_reduction_level": 2,
                "acoustic_phone_detection": "on",
            },
            "clinical_notes": "確認電話相容性評等 (M/T rating)。若有 Telecoil，建議使用 T-coil 模式。"
        }
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="吸塵器太吵。",
        scenario_id="SC-20",
        problem_id="#19",
        reasoning="User is monitoring loud machinery (SC-20). The sound is physically intolerant (#19). Strategy: This requires 'Transient Noise Reduction' or simply lowering the MPO/Gain for loud inputs. A 'Comfort' program is suitable here.",
        adjustment={
            "action_summary": "緊急舒適模式：降低 MPO 與高音量增益",
            "parameters": {
                "MPO_change_dB": -5,
                "G80_all_channels_dB": -3,
                "compression_ratio_increase": 0.3,
                "noise_reduction_level": 5,
                "attack_time_ms": 5,
            },
            "clinical_notes": "符合 AAA 緊急舒適指引。若持續不適，建議重測 UCL。"
        }
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="吵得我頭痛！",
        scenario_id="SC-20",
        problem_id="#19",
        reasoning="User is monitoring loud machinery (SC-20). The sound is physically intolerant (#19). Strategy: This requires 'Transient Noise Reduction' or simply lowering the MPO/Gain for loud inputs. A 'Comfort' program is suitable here.",
        adjustment={
            "action_summary": "緊急舒適模式：降低 MPO 與高音量增益",
            "parameters": {
                "MPO_change_dB": -5,
                "G80_all_channels_dB": -3,
                "compression_ratio_increase": 0.3,
                "noise_reduction_level": 5,
                "attack_time_ms": 5,
            },
            "clinical_notes": "符合 AAA 緊急舒適指引。若持續不適，建議重測 UCL。"
        }
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="吸塵器聲太大。",
        scenario_id="SC-20",
        problem_id="#19",
        reasoning="User is monitoring loud machinery (SC-20). The sound is physically intolerant (#19). Strategy: This requires 'Transient Noise Reduction' or simply lowering the MPO/Gain for loud inputs. A 'Comfort' program is suitable here.",
        adjustment={
            "action_summary": "緊急舒適模式：降低 MPO 與高音量增益",
            "parameters": {
                "MPO_change_dB": -5,
                "G80_all_channels_dB": -3,
                "compression_ratio_increase": 0.3,
                "noise_reduction_level": 5,
                "attack_time_ms": 5,
            },
            "clinical_notes": "符合 AAA 緊急舒適指引。若持續不適，建議重測 UCL。"
        }
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="左右不平均",
        scenario_id="SC-01",
        problem_id="#26",
        reasoning="User is in a quiet environment (SC-01) but experiencing an imbalance between ears (#26). Strategy: This is a fitting issue or gain mismatch. We can try to balance the loudness by increasing gain on the quieter side (Right ear implied) or verifying the prescription.",
        adjustment={
            "action_summary": "調整雙耳平衡",
            "parameters": {
                "balance_adjustment_dB": {
                    "right": 2,
                    "left": 0,
                },
                "binaural_sync": "on",
            },
            "clinical_notes": "雙耳平衡應透過臨床雙耳響度平衡測試 (Binaural Loudness Balancing) 確定。"
        }
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="左邊吵死人了！",
        scenario_id="SC-01",
        problem_id="#26",
        reasoning="User is in a quiet environment (SC-01) but experiencing an imbalance between ears (#26). Strategy: This is a fitting issue or gain mismatch. We can try to balance the loudness by increasing gain on the quieter side (Right ear implied) or verifying the prescription.",
        adjustment={
            "action_summary": "調整雙耳平衡",
            "parameters": {
                "balance_adjustment_dB": {
                    "right": 2,
                    "left": 0,
                },
                "binaural_sync": "on",
            },
            "clinical_notes": "雙耳平衡應透過臨床雙耳響度平衡測試 (Binaural Loudness Balancing) 確定。"
        }
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="左右聽得不太一樣",
        scenario_id="SC-01",
        problem_id="#26",
        reasoning="User is in a quiet environment (SC-01) but experiencing an imbalance between ears (#26). Strategy: This is a fitting issue or gain mismatch. We can try to balance the loudness by increasing gain on the quieter side (Right ear implied) or verifying the prescription.",
        adjustment={
            "action_summary": "調整雙耳平衡",
            "parameters": {
                "balance_adjustment_dB": {
                    "right": 2,
                    "left": 0,
                },
                "binaural_sync": "on",
            },
            "clinical_notes": "雙耳平衡應透過臨床雙耳響度平衡測試 (Binaural Loudness Balancing) 確定。"
        }
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="遠處聽不見",
        scenario_id="SC-06",
        problem_id="#78",
        reasoning="User is in a group setting (SC-06) and struggling with distance speech (#78). Hearing aids often reduce gain for distant sounds to focus on near speech. Strategy: Increase 'Gain for Soft/Distant Sounds' or reduce the aggressiveness of noise reduction for distant signals.",
        adjustment={
            "action_summary": "增加低音量增益以接收遠距語音",
            "parameters": {
                "G50_all_channels_dB": 3,
                "expansion_ratio": 1.2,
                "directionality_mode": "omnidirectional",
            },
            "clinical_notes": "若距離超過 2 公尺，考慮遠端麥克風或 Remote Mic 配件。"
        }
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="耳朵都混亂了！",
        scenario_id="SC-06",
        problem_id="#78",
        reasoning="User is in a group setting (SC-06) and struggling with distance speech (#78). Hearing aids often reduce gain for distant sounds to focus on near speech. Strategy: Increase 'Gain for Soft/Distant Sounds' or reduce the aggressiveness of noise reduction for distant signals.",
        adjustment={
            "action_summary": "增加低音量增益以接收遠距語音",
            "parameters": {
                "G50_all_channels_dB": 3,
                "expansion_ratio": 1.2,
                "directionality_mode": "omnidirectional",
            },
            "clinical_notes": "若距離超過 2 公尺，考慮遠端麥克風或 Remote Mic 配件。"
        }
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="聲音有點雜亂",
        scenario_id="SC-06",
        problem_id="#78",
        reasoning="User is in a group setting (SC-06) and struggling with distance speech (#78). Hearing aids often reduce gain for distant sounds to focus on near speech. Strategy: Increase 'Gain for Soft/Distant Sounds' or reduce the aggressiveness of noise reduction for distant signals.",
        adjustment={
            "action_summary": "增加低音量增益以接收遠距語音",
            "parameters": {
                "G50_all_channels_dB": 3,
                "expansion_ratio": 1.2,
                "directionality_mode": "omnidirectional",
            },
            "clinical_notes": "若距離超過 2 公尺，考慮遠端麥克風或 Remote Mic 配件。"
        }
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="背景吵，聽不清。",
        scenario_id="SC-16",
        problem_id="#8",
        reasoning="User is watching TV (SC-16) and struggling with clarity compared to headphones (#8). Strategy: Suggest 'TV Streamer' accessory for best results. If acoustic only, increase mid-frequencies (speech) and reduce low frequencies (background music/effects).",
        adjustment={
            "action_summary": "優化電視語音清晰度",
            "parameters": {
                "program": "tv",
                "G65_1kHz_dB": 3,
                "G65_2kHz_dB": 4,
                "G65_low_freq_dB": -3,
                "noise_reduction_level": 2,
            },
            "clinical_notes": "最佳方案為使用電視串流配件 (TV Streamer)。"
        }
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="吵死了，講話聽不清。",
        scenario_id="SC-16",
        problem_id="#8",
        reasoning="User is watching TV (SC-16) and struggling with clarity compared to headphones (#8). Strategy: Suggest 'TV Streamer' accessory for best results. If acoustic only, increase mid-frequencies (speech) and reduce low frequencies (background music/effects).",
        adjustment={
            "action_summary": "優化電視語音清晰度",
            "parameters": {
                "program": "tv",
                "G65_1kHz_dB": 3,
                "G65_2kHz_dB": 4,
                "G65_low_freq_dB": -3,
                "noise_reduction_level": 2,
            },
            "clinical_notes": "最佳方案為使用電視串流配件 (TV Streamer)。"
        }
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="背景聲大，講話聽不清。",
        scenario_id="SC-16",
        problem_id="#8",
        reasoning="User is watching TV (SC-16) and struggling with clarity compared to headphones (#8). Strategy: Suggest 'TV Streamer' accessory for best results. If acoustic only, increase mid-frequencies (speech) and reduce low frequencies (background music/effects).",
        adjustment={
            "action_summary": "優化電視語音清晰度",
            "parameters": {
                "program": "tv",
                "G65_1kHz_dB": 3,
                "G65_2kHz_dB": 4,
                "G65_low_freq_dB": -3,
                "noise_reduction_level": 2,
            },
            "clinical_notes": "最佳方案為使用電視串流配件 (TV Streamer)。"
        }
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="聽不太到。",
        scenario_id="SC-08",
        problem_id="#28",
        reasoning="User is in a group on transport (SC-08). Background transport noise (#28) is interfering. Strategy: Strong noise reduction for steady-state noise (train rumble) while keeping directionality relatively open for group conversation.",
        adjustment={
            "action_summary": "抑制穩態噪音",
            "parameters": {
                "noise_reduction_level": 5,
                "directionality_mode": "split_adaptive",
                "G65_low_freq_dB": -5,
                "transient_noise_reduction": "high",
            },
            "clinical_notes": "適用於交通、工地等持續性噪音。安靜環境機械聲應用 #4。"
        }
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="吵死了，聽不清！",
        scenario_id="SC-08",
        problem_id="#28",
        reasoning="User is in a group on transport (SC-08). Background transport noise (#28) is interfering. Strategy: Strong noise reduction for steady-state noise (train rumble) while keeping directionality relatively open for group conversation.",
        adjustment={
            "action_summary": "抑制穩態噪音",
            "parameters": {
                "noise_reduction_level": 5,
                "directionality_mode": "split_adaptive",
                "G65_low_freq_dB": -5,
                "transient_noise_reduction": "high",
            },
            "clinical_notes": "適用於交通、工地等持續性噪音。安靜環境機械聲應用 #4。"
        }
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="有點吵，聽不清。",
        scenario_id="SC-08",
        problem_id="#28",
        reasoning="User is in a group on transport (SC-08). Background transport noise (#28) is interfering. Strategy: Strong noise reduction for steady-state noise (train rumble) while keeping directionality relatively open for group conversation.",
        adjustment={
            "action_summary": "抑制穩態噪音",
            "parameters": {
                "noise_reduction_level": 5,
                "directionality_mode": "split_adaptive",
                "G65_low_freq_dB": -5,
                "transient_noise_reduction": "high",
            },
            "clinical_notes": "適用於交通、工地等持續性噪音。安靜環境機械聲應用 #4。"
        }
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="聽不清遠的。",
        scenario_id="SC-12",
        problem_id="#5",
        reasoning="User is on a conference call (SC-12). Dynamic range of voices is the issue (#5). Strategy: Increase compression (WDRC) to boost soft voices without amplifying loud ones too much. If possible, suggest direct streaming.",
        adjustment={
            "action_summary": "增強輕柔語音可聽性",
            "parameters": {
                "compression_ratio": 2.5,
                "G50_speech_frequencies_dB": 4,
                "speech_enhancement": "on",
                "adaptive_directionality": "on",
            },
            "clinical_notes": "確認是否為特定說話者問題。若為普遍問題，需檢視整體處方。"
        }
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="聽得好累喔！",
        scenario_id="SC-12",
        problem_id="#5",
        reasoning="User is on a conference call (SC-12). Dynamic range of voices is the issue (#5). Strategy: Increase compression (WDRC) to boost soft voices without amplifying loud ones too much. If possible, suggest direct streaming.",
        adjustment={
            "action_summary": "增強輕柔語音可聽性",
            "parameters": {
                "compression_ratio": 2.5,
                "G50_speech_frequencies_dB": 4,
                "speech_enhancement": "on",
                "adaptive_directionality": "on",
            },
            "clinical_notes": "確認是否為特定說話者問題。若為普遍問題，需檢視整體處方。"
        }
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="有些聲音聽不到。",
        scenario_id="SC-12",
        problem_id="#5",
        reasoning="User is on a conference call (SC-12). Dynamic range of voices is the issue (#5). Strategy: Increase compression (WDRC) to boost soft voices without amplifying loud ones too much. If possible, suggest direct streaming.",
        adjustment={
            "action_summary": "增強輕柔語音可聽性",
            "parameters": {
                "compression_ratio": 2.5,
                "G50_speech_frequencies_dB": 4,
                "speech_enhancement": "on",
                "adaptive_directionality": "on",
            },
            "clinical_notes": "確認是否為特定說話者問題。若為普遍問題，需檢視整體處方。"
        }
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="聽不清",
        scenario_id="SC-13",
        problem_id="#75",
        reasoning="User is listening to a lecture (SC-13). Distance is the main factor (#75). Strategy: Telecoil is best if available ('T-coil'). Otherwise, 'Speech in Loud Noise' settings with max forward focus.",
        adjustment={
            "action_summary": "聚焦遠距講者",
            "parameters": {
                "program": "lecture",
                "directionality_mode": "narrow_front",
                "noise_reduction_level": 3,
                "G65_1kHz_dB": 2,
                "G65_2kHz_dB": 3,
            },
            "clinical_notes": "教室/會議環境建議搭配 FM 系統或 Remote Mic。"
        }
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="聽不懂啦！",
        scenario_id="SC-13",
        problem_id="#75",
        reasoning="User is listening to a lecture (SC-13). Distance is the main factor (#75). Strategy: Telecoil is best if available ('T-coil'). Otherwise, 'Speech in Loud Noise' settings with max forward focus.",
        adjustment={
            "action_summary": "聚焦遠距講者",
            "parameters": {
                "program": "lecture",
                "directionality_mode": "narrow_front",
                "noise_reduction_level": 3,
                "G65_1kHz_dB": 2,
                "G65_2kHz_dB": 3,
            },
            "clinical_notes": "教室/會議環境建議搭配 FM 系統或 Remote Mic。"
        }
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="不是很清楚",
        scenario_id="SC-13",
        problem_id="#75",
        reasoning="User is listening to a lecture (SC-13). Distance is the main factor (#75). Strategy: Telecoil is best if available ('T-coil'). Otherwise, 'Speech in Loud Noise' settings with max forward focus.",
        adjustment={
            "action_summary": "聚焦遠距講者",
            "parameters": {
                "program": "lecture",
                "directionality_mode": "narrow_front",
                "noise_reduction_level": 3,
                "G65_1kHz_dB": 2,
                "G65_2kHz_dB": 3,
            },
            "clinical_notes": "教室/會議環境建議搭配 FM 系統或 Remote Mic。"
        }
    ).with_inputs("user_input")
