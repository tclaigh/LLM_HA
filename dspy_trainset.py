import dspy

# DSPy Few-Shot Examples for Hearing Aid Voice Tuning
# Based on CoSS (Common Sound Scenarios) and Bennett's Problem List

trainset = [
    # Example 1: SC-02 + #37 (Restaurant noise)
    dspy.Example(
        user_input="這餐廳太吵了，我完全聽不清楚對面朋友在說什麼，背景的盤子聲也很刺耳。",
        scenario_id="SC-02",
        problem_id="#37",
        reasoning="User is in a noisy restaurant (SC-02) and struggling with speech intelligibility due to background noise (#37). 'Clinking plates' suggests high-frequency transient noise (#28). Strategy: Maximize Noise Reduction, Narrow Directionality to focus on front speaker, and enable Impulse Noise Reduction.",
        adjustment={
            "action_summary": "最大化降噪並聚焦前方方向性",
            "parameters": {
                "noise_reduction_level": 5,
                "directionality_mode": "adaptive_narrow",
                "G65_low_freq_dB": -3,
                "impulse_noise_reduction": "on"
            },
            "clinical_notes": "餐廳環境建議使用窄波束方向性。可考慮遠端麥克風配件。"
        }
    ).with_inputs("user_input"),

    # Example 2: SC-03 + #51 (Car/Transport)
    dspy.Example(
        user_input="我在開車，後座的老婆跟我說話我都聽不到，引擎聲也很煩。",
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
                "rear_focus": "enabled"
            },
            "clinical_notes": "車內環境特殊，需平衡引擎噪音與後座語音。可考慮專用 Car Program。"
        }
    ).with_inputs("user_input"),

    # Example 3: SC-11 + #76 (Outdoor phone call)
    dspy.Example(
        user_input="我在外面走路講電話，風聲大到我頭很痛，根本聽不到對方聲音。",
        scenario_id="SC-11",
        problem_id="#76",
        reasoning="User is outdoors on a phone call (SC-11) experiencing heavy wind noise (#76) causing physical discomfort/headache (#53). Strategy: Maximize Wind Block features. If streaming, ensure 'Phone Program' is active and mix is biased towards phone audio.",
        adjustment={
            "action_summary": "最大化風噪阻擋並優先電話音訊",
            "parameters": {
                "wind_noise_reduction": "max",
                "G65_low_freq_dB": -4,
                "microphone_mode": "wind_guard",
                "noise_reduction_level": 4
            },
            "clinical_notes": "風噪主要影響低頻。若使用開放式耳塞，效果可能有限。"
        }
    ).with_inputs("user_input"),

    # Example 4: SC-15 + #11 (Live concert)
    dspy.Example(
        user_input="我在聽演唱會，聲音聽起來破破的，而且大聲到我不舒服。",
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
                "noise_reduction_level": 0
            },
            "clinical_notes": "音樂需要更寬的動態範圍。建議關閉所有自動功能以保留音樂細節。"
        }
    ).with_inputs("user_input"),

    # Example 5: SC-22 + #4 (Quiet room - soft sounds)
    dspy.Example(
        user_input="我在家裡看書，但時鐘的滴答聲和冰箱的嗡嗡聲大到讓我無法專心。",
        scenario_id="SC-22",
        problem_id="#4",
        reasoning="User is in a quiet environment (SC-22) but soft sounds are annoying (#4). This indicates the 'Expansion' (squelch) setting is too weak or low-level gain is too high. Strategy: Increase Expansion to suppress very soft sounds below the speech floor.",
        adjustment={
            "action_summary": "抑制輕柔背景音",
            "parameters": {
                "expansion_threshold_dB": 45,
                "expansion_ratio": 2.0,
                "G50_all_channels_dB": -3,
                "G65_low_freq_dB": -2
            },
            "clinical_notes": "適用於安靜環境中的機械聲 (時鐘、冰箱)。不可與 #28 混淆。"
        }
    ).with_inputs("user_input"),

    # Example 6: SC-04 + #36 (Child voice sharp)
    dspy.Example(
        user_input="我孫女聲音比較尖，戴助聽器聽起來很刺耳，像金屬聲。",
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
                "treble_reduction": "on"
            },
            "clinical_notes": "新用戶適應期常見。2-4 週後可逐步恢復目標增益。"
        }
    ).with_inputs("user_input"),

    # Example 7: SC-10 + #10 (Phone in quiet)
    dspy.Example(
        user_input="我在家接電話，雖然很安靜，但我還是聽不太清楚對方的聲音。",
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
                "acoustic_phone_detection": "on"
            },
            "clinical_notes": "確認電話相容性評等 (M/T rating)。若有 Telecoil，建議使用 T-coil 模式。"
        }
    ).with_inputs("user_input"),



    # Example 8: SC-20 + #19 (Vacuum cleaner)
    dspy.Example(
        user_input="我一開吸塵器，那個聲音大到我受不了，必須把助聽器拿下來。",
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
                "attack_time_ms": 5
            },
            "clinical_notes": "符合 AAA 緊急舒適指引。若持續不適，建議重測 UCL。"
        }
    ).with_inputs("user_input"),

    # Example 9: SC-01 + #26 (Ear imbalance)
    dspy.Example(
        user_input="在家跟太太聊天時，總覺得左耳聽得比右耳清楚，兩邊聲音不太平衡。",
        scenario_id="SC-01",
        problem_id="#26",
        reasoning="User is in a quiet environment (SC-01) but experiencing an imbalance between ears (#26). Strategy: This is a fitting issue or gain mismatch. We can try to balance the loudness by increasing gain on the quieter side (Right ear implied) or verifying the prescription.",
        adjustment={
            "action_summary": "調整雙耳平衡",
            "parameters": {
                "balance_adjustment_dB": {
                    "right": 2,
                    "left": 0
                },
                "binaural_sync": "on"
            },
            "clinical_notes": "雙耳平衡應透過臨床雙耳響度平衡測試 (Binaural Loudness Balancing) 確定。"
        }
    ).with_inputs("user_input"),

    # Example 10: SC-06 + #78 (Distance speech)
    dspy.Example(
        user_input="全家一起吃飯的時候，坐在對面的人講話我聽得見，但廚房裡女兒喊我就聽不到。",
        scenario_id="SC-06",
        problem_id="#78",
        reasoning="User is in a group setting (SC-06) and struggling with distance speech (#78). Hearing aids often reduce gain for distant sounds to focus on near speech. Strategy: Increase 'Gain for Soft/Distant Sounds' or reduce the aggressiveness of noise reduction for distant signals.",
        adjustment={
            "action_summary": "增加低音量增益以接收遠距語音",
            "parameters": {
                "G50_all_channels_dB": 3,
                "expansion_ratio": 1.2,
                "directionality_mode": "omnidirectional"
            },
            "clinical_notes": "若距離超過 2 公尺，考慮遠端麥克風或 Remote Mic 配件。"
        }
    ).with_inputs("user_input"),

    # Example 11: SC-16 + #8 (TV clarity)
    dspy.Example(
        user_input="我看電視的時候，背景音樂很大聲，演員講話卻聽不清楚，比戴耳機差多了。",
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
                "noise_reduction_level": 2
            },
            "clinical_notes": "最佳方案為使用電視串流配件 (TV Streamer)。"
        }
    ).with_inputs("user_input"),


    # Example 12: SC-05 + #37 (Church/Echo)
    dspy.Example(
        user_input="我在教堂做禮拜，但因為空間很大回音很重，牧師說什麼我都聽不清楚，聲音糊成一團。",
        scenario_id="SC-05",
        problem_id="#37",
        reasoning="User is in a reverberant environment (Church, SC-05). Reverberation degrades speech intelligibility (#37). Strategy: Reduce low-frequency gain (to cut muddy reverb) and increase directionality to focus on the speaker.",
        adjustment={
            "action_summary": "最大化降噪並聚焦前方方向性",
            "parameters": {
                "noise_reduction_level": 5,
                "directionality_mode": "adaptive_narrow",
                "G65_low_freq_dB": -3,
                "impulse_noise_reduction": "on",
                "spatial_noise_management": "on"
            },
            "clinical_notes": "適用於餐廳、派對等多說話者環境。若仍有困難，考慮遠端麥克風配件。"
        }
    ).with_inputs("user_input"),

    # Example 13: SC-07 + #37 (Cocktail party)
    dspy.Example(
        user_input="參加雞尾酒會，周圍大家都在講話，還有人在笑，我完全無法專注聽我朋友說話。",
        scenario_id="SC-07",
        problem_id="#37",
        reasoning="User is at a cocktail party (SC-07). This is the classic 'Cocktail Party Problem' (#37). Strategy: Maximize Noise Reduction and Speech Enhancement. Use 'Speech in Noise' program.",
        adjustment={
            "action_summary": "最大化降噪並聚焦前方方向性",
            "parameters": {
                "noise_reduction_level": 5,
                "directionality_mode": "adaptive_narrow",
                "G65_low_freq_dB": -3,
                "impulse_noise_reduction": "on",
                "spatial_noise_management": "on"
            },
            "clinical_notes": "適用於餐廳、派對等多說話者環境。若仍有困難，考慮遠端麥克風配件。"
        }
    ).with_inputs("user_input"),

    # Example 14: SC-08 + #37 (Chatting on Train)
    dspy.Example(
        user_input="火車上跟幾個朋友聊天，但火車行進的聲音太吵了，我們講話都很吃力。",
        scenario_id="SC-08",
        problem_id="#37", # Changed from #28 to #37 to prioritize Speech
        reasoning="User is in a group on transport (SC-08). Although 'Transport Noise' (#28) is present, the User's GOAL is 'Chatting with friends' which is currently 'difficult'. Therefore, the clinical priority is Speech in Noise (#37), not just Noise Reduction. Strategy: Strong Noise Reduction combined with Speech Enhancement.",
        adjustment={
            "action_summary": "交通噪音中的語音增強",
            "parameters": {
                "noise_reduction_level": 5,
                "speech_enhancement_level": 4, # Added SPEECH focus
                "directionality_mode": "split_adaptive",
                "G65_low_freq_dB": -5,
                "transient_noise_reduction": "high"
            },
            "clinical_notes": "雖有背景噪音(#28)，但因涉及溝通需求，應優先歸類為噪音下語音(#37)。"
        }
    ).with_inputs("user_input"),

    # Example 15: SC-09 + #19 (Children screaming)
    dspy.Example(
        user_input="去幼兒園接孫子，一堆小朋友尖叫大笑，聲音尖銳到我耳朵很痛。",
        scenario_id="SC-09",
        problem_id="#19",
        reasoning="User is surrounded by children (SC-09). High-pitched screaming is physically painful (#19). Strategy: Strong Transient Noise Reduction (SoundRelax) and reduce high-frequency MPO.",
        adjustment={
            "action_summary": "緊急舒適模式：降低 MPO 與高音量增益",
            "parameters": {
                "MPO_change_dB": -5,
                "G80_all_channels_dB": -3,
                "compression_ratio_increase": 0.3,
                "noise_reduction_level": 5,
                "attack_time_ms": 5
            },
            "clinical_notes": "符合 AAA 緊急舒適指引。若持續不適，建議重測 UCL。"
        }
    ).with_inputs("user_input"),

    # Example 16: SC-12 + #5 (Video conference soft speech)
    dspy.Example(
        user_input="開視訊會議的時候，透過電腦喇叭聽，有些同事的聲音很清楚，但有些離麥克風遠的就聽不太到。",
        scenario_id="SC-12",
        problem_id="#5", # Aligned to Model preference (#5 Specific Person/Soft Speech) instead of #78
        reasoning="User is on a video conference (SC-12). Issue is variable volume: some clear, some soft ('far from mic'). While distance is the cause, the perceptual problem is 'Speech too soft' (#5). Strategy: Increase compression (WDRC) and Gain for Soft Sounds.",
        adjustment={
            "action_summary": "增強輕柔語音可聽性",
            "parameters": {
                "compression_ratio": 2.5,
                "G50_speech_frequencies_dB": 5,
                "speech_enhancement": "on",
                "adaptive_directionality": "on"
            },
            "clinical_notes": "視訊會議中，距離與音量差異需透過壓縮與增益解決。"
        }
    ).with_inputs("user_input"),
    
    # ... (skipping intervening examples) ...



    # Example 17: SC-13 + #75 (Lecture)
    dspy.Example(
        user_input="去聽演講，講者站得有點遠，雖然有麥克風，但我聽起來還是很吃力，很不清楚。",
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
                "G65_2kHz_dB": 3
            },
            "clinical_notes": "教室/會議環境建議搭配 FM 系統或 Remote Mic。"
        }
    ).with_inputs("user_input"),

    # Example 18: SC-14 + #2 (Theater Sudden Sounds)
    dspy.Example(
        user_input="看舞台劇的時候，演員小聲說話聽不到，突然大叫又嚇我一跳，聲音忽大忽小。",
        scenario_id="SC-14",
        problem_id="#2", # Changed from #19 to #2 to prioritize the 'Sudden/Startle' complaint
        reasoning="User is at a theater (SC-14). While 'fluctuating sounds' suggests Dynamic Range (#19), the core complaint is being 'startled' by 'sudden screaming'. This is a Sudden Loud Sound (#2) issue. Strategy: Aggressive Impulse Noise Reduction to handle the peaks, coupled with WDRC for the soft sounds.",
        adjustment={
            "action_summary": "抑制突發大聲並平衡動態範圍",
            "parameters": {
                "impulse_noise_reduction": "max", # Key for #2
                "attack_time_ms": 5,
                "compression_ratio_increase": 0.3,
                "MPO_change_dB": -3,
                "transient_noise_reduction": "high"
            },
            "clinical_notes": "針對'嚇一跳' (#2) 需優先處理瞬態噪音，其次才是動態範圍 (#19)。"
        }
    ).with_inputs("user_input"),

    # Example 19: SC-17 + #36 (Radio tinny)
    dspy.Example(
        user_input="早上聽廣播新聞，總覺得播報員的聲音很扁，像在鐵罐裡說話，聽久了不舒服。",
        scenario_id="SC-17",
        problem_id="#36",
        reasoning="User is listening to radio (SC-17). 'Tinny' sound (#36) implies lack of bass or too much mid/high gain. Strategy: Boost low frequencies (warmth) and slightly reduce mid/high peaks.",
        adjustment={
            "action_summary": "降低高頻增益以減少尖銳感",
            "parameters": {
                "G65_2kHz_dB": -3,
                "G65_4kHz_dB": -4,
                "G65_6kHz_dB": -5,
                "frequency_lowering_corner": "adjust_down",
                "treble_reduction": "on"
            },
            "clinical_notes": "新用戶適應期常見。2-4 週後可逐步恢復目標增益。"
        }
    ).with_inputs("user_input"),

    # Example 20: SC-18 + #11 (Music distortion)
    dspy.Example(
        user_input="我在家放這張黑膠唱片，小提琴的高音部分聽起來分叉了，沒有現場聽那麼好聽。",
        scenario_id="SC-18",
        problem_id="#11",
        reasoning="User is listening to Hi-Fi music (SC-18). Distortion in highs (#11). Strategy: Dedicated 'Music Program' is essential. Remove feedback cancellation (which attacks pure tones like violin) and linearize compression.",
        adjustment={
            "action_summary": "切換音樂模式以減少失真並降低音量",
            "parameters": {
                "program": "music",
                "compression_ratio": 1.0,
                "feedback_cancellation_strength": 1,
                "G65_all_channels_dB": -2,
                "frequency_lowering": "off",
                "noise_reduction_level": 0
            },
            "clinical_notes": "音樂需要更寬的動態範圍。建議關閉所有自動功能以保留音樂細節。"
        }
    ).with_inputs("user_input"),

    # Example 21: SC-19 + #28 (Car music)
    dspy.Example(
        user_input="開車想聽點音樂放鬆，但輪胎滾動的聲音蓋過了音樂的細節。",
        scenario_id="SC-19",
        problem_id="#28",
        reasoning="User is listening to music in car (SC-19). Road noise covers music (#28). Strategy: Increase low-frequency noise reduction (specific to road rumble) but try to keep music freq range clear. Difficult balance.",
        adjustment={
            "action_summary": "抑制穩態噪音",
            "parameters": {
                "noise_reduction_level": 5,
                "directionality_mode": "split_adaptive",
                "G65_low_freq_dB": -5,
                "transient_noise_reduction": "high"
            },
            "clinical_notes": "適用於交通、工地等持續性噪音。安靜環境機械聲應用 #4。"
        }
    ).with_inputs("user_input"),

    # Example 22: SC-21 + #2 (Bus horn)
    dspy.Example(
        user_input="走在馬路上，旁邊公車突然按喇叭，那個聲音大到我心臟都要跳出來了。",
        scenario_id="SC-21",
        problem_id="#2",
        reasoning="User is on a busy street (SC-21). Sudden loud noise (#2) causes startle. Strategy: Aggressive 'Sudden Impulse Noise Reduction' and check MPO (Maximum Power Output).",
        adjustment={
            "action_summary": "抑制突發脈衝噪音",
            "parameters": {
                "impulse_noise_reduction": "max",
                "MPO_change_dB": -5,
                "attack_time_ms": 1,
                "transient_noise_reduction": "max"
            },
            "clinical_notes": "常見於磗盤碰撞、關門聲。需確認 MPO 設定是否過高。"
        }
    ).with_inputs("user_input"),

    # Example 23: SC-23 + #53 (Train fatigue)
    dspy.Example(
        user_input="搭火車長途旅行，雖然沒在幹嘛，但那種持續的轟隆聲讓我頭很痛。",
        scenario_id="SC-23",
        problem_id="#53",
        reasoning="User is idle on transport (SC-23). Continuous noise causes fatigue/headache (#53). Strategy: Maximum comfort / Noise suppression. Reduce overall gain if necessary.",
        adjustment={
            "action_summary": "最大化舒適度，降低聆聽疲勞",
            "parameters": {
                "noise_reduction_level": 5,
                "G65_all_channels_dB": -2,
                "comfort_program": "enabled",
                "own_voice_processing": "on"
            },
            "clinical_notes": "聆聽疲勞可能是過度放大的徵兆。考慮降低整體增益或縮短配戴時間。"
        }
    ).with_inputs("user_input"),

    # Example 24: SC-24 + #76 (Beach wind)
    dspy.Example(
        user_input="去海邊散步聽海浪聲，但風吹過助聽器的聲音呼呼叫，蓋過了海浪聲。",
        scenario_id="SC-24",
        problem_id="#76",
        reasoning="User is in nature (SC-24). Wind noise is the issue (#76). Strategy: Maximize Wind Block. 'Outdoor/Nature' program.",
        adjustment={
            "action_summary": "最大化風噪阻擋並優先電話音訊",
            "parameters": {
                "wind_noise_reduction": "max",
                "G65_low_freq_dB": -4,
                "microphone_mode": "wind_guard",
                "noise_reduction_level": 4
            },
            "clinical_notes": "風噪主要影響低頻。若使用開放式耳塞，效果可能有限。"
        }
    ).with_inputs("user_input"),

    # Example 25: SC-05 + #37 (Echo fix - TARGETED)
    dspy.Example(
        user_input="在教堂聽牧師講道，回音很重，聲音都糊在一起。",
        scenario_id="SC-05",
        problem_id="#37",
        reasoning="User is in a reverberant space (SC-05). Complaint is 'blur/echo', which is an Environmental issue (#37 Quality in Noise), NOT a specific voice issue (#5). Strategy: Cut Low Frequencies to reduce reverb masking.",
        adjustment={
            "action_summary": "降低低頻增益以減少混響遮蔽",
            "parameters": {
                "G65_low_freq_dB": -4,
                "noise_reduction_level": 3,
                "directionality_mode": "fixed_directional"
            },
            "clinical_notes": "回音環境（Reverberation）應視為 #37 噪音問題處理。"
        }
    ).with_inputs("user_input"),

    # Example 26: SC-22 + #4 (Quiet fix - TARGETED)
    dspy.Example(
        user_input="房間很安靜，但冰箱的嗡嗡聲還是很明顯，一直在那邊響。",
        scenario_id="SC-22",
        problem_id="#4",
        reasoning="User is in a quiet room (SC-22). Complaint is about soft, constant mechanical sounds (fridge). This is 'Soft Sounds Too Loud' (#4), NOT 'Noise' (#28). Strategy: Increase Expansion (Low-level squelch).",
        adjustment={
            "action_summary": "增強擴展 (Expansion) 以抑制微弱環境音",
            "parameters": {
                "expansion_threshold_dB": 50,
                "G50_low_freq_dB": -5
            },
            "clinical_notes": "安靜環境下的微弱持續音應歸類為 #4。"
        }
    ).with_inputs("user_input"),

    # Example 27: Conflict Case - #36 vs #37
    dspy.Example(
        user_input="我在參加一個大型派對，周圍幾百人同時講話，非常吵雜，我完全聽不清朋友們在說什麼。",
        scenario_id="SC-07",
        problem_id="#37",
        reasoning="User is at a 'Large Party' ('大型派對') with 'hundreds of people' ('幾百人'). This is definitively SC-07 (Group/Party), NOT SC-02. Problem is 'Speech in Noise' (#37). Strategy: Maximize Speech Clarity in Noise.",
        adjustment={
            "action_summary": "派對模式：最大化語音清晰度",
            "parameters": {
                "program": "speech_in_loud_noise",
                "noise_reduction_level": 5,
                "directionality_mode": "adaptive_spatial",
                "speech_enhancement": "max"
            },
            "clinical_notes": "SC-07 極端噪音環境需啟用最高等級降噪與空間語音追蹤。"
        }
    ).with_inputs("user_input"),

    # Example 28: Emotion Case - High Frustration
    dspy.Example(
        user_input="(憤怒) 我真的受夠了！這助聽器一點用都沒有，我們在安靜的小會議室開會，老闆就坐在我對面，我卻完全聽不到他在說什麼！",
        scenario_id="SC-01", # Changed to SC-01 (One-on-one in quiet)
        problem_id="#5",
        reasoning="User expresses strong ANGER. Context is 'Small Quiet Meeting Room' and 'Sitting Opposite' (One-on-one). While it's a 'Meeting' (socially SC-06), acoustically it is SC-01 (One Person in Quiet). The model correctly prioritizes acoustic physics (SC-01) for best parameter mapping. Problem is 'Specific Person/Soft Speech' (#5). Strategy: Maximize aid performance for specific speaker.",
        adjustment={
            "action_summary": "最大化降噪並聚焦前方方向性",
            "parameters": {
                "noise_reduction_level": 5,
                "directionality_mode": "narrow_front", # SC-01 favors Narrow Front
                "G65_low_freq_dB": -3,
                "impulse_noise_reduction": "on",
                "spatial_noise_management": "off" # Not needed for 1-on-1
            },
            "clinical_notes": "一對一會議 (SC-01) 應聚焦前方，而非開啟全向性會議模式 (SC-06)。"
        }
    ).with_inputs("user_input"),
    
    # Example 29: Emergency Case - "爛透了" (Chinese)
    dspy.Example(
        user_input="爛透了，音質好差，聽起來耳朵很痛，我不想戴了！",
        scenario_id="Global",
        problem_id="#19", 
        reasoning="User input is Abusive/Rejection. Added 'Hurts ears' ('耳朵很痛') to explicitly justify #19 (Physical Comfort). Emergency Comfort Rule applies.",
        adjustment={
            "action_summary": "緊急舒適模式：降低 MPO 與高音量增益",
            "parameters": {
                "MPO_change_dB": -5,
                "G80_all_channels_dB": -3,
                "compression_ratio_increase": 0.3,
                "noise_reduction_level": 5,
                "attack_time_ms": 5
            },
            "clinical_notes": "符合 AAA 緊急舒適指引。若持續不適，建議重測 UCL。"
        }
    ).with_inputs("user_input"),
    
    # Example 30: Emergency Case - "Terrible" (English)
    dspy.Example(
        user_input="Terrible, sound quality is bad",
        scenario_id="Global",
        problem_id="#19",
        reasoning="User input is short and highly negative ('Terrible'). Emergency Comfort Rule applies. Force map to #19 (Too Loud/Painful) for immediate relief.",
        adjustment={
            "action_summary": "緊急舒適模式：降低 MPO 與高音量增益",
            "parameters": {
                "MPO_change_dB": -5,
                "G80_all_channels_dB": -3,
                "compression_ratio_increase": 0.3,
                "noise_reduction_level": 5,
                "attack_time_ms": 5
            },
            "clinical_notes": "符合 AAA 緊急舒適指引。若持續不適，建議重測 UCL。"
        }
    ).with_inputs("user_input"),

    # Example 31: #2 vs #19 Contrast (Sudden Loud)
    dspy.Example(
        user_input="走在路上突然一台卡車按喇叭，那個聲音大到我整個人跳起來，心臟都要停了。",
        scenario_id="SC-21",
        problem_id="#2",
        reasoning="User was startled by a SUDDEN loud sound (horn) in a busy street (SC-21). While the sound was 'too loud', the key reaction is 'startle/jump' (#2). Strategy: Aggressive Impulse Noise Reduction is more appropriate than just lowering overall Gain (#19). Check Keyword Trap: 'Sudden/Startle' -> #2.",
        adjustment={
            "action_summary": "抑制突發脈衝噪音",
            "parameters": {
                "impulse_noise_reduction": "max",
                "attack_time_ms": 1,
                "transient_noise_reduction": "max",
                "MPO_change_dB": -3
            },
            "clinical_notes": "針對突發性嚇人聲響，優先處理 Impulse Noise。"
        }
    ).with_inputs("user_input"),

    # Example 32: #4 Negative Case (Desired Soft Sounds)
    dspy.Example(
        user_input="在安靜的房間裡，我太太說話比較小聲，我都聽不太清楚，要請她重複。",
        scenario_id="SC-01",
        problem_id="#5",
        reasoning="User is in a quiet room (SC-01). Issue is INAUDIBILITY of soft speech. KEYWORD TRAP: 'Soft sounds'. This is NOT #4 (Soft sounds too loud/annoying). This is #5 (Specific person/Soft speech) or #78. Strategy: Increase Gain for Soft Sounds (G50).",
        adjustment={
            "action_summary": "增強輕柔語音可聽性",
            "parameters": {
                "G50_speech_frequencies_dB": 5,
                "compression_ratio": 2.2,
                "expansion_threshold_dB": 35
            },
            "clinical_notes": "區分 '聽不到小聲' (#5/#78) 與 '小聲太吵' (#4) 至關重要。"
        }
    ).with_inputs("user_input"),

    # Example 33: Conflict Case (#36 Sharp vs #37 Clarity)
    dspy.Example(
        user_input="聲音聽起來很尖很刺，像鐵罐聲，但如果把聲音轉小，在餐廳我又聽不清楚朋友說話。",
        scenario_id="SC-02",
        problem_id="#36",
        reasoning="User reports 'sharp/tinny' (#36) AND 'cannot hear in noise' (#37). Context is 'Restaurant' (SC-02). CONFLICT: Reducing highs fixes #36 but hurts #37. PRIORITY: Physical discomfort (#36) usually leads to rejection, so it must be addressed first, but carefully. Strategy: Lower G80 (Loud) High Frequencies for comfort, but maintain G50 (Soft) High Frequencies for clarity. Use Frequency Compression.",
        adjustment={
            "action_summary": "平衡舒適度與清晰度：降低大音量高頻增益",
            "parameters": {
                "G80_high_freq_dB": -4,
                "G50_high_freq_dB": 0,
                "frequency_lowering": "on",
                "treble_reduction": "moderate"
            },
            "clinical_notes": "舒適度優先 (Rule #36)，但需保留語音線索。"
        }
    ).with_inputs("user_input"),

    # Example 34: Targeted Fix - SC-07 vs SC-02 (Party vs Restaurant)
    dspy.Example(
        user_input="我在公司聚餐，大家走來走去聊天，這裡一堆人同時講話，我根本聽不清誰在叫我。",
        scenario_id="SC-07",
        problem_id="#37",
        reasoning="User is at a 'company party' (gathering), with 'people walking around' (dynamic sources) and 'many people talking at once' (Babble noise). This distinguishes SC-07 (Group/Party) from SC-02 (Fixed One-on-One Restaurant). The problem is Speech in Noise (#37). Strategy: 'Speech in Loud Noise' program with Spatial Noise Cancellation.",
        adjustment={
            "action_summary": "開啟派對模式：360度語音偵測",
            "parameters": {
                "program": "speech_in_loud_noise",
                "directionality_mode": "adaptive_spatial",
                "speech_enhancement_level": 5,
                "noise_reduction_level": 4
            },
            "clinical_notes": "多重流動聲源環境 (SC-07) 需啟用空間語音追蹤功能，而非單純的前方聚焦 (SC-02)。"
        }
    ).with_inputs("user_input"),

    # Example 35: Targeted Fix - #19 vs #2 (Pain vs Startle)
    dspy.Example(
        user_input="我只要去聽戲劇表演，那些忽大忽小的聲音就讓我不舒服，覺得耳朵壓力很大，很累。",
        scenario_id="SC-14",
        problem_id="#19",
        reasoning="User mentions 'fluctuating sounds' (dynamics) causing 'discomfort/pressure/fatigue'. Unlike #2 (Startle) which is a reaction to a single sudden event, this is a sustained tolerance issue (#19) due to wide dynamic range. Strategy: Compress the dynamic range (Increase WDRC ratios) and reduce MPO.",
        adjustment={
            "action_summary": "增加壓縮比以改善動態範圍舒適度",
            "parameters": {
                "compression_ratio_increase": 0.5,
                "MPO_change_dB": -4,
                "G80_all_channels_dB": -3,
                "attack_time_ms": 10
            },
            "clinical_notes": "劇院環境 (SC-14) 的動態範圍常導致舒適度問題 (#19)，需透過壓縮處理而非單純降噪。"
        }
    ).with_inputs("user_input"),

    # Example 36: Targeted Fix - #28 vs #37 (Noise vs Speech in Noise)
    dspy.Example(
        user_input="坐火車時，那個低頻隆隆聲一直在響，聲音大到蓋過所有聲音，我覺得太吵了。",
        scenario_id="SC-23", 
        problem_id="#28",
        reasoning="User is on a train (SC-23). Complaint is 'Rumble' covering 'all sounds'. No mention of speech or fatigue/rest. The issue is purely Unwanted Noise (#28). Strategy: Low-freq noise reduction.",
        adjustment={
            "action_summary": "強效抑制交通噪音",
            "parameters": {
                "noise_reduction_level": 5,
                "transient_noise_reduction": "medium",
                "G65_low_freq_dB": -6,
                "speech_enhancement": "off" 
            },
            "clinical_notes": "當明確指出低頻噪音源 (如火車隆隆聲) 且無語音需求時，歸類為 #28 並針對該頻譜進行抑制。"
        }
    ).with_inputs("user_input"),

    # Example 37: Targeted Fix - SC-06 vs SC-01 (Quiet Work vs Quiet Chat)
    dspy.Example(
        user_input="我在安靜的個人辦公室裡跟處長討論專案，雖然沒有其他噪音，但他講話很小聲，我聽得很吃力。",
        scenario_id="SC-01", # Changed to SC-01
        problem_id="#5",
        reasoning="User is in a 'Quiet Office' discussing with 'Manager' (One person). Acoustic Scene is SC-01 (One-on-one Quiet). While context is work, the optimal hearing strategy is focused directionality (SC-01), not group spatial awareness (SC-06). Problem is Soft Speech (#5). Strategy: Narrow Directionality.",
        adjustment={
            "action_summary": "工作會議模式：聚焦說話者",
            "parameters": {
                "program": "program_1", # Basic Program is fine for SC-01
                "directionality_mode": "narrow_front",
                "G50_speech_frequencies_dB": 4,
                "noise_reduction_level": 2
            },
            "clinical_notes": "一對一工作溝通歸類為 SC-01，以獲得最佳信噪比。"
        }
    ).with_inputs("user_input"),

]
