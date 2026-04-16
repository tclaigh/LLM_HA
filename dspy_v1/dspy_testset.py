# -*- coding: utf-8 -*-
"""
DSPy 獨立測試集 (Independent Test Set)

此測試集包含 168 個範例，
由訓練集的語言變體自動生成，用於驗證模型泛化能力。
"""

import dspy

testset = [
    dspy.Example(
        user_input="餐廳太吵，聽不清楚。",
        scenario_id="SC-02",
        problem_id="#37",
        reasoning="Variant 1 of Example 1",
        adjustment={"action_summary": "最大化降噪並聚焦前方方向性", "parameters": {"noise_reduction_level": 5, "directionality_mode": "adaptive_narrow", "G65_low_freq_dB": -3, "impulse_noise_reduction": "on"}, "clinical_notes": "餐廳環境建議使用窄波束方向性。可考慮遠端麥克風配件。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="餐廳太吵了，我聽不到朋友說話，而且盤子聲好刺耳。",
        scenario_id="SC-02",
        problem_id="#37",
        reasoning="Variant 2 of Example 1",
        adjustment={"action_summary": "最大化降噪並聚焦前方方向性", "parameters": {"noise_reduction_level": 5, "directionality_mode": "adaptive_narrow", "G65_low_freq_dB": -3, "impulse_noise_reduction": "on"}, "clinical_notes": "餐廳環境建議使用窄波束方向性。可考慮遠端麥克風配件。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="這家餐廳的背景噪音非常干擾，我不僅聽不到對面朋友在說什麼，連洗盤子的碰撞聲都尖銳到讓我感到很不舒服。",
        scenario_id="SC-02",
        problem_id="#37",
        reasoning="Variant 3 of Example 1",
        adjustment={"action_summary": "最大化降噪並聚焦前方方向性", "parameters": {"noise_reduction_level": 5, "directionality_mode": "adaptive_narrow", "G65_low_freq_dB": -3, "impulse_noise_reduction": "on"}, "clinical_notes": "餐廳環境建議使用窄波束方向性。可考慮遠端麥克風配件。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="開車引擎太吵聽不到後座",
        scenario_id="SC-03",
        problem_id="#51",
        reasoning="Variant 1 of Example 2",
        adjustment={"action_summary": "降低引擎噪音，擴展拾音範圍以接收後方語音", "parameters": {"directionality_mode": "omnidirectional", "G65_low_freq_dB": -5, "noise_reduction_level": 3, "speech_enhancement": "on", "rear_focus": "enabled"}, "clinical_notes": "車內環境特殊，需平衡引擎噪音與後座語音。可考慮專用 Car Program。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="我開車時引擎聲非常干擾，導致老婆在後座跟我說話我完全聽不到",
        scenario_id="SC-03",
        problem_id="#51",
        reasoning="Variant 2 of Example 2",
        adjustment={"action_summary": "降低引擎噪音，擴展拾音範圍以接收後方語音", "parameters": {"directionality_mode": "omnidirectional", "G65_low_freq_dB": -5, "noise_reduction_level": 3, "speech_enhancement": "on", "rear_focus": "enabled"}, "clinical_notes": "車內環境特殊，需平衡引擎噪音與後座語音。可考慮專用 Car Program。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="當我一邊開車一邊想跟坐在後座的老婆聊天時，吵雜的引擎聲總會蓋過她的聲音，害我沒辦法聽清楚她在講什麼",
        scenario_id="SC-03",
        problem_id="#51",
        reasoning="Variant 3 of Example 2",
        adjustment={"action_summary": "降低引擎噪音，擴展拾音範圍以接收後方語音", "parameters": {"directionality_mode": "omnidirectional", "G65_low_freq_dB": -5, "noise_reduction_level": 3, "speech_enhancement": "on", "rear_focus": "enabled"}, "clinical_notes": "車內環境特殊，需平衡引擎噪音與後座語音。可考慮專用 Car Program。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="戶外通話風聲太吵",
        scenario_id="SC-11",
        problem_id="#76",
        reasoning="Variant 1 of Example 3",
        adjustment={"action_summary": "最大化風噪阻擋並優先電話音訊", "parameters": {"wind_noise_reduction": "max", "G65_low_freq_dB": -4, "microphone_mode": "wind_guard", "noise_reduction_level": 4}, "clinical_notes": "風噪主要影響低頻。若使用開放式耳塞，效果可能有限。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="外面風聲大到我頭痛，講電話根本聽不到對方的聲音",
        scenario_id="SC-11",
        problem_id="#76",
        reasoning="Variant 2 of Example 3",
        adjustment={"action_summary": "最大化風噪阻擋並優先電話音訊", "parameters": {"wind_noise_reduction": "max", "G65_low_freq_dB": -4, "microphone_mode": "wind_guard", "noise_reduction_level": 4}, "clinical_notes": "風噪主要影響低頻。若使用開放式耳塞，效果可能有限。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="我在戶外走路講電話，強烈風聲吵得我頭很痛，背景音完全蓋過對方的說話聲，讓我根本聽不清楚內容",
        scenario_id="SC-11",
        problem_id="#76",
        reasoning="Variant 3 of Example 3",
        adjustment={"action_summary": "最大化風噪阻擋並優先電話音訊", "parameters": {"wind_noise_reduction": "max", "G65_low_freq_dB": -4, "microphone_mode": "wind_guard", "noise_reduction_level": 4}, "clinical_notes": "風噪主要影響低頻。若使用開放式耳塞，效果可能有限。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="演唱會音質破且吵。",
        scenario_id="SC-15",
        problem_id="#11",
        reasoning="Variant 1 of Example 4",
        adjustment={"action_summary": "切換音樂模式以減少失真並降低音量", "parameters": {"program": "music", "compression_ratio": 1.0, "feedback_cancellation_strength": 1, "G65_all_channels_dB": -2, "frequency_lowering": "off", "noise_reduction_level": 0}, "clinical_notes": "音樂需要更寬的動態範圍。建議關閉所有自動功能以保留音樂細節。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="演唱會音樂聽起來很破碎，音量大到讓我很不舒服。",
        scenario_id="SC-15",
        problem_id="#11",
        reasoning="Variant 2 of Example 4",
        adjustment={"action_summary": "切換音樂模式以減少失真並降低音量", "parameters": {"program": "music", "compression_ratio": 1.0, "feedback_cancellation_strength": 1, "G65_all_channels_dB": -2, "frequency_lowering": "off", "noise_reduction_level": 0}, "clinical_notes": "音樂需要更寬的動態範圍。建議關閉所有自動功能以保留音樂細節。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="我現在正在聽演唱會，但是助聽器傳來的聲音聽起來有雜訊且裂開，加上音量實在太過巨大，震得我非常不舒服。",
        scenario_id="SC-15",
        problem_id="#11",
        reasoning="Variant 3 of Example 4",
        adjustment={"action_summary": "切換音樂模式以減少失真並降低音量", "parameters": {"program": "music", "compression_ratio": 1.0, "feedback_cancellation_strength": 1, "G65_all_channels_dB": -2, "frequency_lowering": "off", "noise_reduction_level": 0}, "clinical_notes": "音樂需要更寬的動態範圍。建議關閉所有自動功能以保留音樂細節。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="家裡雜音大到沒法看書",
        scenario_id="SC-22",
        problem_id="#4",
        reasoning="Variant 1 of Example 5",
        adjustment={"action_summary": "抑制輕柔背景音", "parameters": {"expansion_threshold_dB": 45, "expansion_ratio": 2.0, "G50_all_channels_dB": -3, "G65_low_freq_dB": -2}, "clinical_notes": "適用於安靜環境中的機械聲 (時鐘、冰箱)。不可與 #28 混淆。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="我在家看書時，冰箱跟時鐘的雜音吵到讓我很難專心",
        scenario_id="SC-22",
        problem_id="#4",
        reasoning="Variant 2 of Example 5",
        adjustment={"action_summary": "抑制輕柔背景音", "parameters": {"expansion_threshold_dB": 45, "expansion_ratio": 2.0, "G50_all_channels_dB": -3, "G65_low_freq_dB": -2}, "clinical_notes": "適用於安靜環境中的機械聲 (時鐘、冰箱)。不可與 #28 混淆。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="每當我想在家裡安靜看書，時鐘滴答聲跟冰箱運轉的嗡嗡聲就變得很刺耳，吵到讓我根本沒辦法集中精神",
        scenario_id="SC-22",
        problem_id="#4",
        reasoning="Variant 3 of Example 5",
        adjustment={"action_summary": "抑制輕柔背景音", "parameters": {"expansion_threshold_dB": 45, "expansion_ratio": 2.0, "G50_all_channels_dB": -3, "G65_low_freq_dB": -2}, "clinical_notes": "適用於安靜環境中的機械聲 (時鐘、冰箱)。不可與 #28 混淆。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="孫女說話太刺耳",
        scenario_id="SC-04",
        problem_id="#36",
        reasoning="Variant 1 of Example 6",
        adjustment={"action_summary": "降低高頻增益以減少尖銳感", "parameters": {"G65_2kHz_dB": -3, "G65_4kHz_dB": -4, "G65_6kHz_dB": -5, "frequency_lowering_corner": "adjust_down", "treble_reduction": "on"}, "clinical_notes": "新用戶適應期常見。2-4 週後可逐步恢復目標增益。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="孫女講話音調高，助聽器聽起來很刺耳，好像金屬聲。",
        scenario_id="SC-04",
        problem_id="#36",
        reasoning="Variant 2 of Example 6",
        adjustment={"action_summary": "降低高頻增益以減少尖銳感", "parameters": {"G65_2kHz_dB": -3, "G65_4kHz_dB": -4, "G65_6kHz_dB": -5, "frequency_lowering_corner": "adjust_down", "treble_reduction": "on"}, "clinical_notes": "新用戶適應期常見。2-4 週後可逐步恢復目標增益。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="每當我孫女說話時，助聽器傳來的聲音就很尖銳，那種冷冰冰的金屬摩擦聲，聽起來真的讓我覺得非常刺耳。",
        scenario_id="SC-04",
        problem_id="#36",
        reasoning="Variant 3 of Example 6",
        adjustment={"action_summary": "降低高頻增益以減少尖銳感", "parameters": {"G65_2kHz_dB": -3, "G65_4kHz_dB": -4, "G65_6kHz_dB": -5, "frequency_lowering_corner": "adjust_down", "treble_reduction": "on"}, "clinical_notes": "新用戶適應期常見。2-4 週後可逐步恢復目標增益。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="在家接電話聽不清",
        scenario_id="SC-10",
        problem_id="#10",
        reasoning="Variant 1 of Example 7",
        adjustment={"action_summary": "優化電話語音頻率", "parameters": {"program": "phone_acoustic", "G65_1kHz_dB": 2, "G65_2kHz_dB": 3, "noise_reduction_level": 2, "acoustic_phone_detection": "on"}, "clinical_notes": "確認電話相容性評等 (M/T rating)。若有 Telecoil，建議使用 T-coil 模式。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="我在家裡接電話的時候，明明環境很安靜，卻還是聽不清楚對方的聲音",
        scenario_id="SC-10",
        problem_id="#10",
        reasoning="Variant 2 of Example 7",
        adjustment={"action_summary": "優化電話語音頻率", "parameters": {"program": "phone_acoustic", "G65_1kHz_dB": 2, "G65_2kHz_dB": 3, "noise_reduction_level": 2, "acoustic_phone_detection": "on"}, "clinical_notes": "確認電話相容性評等 (M/T rating)。若有 Telecoil，建議使用 T-coil 模式。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="雖然家裡的環境已經非常安靜了，可是每當我拿起電話要和別人溝通時，對方的聲音聽起來還是很小聲或是不太清楚",
        scenario_id="SC-10",
        problem_id="#10",
        reasoning="Variant 3 of Example 7",
        adjustment={"action_summary": "優化電話語音頻率", "parameters": {"program": "phone_acoustic", "G65_1kHz_dB": 2, "G65_2kHz_dB": 3, "noise_reduction_level": 2, "acoustic_phone_detection": "on"}, "clinical_notes": "確認電話相容性評等 (M/T rating)。若有 Telecoil，建議使用 T-coil 模式。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="吸塵器吵到受不了",
        scenario_id="SC-20",
        problem_id="#19",
        reasoning="Variant 1 of Example 8",
        adjustment={"action_summary": "緊急舒適模式：降低 MPO 與高音量增益", "parameters": {"MPO_change_dB": -5, "G80_all_channels_dB": -3, "compression_ratio_increase": 0.3, "noise_reduction_level": 5, "attack_time_ms": 5}, "clinical_notes": "符合 AAA 緊急舒適指引。若持續不適，建議重測 UCL。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="吸塵器的聲音太吵了，我非得把助聽器摘掉才受得了",
        scenario_id="SC-20",
        problem_id="#19",
        reasoning="Variant 2 of Example 8",
        adjustment={"action_summary": "緊急舒適模式：降低 MPO 與高音量增益", "parameters": {"MPO_change_dB": -5, "G80_all_channels_dB": -3, "compression_ratio_increase": 0.3, "noise_reduction_level": 5, "attack_time_ms": 5}, "clinical_notes": "符合 AAA 緊急舒適指引。若持續不適，建議重測 UCL。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="在家開吸塵器時，巨大的噪音吵得我耳朵發疼，大聲到我完全無法忍受，非得立刻把助聽器拿下來不可",
        scenario_id="SC-20",
        problem_id="#19",
        reasoning="Variant 3 of Example 8",
        adjustment={"action_summary": "緊急舒適模式：降低 MPO 與高音量增益", "parameters": {"MPO_change_dB": -5, "G80_all_channels_dB": -3, "compression_ratio_increase": 0.3, "noise_reduction_level": 5, "attack_time_ms": 5}, "clinical_notes": "符合 AAA 緊急舒適指引。若持續不適，建議重測 UCL。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="雙耳聽起來不平衡",
        scenario_id="SC-01",
        problem_id="#26",
        reasoning="Variant 1 of Example 9",
        adjustment={"action_summary": "調整雙耳平衡", "parameters": {"balance_adjustment_dB": {"right": 2, "left": 0}, "binaural_sync": "on"}, "clinical_notes": "雙耳平衡應透過臨床雙耳響度平衡測試 (Binaural Loudness Balancing) 確定。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="我在家跟太太聊天，總覺得左耳比右耳清楚。",
        scenario_id="SC-01",
        problem_id="#26",
        reasoning="Variant 2 of Example 9",
        adjustment={"action_summary": "調整雙耳平衡", "parameters": {"balance_adjustment_dB": {"right": 2, "left": 0}, "binaural_sync": "on"}, "clinical_notes": "雙耳平衡應透過臨床雙耳響度平衡測試 (Binaural Loudness Balancing) 確定。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="在客廳跟太太聊天的時候，我感覺助聽器兩邊的聲音不太平衡，左耳聽得非常清楚，但右耳就感覺差了一點。",
        scenario_id="SC-01",
        problem_id="#26",
        reasoning="Variant 3 of Example 9",
        adjustment={"action_summary": "調整雙耳平衡", "parameters": {"balance_adjustment_dB": {"right": 2, "left": 0}, "binaural_sync": "on"}, "clinical_notes": "雙耳平衡應透過臨床雙耳響度平衡測試 (Binaural Loudness Balancing) 確定。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="對面聽得到，廚房聽不到。",
        scenario_id="SC-06",
        problem_id="#78",
        reasoning="Variant 1 of Example 10",
        adjustment={"action_summary": "增加低音量增益以接收遠距語音", "parameters": {"G50_all_channels_dB": 3, "expansion_ratio": 1.2, "directionality_mode": "omnidirectional"}, "clinical_notes": "若距離超過 2 公尺，考慮遠端麥克風或 Remote Mic 配件。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="聚餐時對面講話我聽得見，可是廚房那邊喊我就完全聽不到了。",
        scenario_id="SC-06",
        problem_id="#78",
        reasoning="Variant 2 of Example 10",
        adjustment={"action_summary": "增加低音量增益以接收遠距語音", "parameters": {"G50_all_channels_dB": 3, "expansion_ratio": 1.2, "directionality_mode": "omnidirectional"}, "clinical_notes": "若距離超過 2 公尺，考慮遠端麥克風或 Remote Mic 配件。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="全家人聚在一起吃飯，雖然對面的人說話聽得很清楚，但如果女兒在廚房喊我，我卻完全沒發現她在叫我。",
        scenario_id="SC-06",
        problem_id="#78",
        reasoning="Variant 3 of Example 10",
        adjustment={"action_summary": "增加低音量增益以接收遠距語音", "parameters": {"G50_all_channels_dB": 3, "expansion_ratio": 1.2, "directionality_mode": "omnidirectional"}, "clinical_notes": "若距離超過 2 公尺，考慮遠端麥克風或 Remote Mic 配件。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="電視配樂太吵聽不清楚",
        scenario_id="SC-16",
        problem_id="#8",
        reasoning="Variant 1 of Example 11",
        adjustment={"action_summary": "優化電視語音清晰度", "parameters": {"program": "tv", "G65_1kHz_dB": 3, "G65_2kHz_dB": 4, "G65_low_freq_dB": -3, "noise_reduction_level": 2}, "clinical_notes": "最佳方案為使用電視串流配件 (TV Streamer)。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="看電視時音樂太吵，聽不清人聲，表現比耳機差很多",
        scenario_id="SC-16",
        problem_id="#8",
        reasoning="Variant 2 of Example 11",
        adjustment={"action_summary": "優化電視語音清晰度", "parameters": {"program": "tv", "G65_1kHz_dB": 3, "G65_2kHz_dB": 4, "G65_low_freq_dB": -3, "noise_reduction_level": 2}, "clinical_notes": "最佳方案為使用電視串流配件 (TV Streamer)。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="每次在家看電視，配樂的聲音都大到蓋過演員對白，讓我很難聽清楚內容，感覺表現比以前戴耳機的時候差很多",
        scenario_id="SC-16",
        problem_id="#8",
        reasoning="Variant 3 of Example 11",
        adjustment={"action_summary": "優化電視語音清晰度", "parameters": {"program": "tv", "G65_1kHz_dB": 3, "G65_2kHz_dB": 4, "G65_low_freq_dB": -3, "noise_reduction_level": 2}, "clinical_notes": "最佳方案為使用電視串流配件 (TV Streamer)。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="教堂回音重，聽不到。",
        scenario_id="SC-05",
        problem_id="#37",
        reasoning="Variant 1 of Example 12",
        adjustment={"action_summary": "最大化降噪並聚焦前方方向性", "parameters": {"noise_reduction_level": 5, "directionality_mode": "adaptive_narrow", "G65_low_freq_dB": -3, "impulse_noise_reduction": "on", "spatial_noise_management": "on"}, "clinical_notes": "適用於餐廳、派對等多說話者環境。若仍有困難，考慮遠端麥克風配件。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="在教堂聽牧師講道時回音很大，聲音都糊在一起，完全聽不清楚。",
        scenario_id="SC-05",
        problem_id="#37",
        reasoning="Variant 2 of Example 12",
        adjustment={"action_summary": "最大化降噪並聚焦前方方向性", "parameters": {"noise_reduction_level": 5, "directionality_mode": "adaptive_narrow", "G65_low_freq_dB": -3, "impulse_noise_reduction": "on", "spatial_noise_management": "on"}, "clinical_notes": "適用於餐廳、派對等多說話者環境。若仍有困難，考慮遠端麥克風配件。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="我在教堂做禮拜時，由於挑高的空間產生強烈回音，導致牧師講道的聲音都疊在一起，讓我完全沒辦法聽清楚內容。",
        scenario_id="SC-05",
        problem_id="#37",
        reasoning="Variant 3 of Example 12",
        adjustment={"action_summary": "最大化降噪並聚焦前方方向性", "parameters": {"noise_reduction_level": 5, "directionality_mode": "adaptive_narrow", "G65_low_freq_dB": -3, "impulse_noise_reduction": "on", "spatial_noise_management": "on"}, "clinical_notes": "適用於餐廳、派對等多說話者環境。若仍有困難，考慮遠端麥克風配件。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="酒會太吵聽不清",
        scenario_id="SC-07",
        problem_id="#37",
        reasoning="Variant 1 of Example 13",
        adjustment={"action_summary": "最大化降噪並聚焦前方方向性", "parameters": {"noise_reduction_level": 5, "directionality_mode": "adaptive_narrow", "G65_low_freq_dB": -3, "impulse_noise_reduction": "on", "spatial_noise_management": "on"}, "clinical_notes": "適用於餐廳、派對等多說話者環境。若仍有困難，考慮遠端麥克風配件。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="酒會上每個人都在大聲說笑，吵到我沒辦法聽朋友講話。",
        scenario_id="SC-07",
        problem_id="#37",
        reasoning="Variant 2 of Example 13",
        adjustment={"action_summary": "最大化降噪並聚焦前方方向性", "parameters": {"noise_reduction_level": 5, "directionality_mode": "adaptive_narrow", "G65_low_freq_dB": -3, "impulse_noise_reduction": "on", "spatial_noise_management": "on"}, "clinical_notes": "適用於餐廳、派對等多說話者環境。若仍有困難，考慮遠端麥克風配件。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="我在參加雞尾酒會，現場充滿了交談聲和嬉笑聲，環境音實在太過吵雜，導致我完全沒辦法集中精神聽清楚朋友在說什麼。",
        scenario_id="SC-07",
        problem_id="#37",
        reasoning="Variant 3 of Example 13",
        adjustment={"action_summary": "最大化降噪並聚焦前方方向性", "parameters": {"noise_reduction_level": 5, "directionality_mode": "adaptive_narrow", "G65_low_freq_dB": -3, "impulse_noise_reduction": "on", "spatial_noise_management": "on"}, "clinical_notes": "適用於餐廳、派對等多說話者環境。若仍有困難，考慮遠端麥克風配件。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="火車太吵難聊天",
        scenario_id="SC-08",
        problem_id="#37",
        reasoning="Variant 1 of Example 14",
        adjustment={"action_summary": "交通噪音中的語音增強", "parameters": {"noise_reduction_level": 5, "speech_enhancement_level": 4, "directionality_mode": "split_adaptive", "G65_low_freq_dB": -5, "transient_noise_reduction": "high"}, "clinical_notes": "雖有背景噪音(#28)，但因涉及溝通需求，應優先歸類為噪音下語音(#37)。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="火車行進聲好大，跟朋友講話都要用喊的，真累。",
        scenario_id="SC-08",
        problem_id="#37",
        reasoning="Variant 2 of Example 14",
        adjustment={"action_summary": "交通噪音中的語音增強", "parameters": {"noise_reduction_level": 5, "speech_enhancement_level": 4, "directionality_mode": "split_adaptive", "G65_low_freq_dB": -5, "transient_noise_reduction": "high"}, "clinical_notes": "雖有背景噪音(#28)，但因涉及溝通需求，應優先歸類為噪音下語音(#37)。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="搭火車時想和朋友敘舊，但車廂內的運轉聲非常刺耳，蓋過了說話聲，讓我們交談起來覺得非常辛苦且費力。",
        scenario_id="SC-08",
        problem_id="#37",
        reasoning="Variant 3 of Example 14",
        adjustment={"action_summary": "交通噪音中的語音增強", "parameters": {"noise_reduction_level": 5, "speech_enhancement_level": 4, "directionality_mode": "split_adaptive", "G65_low_freq_dB": -5, "transient_noise_reduction": "high"}, "clinical_notes": "雖有背景噪音(#28)，但因涉及溝通需求，應優先歸類為噪音下語音(#37)。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="小朋友尖叫耳痛",
        scenario_id="SC-09",
        problem_id="#19",
        reasoning="Variant 1 of Example 15",
        adjustment={"action_summary": "緊急舒適模式：降低 MPO 與高音量增益", "parameters": {"MPO_change_dB": -5, "G80_all_channels_dB": -3, "compression_ratio_increase": 0.3, "noise_reduction_level": 5, "attack_time_ms": 5}, "clinical_notes": "符合 AAA 緊急舒適指引。若持續不適，建議重測 UCL。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="去接孫子放學時，小孩尖叫聲很大，聽起來刺耳到耳朵會痛。",
        scenario_id="SC-09",
        problem_id="#19",
        reasoning="Variant 2 of Example 15",
        adjustment={"action_summary": "緊急舒適模式：降低 MPO 與高音量增益", "parameters": {"MPO_change_dB": -5, "G80_all_channels_dB": -3, "compression_ratio_increase": 0.3, "noise_reduction_level": 5, "attack_time_ms": 5}, "clinical_notes": "符合 AAA 緊急舒適指引。若持續不適，建議重測 UCL。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="我去幼兒園接孫子的時候，一堆小孩尖叫大笑的聲音頻率實在太尖銳，吵到讓我耳朵感到一陣陣刺痛。",
        scenario_id="SC-09",
        problem_id="#19",
        reasoning="Variant 3 of Example 15",
        adjustment={"action_summary": "緊急舒適模式：降低 MPO 與高音量增益", "parameters": {"MPO_change_dB": -5, "G80_all_channels_dB": -3, "compression_ratio_increase": 0.3, "noise_reduction_level": 5, "attack_time_ms": 5}, "clinical_notes": "符合 AAA 緊急舒適指引。若持續不適，建議重測 UCL。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="視訊會議遠的聽不清",
        scenario_id="SC-12",
        problem_id="#5",
        reasoning="Variant 1 of Example 16",
        adjustment={"action_summary": "增強輕柔語音可聽性", "parameters": {"compression_ratio": 2.5, "G50_speech_frequencies_dB": 5, "speech_enhancement": "on", "adaptive_directionality": "on"}, "clinical_notes": "視訊會議中，距離與音量差異需透過壓縮與增益解決。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="用電腦開會聽喇叭，有些人離麥克風遠就聽不清楚。",
        scenario_id="SC-12",
        problem_id="#5",
        reasoning="Variant 2 of Example 16",
        adjustment={"action_summary": "增強輕柔語音可聽性", "parameters": {"compression_ratio": 2.5, "G50_speech_frequencies_dB": 5, "speech_enhancement": "on", "adaptive_directionality": "on"}, "clinical_notes": "視訊會議中，距離與音量差異需透過壓縮與增益解決。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="當我用電腦喇叭開視訊會議，雖然部分同事聲音很清楚，但只要有人離麥克風稍微遠一點，我就完全聽不見他在說什麼。",
        scenario_id="SC-12",
        problem_id="#5",
        reasoning="Variant 3 of Example 16",
        adjustment={"action_summary": "增強輕柔語音可聽性", "parameters": {"compression_ratio": 2.5, "G50_speech_frequencies_dB": 5, "speech_enhancement": "on", "adaptive_directionality": "on"}, "clinical_notes": "視訊會議中，距離與音量差異需透過壓縮與增益解決。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="演講太遠聽不清楚",
        scenario_id="SC-13",
        problem_id="#75",
        reasoning="Variant 1 of Example 17",
        adjustment={"action_summary": "聚焦遠距講者", "parameters": {"program": "lecture", "directionality_mode": "narrow_front", "noise_reduction_level": 3, "G65_1kHz_dB": 2, "G65_2kHz_dB": 3}, "clinical_notes": "教室/會議環境建議搭配 FM 系統或 Remote Mic。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="演講者站得太遠，即使有用麥克風，我聽起來還是很吃力。",
        scenario_id="SC-13",
        problem_id="#75",
        reasoning="Variant 2 of Example 17",
        adjustment={"action_summary": "聚焦遠距講者", "parameters": {"program": "lecture", "directionality_mode": "narrow_front", "noise_reduction_level": 3, "G65_1kHz_dB": 2, "G65_2kHz_dB": 3}, "clinical_notes": "教室/會議環境建議搭配 FM 系統或 Remote Mic。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="去聽講座時，雖然講者有用麥克風說話，但因為距離太遠，聲音聽起來還是很不清晰，讓我感到相當吃力。",
        scenario_id="SC-13",
        problem_id="#75",
        reasoning="Variant 3 of Example 17",
        adjustment={"action_summary": "聚焦遠距講者", "parameters": {"program": "lecture", "directionality_mode": "narrow_front", "noise_reduction_level": 3, "G65_1kHz_dB": 2, "G65_2kHz_dB": 3}, "clinical_notes": "教室/會議環境建議搭配 FM 系統或 Remote Mic。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="戲劇音量忽大忽小",
        scenario_id="SC-14",
        problem_id="#2",
        reasoning="Variant 1 of Example 18",
        adjustment={"action_summary": "抑制突發大聲並平衡動態範圍", "parameters": {"impulse_noise_reduction": "max", "attack_time_ms": 5, "compression_ratio_increase": 0.3, "MPO_change_dB": -3, "transient_noise_reduction": "high"}, "clinical_notes": "針對'嚇一跳' (#2) 需優先處理瞬態噪音，其次才是動態範圍 (#19)。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="看戲時演員講話一下太小聲，一下又大聲到把我嚇一跳。",
        scenario_id="SC-14",
        problem_id="#2",
        reasoning="Variant 2 of Example 18",
        adjustment={"action_summary": "抑制突發大聲並平衡動態範圍", "parameters": {"impulse_noise_reduction": "max", "attack_time_ms": 5, "compression_ratio_increase": 0.3, "MPO_change_dB": -3, "transient_noise_reduction": "high"}, "clinical_notes": "針對'嚇一跳' (#2) 需優先處理瞬態噪音，其次才是動態範圍 (#19)。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="欣賞舞台劇時，演員輕聲細語我完全聽不見，但稍微用力喊叫卻又震耳欲聾，整場聲音落差大到很不舒服。",
        scenario_id="SC-14",
        problem_id="#2",
        reasoning="Variant 3 of Example 18",
        adjustment={"action_summary": "抑制突發大聲並平衡動態範圍", "parameters": {"impulse_noise_reduction": "max", "attack_time_ms": 5, "compression_ratio_increase": 0.3, "MPO_change_dB": -3, "transient_noise_reduction": "high"}, "clinical_notes": "針對'嚇一跳' (#2) 需優先處理瞬態噪音，其次才是動態範圍 (#19)。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="廣播聲音像鐵罐。",
        scenario_id="SC-17",
        problem_id="#36",
        reasoning="Variant 1 of Example 19",
        adjustment={"action_summary": "降低高頻增益以減少尖銳感", "parameters": {"G65_2kHz_dB": -3, "G65_4kHz_dB": -4, "G65_6kHz_dB": -5, "frequency_lowering_corner": "adjust_down", "treble_reduction": "on"}, "clinical_notes": "新用戶適應期常見。2-4 週後可逐步恢復目標增益。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="早上聽新聞人聲好扁，像在鐵罐裡說話，很不順耳。",
        scenario_id="SC-17",
        problem_id="#36",
        reasoning="Variant 2 of Example 19",
        adjustment={"action_summary": "降低高頻增益以減少尖銳感", "parameters": {"G65_2kHz_dB": -3, "G65_4kHz_dB": -4, "G65_6kHz_dB": -5, "frequency_lowering_corner": "adjust_down", "treble_reduction": "on"}, "clinical_notes": "新用戶適應期常見。2-4 週後可逐步恢復目標增益。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="我在聽晨間廣播時，覺得播報員的聲音變得很扁且不自然，感覺像是在鐵罐裡說話，聽久了耳朵很不舒服。",
        scenario_id="SC-17",
        problem_id="#36",
        reasoning="Variant 3 of Example 19",
        adjustment={"action_summary": "降低高頻增益以減少尖銳感", "parameters": {"G65_2kHz_dB": -3, "G65_4kHz_dB": -4, "G65_6kHz_dB": -5, "frequency_lowering_corner": "adjust_down", "treble_reduction": "on"}, "clinical_notes": "新用戶適應期常見。2-4 週後可逐步恢復目標增益。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="黑膠小提琴高音分叉",
        scenario_id="SC-18",
        problem_id="#11",
        reasoning="Variant 1 of Example 20",
        adjustment={"action_summary": "切換音樂模式以減少失真並降低音量", "parameters": {"program": "music", "compression_ratio": 1.0, "feedback_cancellation_strength": 1, "G65_all_channels_dB": -2, "frequency_lowering": "off", "noise_reduction_level": 0}, "clinical_notes": "音樂需要更寬的動態範圍。建議關閉所有自動功能以保留音樂細節。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="在家聽黑膠，小提琴的高音會分叉，比不上現場的效果",
        scenario_id="SC-18",
        problem_id="#11",
        reasoning="Variant 2 of Example 20",
        adjustment={"action_summary": "切換音樂模式以減少失真並降低音量", "parameters": {"program": "music", "compression_ratio": 1.0, "feedback_cancellation_strength": 1, "G65_all_channels_dB": -2, "frequency_lowering": "off", "noise_reduction_level": 0}, "clinical_notes": "音樂需要更寬的動態範圍。建議關閉所有自動功能以保留音樂細節。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="我待在家播放黑膠唱片時，發現小提琴的高音部分聽起來會分叉，音質跟之前在音樂廳現場聽到的感覺落差很大",
        scenario_id="SC-18",
        problem_id="#11",
        reasoning="Variant 3 of Example 20",
        adjustment={"action_summary": "切換音樂模式以減少失真並降低音量", "parameters": {"program": "music", "compression_ratio": 1.0, "feedback_cancellation_strength": 1, "G65_all_channels_dB": -2, "frequency_lowering": "off", "noise_reduction_level": 0}, "clinical_notes": "音樂需要更寬的動態範圍。建議關閉所有自動功能以保留音樂細節。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="胎噪聲蓋過音樂了",
        scenario_id="SC-19",
        problem_id="#28",
        reasoning="Variant 1 of Example 21",
        adjustment={"action_summary": "抑制穩態噪音", "parameters": {"noise_reduction_level": 5, "directionality_mode": "split_adaptive", "G65_low_freq_dB": -5, "transient_noise_reduction": "high"}, "clinical_notes": "適用於交通、工地等持續性噪音。安靜環境機械聲應用 #4。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="開車想聽歌放鬆，但輪胎的噪音一直蓋過音樂細節",
        scenario_id="SC-19",
        problem_id="#28",
        reasoning="Variant 2 of Example 21",
        adjustment={"action_summary": "抑制穩態噪音", "parameters": {"noise_reduction_level": 5, "directionality_mode": "split_adaptive", "G65_low_freq_dB": -5, "transient_noise_reduction": "high"}, "clinical_notes": "適用於交通、工地等持續性噪音。安靜環境機械聲應用 #4。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="每次開車想聽點音樂來放鬆心情，可是輪胎滾動的背景噪音實在太大聲，導致音樂的很多細節都被遮蓋掉了",
        scenario_id="SC-19",
        problem_id="#28",
        reasoning="Variant 3 of Example 21",
        adjustment={"action_summary": "抑制穩態噪音", "parameters": {"noise_reduction_level": 5, "directionality_mode": "split_adaptive", "G65_low_freq_dB": -5, "transient_noise_reduction": "high"}, "clinical_notes": "適用於交通、工地等持續性噪音。安靜環境機械聲應用 #4。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="公車喇叭聲大到嚇人",
        scenario_id="SC-21",
        problem_id="#2",
        reasoning="Variant 1 of Example 22",
        adjustment={"action_summary": "抑制突發脈衝噪音", "parameters": {"impulse_noise_reduction": "max", "MPO_change_dB": -5, "attack_time_ms": 1, "transient_noise_reduction": "max"}, "clinical_notes": "常見於磗盤碰撞、關門聲。需確認 MPO 設定是否過高。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="剛才路上的公車喇叭聲好大，突然響起來害我嚇一大跳",
        scenario_id="SC-21",
        problem_id="#2",
        reasoning="Variant 2 of Example 22",
        adjustment={"action_summary": "抑制突發脈衝噪音", "parameters": {"impulse_noise_reduction": "max", "MPO_change_dB": -5, "attack_time_ms": 1, "transient_noise_reduction": "max"}, "clinical_notes": "常見於磗盤碰撞、關門聲。需確認 MPO 設定是否過高。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="剛才走在馬路旁邊的時候，公車突然大聲按喇叭，那個音量實在太震撼了，嚇得我心臟狂跳好久",
        scenario_id="SC-21",
        problem_id="#2",
        reasoning="Variant 3 of Example 22",
        adjustment={"action_summary": "抑制突發脈衝噪音", "parameters": {"impulse_noise_reduction": "max", "MPO_change_dB": -5, "attack_time_ms": 1, "transient_noise_reduction": "max"}, "clinical_notes": "常見於磗盤碰撞、關門聲。需確認 MPO 設定是否過高。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="火車轟隆聲吵到頭痛",
        scenario_id="SC-23",
        problem_id="#53",
        reasoning="Variant 1 of Example 23",
        adjustment={"action_summary": "最大化舒適度，降低聆聽疲勞", "parameters": {"noise_reduction_level": 5, "G65_all_channels_dB": -2, "comfort_program": "enabled", "own_voice_processing": "on"}, "clinical_notes": "聆聽疲勞可能是過度放大的徵兆。考慮降低整體增益或縮短配戴時間。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="坐長途火車時一直有轟隆聲，吵到我頭真的非常痛",
        scenario_id="SC-23",
        problem_id="#53",
        reasoning="Variant 2 of Example 23",
        adjustment={"action_summary": "最大化舒適度，降低聆聽疲勞", "parameters": {"noise_reduction_level": 5, "G65_all_channels_dB": -2, "comfort_program": "enabled", "own_voice_processing": "on"}, "clinical_notes": "聆聽疲勞可能是過度放大的徵兆。考慮降低整體增益或縮短配戴時間。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="每次搭長途火車，即便只是靜靜坐著，背景那種持續不斷的轟隆聲，還是會吵到讓我頭痛欲裂，非常難受",
        scenario_id="SC-23",
        problem_id="#53",
        reasoning="Variant 3 of Example 23",
        adjustment={"action_summary": "最大化舒適度，降低聆聽疲勞", "parameters": {"noise_reduction_level": 5, "G65_all_channels_dB": -2, "comfort_program": "enabled", "own_voice_processing": "on"}, "clinical_notes": "聆聽疲勞可能是過度放大的徵兆。考慮降低整體增益或縮短配戴時間。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="海邊風切聲蓋過浪聲",
        scenario_id="SC-24",
        problem_id="#76",
        reasoning="Variant 1 of Example 24",
        adjustment={"action_summary": "最大化風噪阻擋並優先電話音訊", "parameters": {"wind_noise_reduction": "max", "G65_low_freq_dB": -4, "microphone_mode": "wind_guard", "noise_reduction_level": 4}, "clinical_notes": "風噪主要影響低頻。若使用開放式耳塞，效果可能有限。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="海邊散步時，助聽器傳來的風聲太吵，把海浪聲都蓋住了。",
        scenario_id="SC-24",
        problem_id="#76",
        reasoning="Variant 2 of Example 24",
        adjustment={"action_summary": "最大化風噪阻擋並優先電話音訊", "parameters": {"wind_noise_reduction": "max", "G65_low_freq_dB": -4, "microphone_mode": "wind_guard", "noise_reduction_level": 4}, "clinical_notes": "風噪主要影響低頻。若使用開放式耳塞，效果可能有限。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="本來想去海邊散步聽海浪聲，但風吹過助聽器產生的呼呼聲實在太響，完全蓋住了海水的聲音，讓我很困擾。",
        scenario_id="SC-24",
        problem_id="#76",
        reasoning="Variant 3 of Example 24",
        adjustment={"action_summary": "最大化風噪阻擋並優先電話音訊", "parameters": {"wind_noise_reduction": "max", "G65_low_freq_dB": -4, "microphone_mode": "wind_guard", "noise_reduction_level": 4}, "clinical_notes": "風噪主要影響低頻。若使用開放式耳塞，效果可能有限。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="教堂講道回音太大",
        scenario_id="SC-05",
        problem_id="#37",
        reasoning="Variant 1 of Example 25",
        adjustment={"action_summary": "降低低頻增益以減少混響遮蔽", "parameters": {"G65_low_freq_dB": -4, "noise_reduction_level": 3, "directionality_mode": "fixed_directional"}, "clinical_notes": "回音環境（Reverberation）應視為 #37 噪音問題處理。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="我在教堂聽講道時回音好重，聲音都疊在一起聽不清楚",
        scenario_id="SC-05",
        problem_id="#37",
        reasoning="Variant 2 of Example 25",
        adjustment={"action_summary": "降低低頻增益以減少混響遮蔽", "parameters": {"G65_low_freq_dB": -4, "noise_reduction_level": 3, "directionality_mode": "fixed_directional"}, "clinical_notes": "回音環境（Reverberation）應視為 #37 噪音問題處理。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="在教堂聽牧師講道的時候，空間的回音實在太強了，導致所有聲音都糊成一團，我很難聽明白內容",
        scenario_id="SC-05",
        problem_id="#37",
        reasoning="Variant 3 of Example 25",
        adjustment={"action_summary": "降低低頻增益以減少混響遮蔽", "parameters": {"G65_low_freq_dB": -4, "noise_reduction_level": 3, "directionality_mode": "fixed_directional"}, "clinical_notes": "回音環境（Reverberation）應視為 #37 噪音問題處理。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="冰箱嗡嗡聲太吵",
        scenario_id="SC-22",
        problem_id="#4",
        reasoning="Variant 1 of Example 26",
        adjustment={"action_summary": "增強擴展 (Expansion) 以抑制微弱環境音", "parameters": {"expansion_threshold_dB": 50, "G50_low_freq_dB": -5}, "clinical_notes": "安靜環境下的微弱持續音應歸類為 #4。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="這裡明明很安靜，但冰箱那種嗡嗡聲卻一直吵個不停。",
        scenario_id="SC-22",
        problem_id="#4",
        reasoning="Variant 2 of Example 26",
        adjustment={"action_summary": "增強擴展 (Expansion) 以抑制微弱環境音", "parameters": {"expansion_threshold_dB": 50, "G50_low_freq_dB": -5}, "clinical_notes": "安靜環境下的微弱持續音應歸類為 #4。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="當我在安靜的室內休息時，冰箱運轉發出的嗡嗡聲變得很明顯，這種低頻的響動一直持續不停，讓我很心煩。",
        scenario_id="SC-22",
        problem_id="#4",
        reasoning="Variant 3 of Example 26",
        adjustment={"action_summary": "增強擴展 (Expansion) 以抑制微弱環境音", "parameters": {"expansion_threshold_dB": 50, "G50_low_freq_dB": -5}, "clinical_notes": "安靜環境下的微弱持續音應歸類為 #4。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="派對人多吵到聽不見",
        scenario_id="SC-07",
        problem_id="#37",
        reasoning="Variant 1 of Example 27",
        adjustment={"action_summary": "派對模式：最大化語音清晰度", "parameters": {"program": "speech_in_loud_noise", "noise_reduction_level": 5, "directionality_mode": "adaptive_spatial", "speech_enhancement": "max"}, "clinical_notes": "SC-07 極端噪音環境需啟用最高等級降噪與空間語音追蹤。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="派對好幾百人在講話，太吵了，完全聽不到朋友說什麼",
        scenario_id="SC-07",
        problem_id="#37",
        reasoning="Variant 2 of Example 27",
        adjustment={"action_summary": "派對模式：最大化語音清晰度", "parameters": {"program": "speech_in_loud_noise", "noise_reduction_level": 5, "directionality_mode": "adaptive_spatial", "speech_enhancement": "max"}, "clinical_notes": "SC-07 極端噪音環境需啟用最高等級降噪與空間語音追蹤。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="參加幾百人的大型派對時，因為周圍的人都在大聲交談，環境非常吵鬧，導致我完全聽不清楚朋友們正在說什麼",
        scenario_id="SC-07",
        problem_id="#37",
        reasoning="Variant 3 of Example 27",
        adjustment={"action_summary": "派對模式：最大化語音清晰度", "parameters": {"program": "speech_in_loud_noise", "noise_reduction_level": 5, "directionality_mode": "adaptive_spatial", "speech_enhancement": "max"}, "clinical_notes": "SC-07 極端噪音環境需啟用最高等級降噪與空間語音追蹤。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="會議室聽不見老闆講話",
        scenario_id="SC-01",
        problem_id="#5",
        reasoning="Variant 1 of Example 28",
        adjustment={"action_summary": "最大化降噪並聚焦前方方向性", "parameters": {"noise_reduction_level": 5, "directionality_mode": "narrow_front", "G65_low_freq_dB": -3, "impulse_noise_reduction": "on", "spatial_noise_management": "off"}, "clinical_notes": "一對一會議 (SC-01) 應聚焦前方，而非開啟全向性會議模式 (SC-06)。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="明明在小房間開會，老闆坐對面我也聽不清楚。",
        scenario_id="SC-01",
        problem_id="#5",
        reasoning="Variant 2 of Example 28",
        adjustment={"action_summary": "最大化降噪並聚焦前方方向性", "parameters": {"noise_reduction_level": 5, "directionality_mode": "narrow_front", "G65_low_freq_dB": -3, "impulse_noise_reduction": "on", "spatial_noise_management": "off"}, "clinical_notes": "一對一會議 (SC-01) 應聚焦前方，而非開啟全向性會議模式 (SC-06)。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="剛才在安靜的小會議室開會，老闆就坐在正對面，這麼近的距離，這台助聽器卻讓我完全聽不到他在說什麼。",
        scenario_id="SC-01",
        problem_id="#5",
        reasoning="Variant 3 of Example 28",
        adjustment={"action_summary": "最大化降噪並聚焦前方方向性", "parameters": {"noise_reduction_level": 5, "directionality_mode": "narrow_front", "G65_low_freq_dB": -3, "impulse_noise_reduction": "on", "spatial_noise_management": "off"}, "clinical_notes": "一對一會議 (SC-01) 應聚焦前方，而非開啟全向性會議模式 (SC-06)。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="音質太爛，不想戴。",
        scenario_id="Global",
        problem_id="#19",
        reasoning="Variant 1 of Example 29",
        adjustment={"action_summary": "緊急舒適模式：降低 MPO 與高音量增益", "parameters": {"MPO_change_dB": -5, "G80_all_channels_dB": -3, "compression_ratio_increase": 0.3, "noise_reduction_level": 5, "attack_time_ms": 5}, "clinical_notes": "符合 AAA 緊急舒適指引。若持續不適，建議重測 UCL。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="助聽器音質很差，戴起來耳朵還會痛，我實在不想再戴了。",
        scenario_id="Global",
        problem_id="#19",
        reasoning="Variant 2 of Example 29",
        adjustment={"action_summary": "緊急舒適模式：降低 MPO 與高音量增益", "parameters": {"MPO_change_dB": -5, "G80_all_channels_dB": -3, "compression_ratio_increase": 0.3, "noise_reduction_level": 5, "attack_time_ms": 5}, "clinical_notes": "符合 AAA 緊急舒適指引。若持續不適，建議重測 UCL。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="這台助聽器的音質表現非常糟糕，聽久了耳朵會感到尖銳刺痛，完全沒有佩戴舒適度，我決定不再戴了。",
        scenario_id="Global",
        problem_id="#19",
        reasoning="Variant 3 of Example 29",
        adjustment={"action_summary": "緊急舒適模式：降低 MPO 與高音量增益", "parameters": {"MPO_change_dB": -5, "G80_all_channels_dB": -3, "compression_ratio_increase": 0.3, "noise_reduction_level": 5, "attack_time_ms": 5}, "clinical_notes": "符合 AAA 緊急舒適指引。若持續不適，建議重測 UCL。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="音質變得很糟糕",
        scenario_id="Global",
        problem_id="#19",
        reasoning="Variant 1 of Example 30",
        adjustment={"action_summary": "緊急舒適模式：降低 MPO 與高音量增益", "parameters": {"MPO_change_dB": -5, "G80_all_channels_dB": -3, "compression_ratio_increase": 0.3, "noise_reduction_level": 5, "attack_time_ms": 5}, "clinical_notes": "符合 AAA 緊急舒適指引。若持續不適，建議重測 UCL。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="這個聲音表現真的太糟了，聽起來一點都不自然。",
        scenario_id="Global",
        problem_id="#19",
        reasoning="Variant 2 of Example 30",
        adjustment={"action_summary": "緊急舒適模式：降低 MPO 與高音量增益", "parameters": {"MPO_change_dB": -5, "G80_all_channels_dB": -3, "compression_ratio_increase": 0.3, "noise_reduction_level": 5, "attack_time_ms": 5}, "clinical_notes": "符合 AAA 緊急舒適指引。若持續不適，建議重測 UCL。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="我覺得這台助聽器的音質非常糟糕，聽到的聲音不僅模糊而且變得很不自然，整體的聆聽感受讓我非常失望。",
        scenario_id="Global",
        problem_id="#19",
        reasoning="Variant 3 of Example 30",
        adjustment={"action_summary": "緊急舒適模式：降低 MPO 與高音量增益", "parameters": {"MPO_change_dB": -5, "G80_all_channels_dB": -3, "compression_ratio_increase": 0.3, "noise_reduction_level": 5, "attack_time_ms": 5}, "clinical_notes": "符合 AAA 緊急舒適指引。若持續不適，建議重測 UCL。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="路邊卡車喇叭聲太嚇人了",
        scenario_id="SC-21",
        problem_id="#2",
        reasoning="Variant 1 of Example 31",
        adjustment={"action_summary": "抑制突發脈衝噪音", "parameters": {"impulse_noise_reduction": "max", "attack_time_ms": 1, "transient_noise_reduction": "max", "MPO_change_dB": -3}, "clinical_notes": "針對突發性嚇人聲響，優先處理 Impulse Noise。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="走在路上被卡車喇叭聲嚇到，音量大到我心臟受不了",
        scenario_id="SC-21",
        problem_id="#2",
        reasoning="Variant 2 of Example 31",
        adjustment={"action_summary": "抑制突發脈衝噪音", "parameters": {"impulse_noise_reduction": "max", "attack_time_ms": 1, "transient_noise_reduction": "max", "MPO_change_dB": -3}, "clinical_notes": "針對突發性嚇人聲響，優先處理 Impulse Noise。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="我剛才在路邊行走，沒想到卡車突然按喇叭，那種尖銳巨大的聲音瞬間讓我嚇到整個人跳起來，心臟都快要停止跳動了",
        scenario_id="SC-21",
        problem_id="#2",
        reasoning="Variant 3 of Example 31",
        adjustment={"action_summary": "抑制突發脈衝噪音", "parameters": {"impulse_noise_reduction": "max", "attack_time_ms": 1, "transient_noise_reduction": "max", "MPO_change_dB": -3}, "clinical_notes": "針對突發性嚇人聲響，優先處理 Impulse Noise。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="太太小聲說話聽不清",
        scenario_id="SC-01",
        problem_id="#5",
        reasoning="Variant 1 of Example 32",
        adjustment={"action_summary": "增強輕柔語音可聽性", "parameters": {"G50_speech_frequencies_dB": 5, "compression_ratio": 2.2, "expansion_threshold_dB": 35}, "clinical_notes": "區分 '聽不到小聲' (#5/#78) 與 '小聲太吵' (#4) 至關重要。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="待在房間很安靜，但我太太說話小聲點我就聽不太到。",
        scenario_id="SC-01",
        problem_id="#5",
        reasoning="Variant 2 of Example 32",
        adjustment={"action_summary": "增強輕柔語音可聽性", "parameters": {"G50_speech_frequencies_dB": 5, "compression_ratio": 2.2, "expansion_threshold_dB": 35}, "clinical_notes": "區分 '聽不到小聲' (#5/#78) 與 '小聲太吵' (#4) 至關重要。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="在家裡安靜的房間，太太如果說話比較細小，我就常因為聽不清楚而需要請她重講一遍。",
        scenario_id="SC-01",
        problem_id="#5",
        reasoning="Variant 3 of Example 32",
        adjustment={"action_summary": "增強輕柔語音可聽性", "parameters": {"G50_speech_frequencies_dB": 5, "compression_ratio": 2.2, "expansion_threshold_dB": 35}, "clinical_notes": "區分 '聽不到小聲' (#5/#78) 與 '小聲太吵' (#4) 至關重要。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="音質太尖，小聲聽不清。",
        scenario_id="SC-02",
        problem_id="#36",
        reasoning="Variant 1 of Example 33",
        adjustment={"action_summary": "平衡舒適度與清晰度：降低大音量高頻增益", "parameters": {"G80_high_freq_dB": -4, "G50_high_freq_dB": 0, "frequency_lowering": "on", "treble_reduction": "moderate"}, "clinical_notes": "舒適度優先 (Rule #36)，但需保留語音線索。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="聲音很尖像金屬聲，但轉小聲在餐廳就聽不到朋友聊天。",
        scenario_id="SC-02",
        problem_id="#36",
        reasoning="Variant 2 of Example 33",
        adjustment={"action_summary": "平衡舒適度與清晰度：降低大音量高頻增益", "parameters": {"G80_high_freq_dB": -4, "G50_high_freq_dB": 0, "frequency_lowering": "on", "treble_reduction": "moderate"}, "clinical_notes": "舒適度優先 (Rule #36)，但需保留語音線索。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="聲音尖得像鐵罐聲，一旦我調小音量，在餐廳聚餐時就完全聽不見朋友說話，感覺音質與清晰度難以平衡。",
        scenario_id="SC-02",
        problem_id="#36",
        reasoning="Variant 3 of Example 33",
        adjustment={"action_summary": "平衡舒適度與清晰度：降低大音量高頻增益", "parameters": {"G80_high_freq_dB": -4, "G50_high_freq_dB": 0, "frequency_lowering": "on", "treble_reduction": "moderate"}, "clinical_notes": "舒適度優先 (Rule #36)，但需保留語音線索。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="聚餐太吵聽不清誰叫我",
        scenario_id="SC-07",
        problem_id="#37",
        reasoning="Variant 1 of Example 34",
        adjustment={"action_summary": "開啟派對模式：360度語音偵測", "parameters": {"program": "speech_in_loud_noise", "directionality_mode": "adaptive_spatial", "speech_enhancement_level": 5, "noise_reduction_level": 4}, "clinical_notes": "多重流動聲源環境 (SC-07) 需啟用空間語音追蹤功能，而非單純的前方聚焦 (SC-02)。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="公司聚餐時人聲鼎沸，我完全聽不出來到底是誰在叫我",
        scenario_id="SC-07",
        problem_id="#37",
        reasoning="Variant 2 of Example 34",
        adjustment={"action_summary": "開啟派對模式：360度語音偵測", "parameters": {"program": "speech_in_loud_noise", "directionality_mode": "adaptive_spatial", "speech_enhancement_level": 5, "noise_reduction_level": 4}, "clinical_notes": "多重流動聲源環境 (SC-07) 需啟用空間語音追蹤功能，而非單純的前方聚焦 (SC-02)。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="在公司聚餐的場合，因為大家都在走動交談，環境非常嘈雜，我完全無法從眾多說話聲中辨識出誰正在叫我",
        scenario_id="SC-07",
        problem_id="#37",
        reasoning="Variant 3 of Example 34",
        adjustment={"action_summary": "開啟派對模式：360度語音偵測", "parameters": {"program": "speech_in_loud_noise", "directionality_mode": "adaptive_spatial", "speech_enhancement_level": 5, "noise_reduction_level": 4}, "clinical_notes": "多重流動聲源環境 (SC-07) 需啟用空間語音追蹤功能，而非單純的前方聚焦 (SC-02)。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="看戲音量不一，耳朵累",
        scenario_id="SC-14",
        problem_id="#19",
        reasoning="Variant 1 of Example 35",
        adjustment={"action_summary": "增加壓縮比以改善動態範圍舒適度", "parameters": {"compression_ratio_increase": 0.5, "MPO_change_dB": -4, "G80_all_channels_dB": -3, "attack_time_ms": 10}, "clinical_notes": "劇院環境 (SC-14) 的動態範圍常導致舒適度問題 (#19)，需透過壓縮處理而非單純降噪。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="去看戲時聲音忽大忽小，聽得我耳朵壓迫感很重",
        scenario_id="SC-14",
        problem_id="#19",
        reasoning="Variant 2 of Example 35",
        adjustment={"action_summary": "增加壓縮比以改善動態範圍舒適度", "parameters": {"compression_ratio_increase": 0.5, "MPO_change_dB": -4, "G80_all_channels_dB": -3, "attack_time_ms": 10}, "clinical_notes": "劇院環境 (SC-14) 的動態範圍常導致舒適度問題 (#19)，需透過壓縮處理而非單純降噪。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="在劇場欣賞表演時，聲音大小起伏劇烈讓我耳朵壓力很大，整場戲聽下來覺得精疲力竭",
        scenario_id="SC-14",
        problem_id="#19",
        reasoning="Variant 3 of Example 35",
        adjustment={"action_summary": "增加壓縮比以改善動態範圍舒適度", "parameters": {"compression_ratio_increase": 0.5, "MPO_change_dB": -4, "G80_all_channels_dB": -3, "attack_time_ms": 10}, "clinical_notes": "劇院環境 (SC-14) 的動態範圍常導致舒適度問題 (#19)，需透過壓縮處理而非單純降噪。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="火車隆隆聲太吵了",
        scenario_id="SC-23",
        problem_id="#28",
        reasoning="Variant 1 of Example 36",
        adjustment={"action_summary": "強效抑制交通噪音", "parameters": {"noise_reduction_level": 5, "transient_noise_reduction": "medium", "G65_low_freq_dB": -6, "speech_enhancement": "off"}, "clinical_notes": "當明確指出低頻噪音源 (如火車隆隆聲) 且無語音需求時，歸類為 #28 並針對該頻譜進行抑制。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="搭火車時低頻噪音很明顯，吵到把所有聲音都蓋住了",
        scenario_id="SC-23",
        problem_id="#28",
        reasoning="Variant 2 of Example 36",
        adjustment={"action_summary": "強效抑制交通噪音", "parameters": {"noise_reduction_level": 5, "transient_noise_reduction": "medium", "G65_low_freq_dB": -6, "speech_enhancement": "off"}, "clinical_notes": "當明確指出低頻噪音源 (如火車隆隆聲) 且無語音需求時，歸類為 #28 並針對該頻譜進行抑制。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="坐火車的時候，底層那種隆隆的震動聲一直響，大聲到蓋過所有說話聲與環境音，讓我覺得非常吵雜",
        scenario_id="SC-23",
        problem_id="#28",
        reasoning="Variant 3 of Example 36",
        adjustment={"action_summary": "強效抑制交通噪音", "parameters": {"noise_reduction_level": 5, "transient_noise_reduction": "medium", "G65_low_freq_dB": -6, "speech_enhancement": "off"}, "clinical_notes": "當明確指出低頻噪音源 (如火車隆隆聲) 且無語音需求時，歸類為 #28 並針對該頻譜進行抑制。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="處長說話太小聲。",
        scenario_id="SC-01",
        problem_id="#5",
        reasoning="Variant 1 of Example 37",
        adjustment={"action_summary": "工作會議模式：聚焦說話者", "parameters": {"program": "program_1", "directionality_mode": "narrow_front", "G50_speech_frequencies_dB": 4, "noise_reduction_level": 2}, "clinical_notes": "一對一工作溝通歸類為 SC-01，以獲得最佳信噪比。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="在辦公室跟處長討論，但他聲音太細，我聽得很累。",
        scenario_id="SC-01",
        problem_id="#5",
        reasoning="Variant 2 of Example 37",
        adjustment={"action_summary": "工作會議模式：聚焦說話者", "parameters": {"program": "program_1", "directionality_mode": "narrow_front", "G50_speech_frequencies_dB": 4, "noise_reduction_level": 2}, "clinical_notes": "一對一工作溝通歸類為 SC-01，以獲得最佳信噪比。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="剛剛在安靜的辦公室跟處長討論專案，雖然完全沒雜音，但他音量實在太小，我即使很努力聽還是非常吃力。",
        scenario_id="SC-01",
        problem_id="#5",
        reasoning="Variant 3 of Example 37",
        adjustment={"action_summary": "工作會議模式：聚焦說話者", "parameters": {"program": "program_1", "directionality_mode": "narrow_front", "G50_speech_frequencies_dB": 4, "noise_reduction_level": 2}, "clinical_notes": "一對一工作溝通歸類為 SC-01，以獲得最佳信噪比。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="說話聲悶悶的不清楚",
        scenario_id="SC-01",
        problem_id="#36",
        reasoning="Variant 1 of Example 38",
        adjustment={"action_summary": "提升高頻增益以改善語音清晰度", "parameters": {"G65_2kHz_dB": 2, "G65_4kHz_dB": 3, "G65_6kHz_dB": 4, "vent_check": "recommend"}, "clinical_notes": "「悶悶的」通常對應高頻增益不足。需確認 REM (Real Ear Measurement) 是否達標。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="戴上助聽器後，聽人講話總覺得聲音糊糊的，非常不清晰。",
        scenario_id="SC-01",
        problem_id="#36",
        reasoning="Variant 2 of Example 38",
        adjustment={"action_summary": "提升高頻增益以改善語音清晰度", "parameters": {"G65_2kHz_dB": 2, "G65_4kHz_dB": 3, "G65_6kHz_dB": 4, "vent_check": "recommend"}, "clinical_notes": "「悶悶的」通常對應高頻增益不足。需確認 REM (Real Ear Measurement) 是否達標。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="每次戴著助聽器跟人溝通時，對方的聲音聽起來就像被東西遮蓋住一樣，顯得非常沉悶且完全聽不清楚。",
        scenario_id="SC-01",
        problem_id="#36",
        reasoning="Variant 3 of Example 38",
        adjustment={"action_summary": "提升高頻增益以改善語音清晰度", "parameters": {"G65_2kHz_dB": 2, "G65_4kHz_dB": 3, "G65_6kHz_dB": 4, "vent_check": "recommend"}, "clinical_notes": "「悶悶的」通常對應高頻增益不足。需確認 REM (Real Ear Measurement) 是否達標。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="說話有空洞回音感",
        scenario_id="SC-01",
        problem_id="#20",
        reasoning="Variant 1 of Example 39",
        adjustment={"action_summary": "降低低頻增益以減輕堵耳效應", "parameters": {"G65_250Hz_dB": -5, "G65_500Hz_dB": -4, "G65_1kHz_dB": -2, "occlusion_management": "on"}, "clinical_notes": "堵耳效應 (Occlusion) 最佳解法是增大通氣孔。軟體補償僅為暫時措施。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="每次我一開口講話，聲音就像悶在罐子裡一樣，真的很不習慣",
        scenario_id="SC-01",
        problem_id="#20",
        reasoning="Variant 2 of Example 39",
        adjustment={"action_summary": "降低低頻增益以減輕堵耳效應", "parameters": {"G65_250Hz_dB": -5, "G65_500Hz_dB": -4, "G65_1kHz_dB": -2, "occlusion_management": "on"}, "clinical_notes": "堵耳效應 (Occlusion) 最佳解法是增大通氣孔。軟體補償僅為暫時措施。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="只要我一開口講話，聲音聽起來就很空洞，彷彿整個人躲在木桶裡面發聲，這種不自然的共鳴感讓我感到非常困擾且不舒服",
        scenario_id="SC-01",
        problem_id="#20",
        reasoning="Variant 3 of Example 39",
        adjustment={"action_summary": "降低低頻增益以減輕堵耳效應", "parameters": {"G65_250Hz_dB": -5, "G65_500Hz_dB": -4, "G65_1kHz_dB": -2, "occlusion_management": "on"}, "clinical_notes": "堵耳效應 (Occlusion) 最佳解法是增大通氣孔。軟體補償僅為暫時措施。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="音樂沒低音且太薄",
        scenario_id="SC-18",
        problem_id="#11",
        reasoning="Variant 1 of Example 40",
        adjustment={"action_summary": "提升低頻增益以恢復音樂厚度", "parameters": {"program": "music", "G65_250Hz_dB": 3, "G65_500Hz_dB": 2, "G65_1kHz_dB": 1, "compression_ratio": 1.2}, "clinical_notes": "「薄薄的」與「尖銳」不同：前者缺低頻，後者高頻過多。增加低頻時注意語音遮蔽風險。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="聽歌的時候覺得聲音變得很單薄，原本好聽的低音都不見了",
        scenario_id="SC-18",
        problem_id="#11",
        reasoning="Variant 2 of Example 40",
        adjustment={"action_summary": "提升低頻增益以恢復音樂厚度", "parameters": {"program": "music", "G65_250Hz_dB": 3, "G65_500Hz_dB": 2, "G65_1kHz_dB": 1, "compression_ratio": 1.2}, "clinical_notes": "「薄薄的」與「尖銳」不同：前者缺低頻，後者高頻過多。增加低頻時注意語音遮蔽風險。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="我在聽音樂時發現音質變得很扁平，完全沒有渾厚的感覺，低頻的震動聲似乎都被濾掉了，聽起來很不習慣",
        scenario_id="SC-18",
        problem_id="#11",
        reasoning="Variant 3 of Example 40",
        adjustment={"action_summary": "提升低頻增益以恢復音樂厚度", "parameters": {"program": "music", "G65_250Hz_dB": 3, "G65_500Hz_dB": 2, "G65_1kHz_dB": 1, "compression_ratio": 1.2}, "clinical_notes": "「薄薄的」與「尖銳」不同：前者缺低頻，後者高頻過多。增加低頻時注意語音遮蔽風險。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="聲音大就會破音",
        scenario_id="SC-20",
        problem_id="#11",
        reasoning="Variant 1 of Example 41",
        adjustment={"action_summary": "提高 MPO 並改用壓縮限幅以消除失真", "parameters": {"MPO_change_dB": 3, "G80_all_channels_dB": -2, "compression_ratio_increase": 0.3, "output_limiting": "compression"}, "clinical_notes": "失真通常由 MPO 過低或峰值削切引起。提高 MPO 前須確認未超過 UCL。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="遇到大聲說話或拍手，助聽器聽起來就像喇叭壞掉",
        scenario_id="SC-20",
        problem_id="#11",
        reasoning="Variant 2 of Example 41",
        adjustment={"action_summary": "提高 MPO 並改用壓縮限幅以消除失真", "parameters": {"MPO_change_dB": 3, "G80_all_channels_dB": -2, "compression_ratio_increase": 0.3, "output_limiting": "compression"}, "clinical_notes": "失真通常由 MPO 過低或峰值削切引起。提高 MPO 前須確認未超過 UCL。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="每當我遇到大聲講話或是有人在拍手的時候，助聽器的聲音就會變得很奇怪，感覺音質失真且有明顯的碎裂聲",
        scenario_id="SC-20",
        problem_id="#11",
        reasoning="Variant 3 of Example 41",
        adjustment={"action_summary": "提高 MPO 並改用壓縮限幅以消除失真", "parameters": {"MPO_change_dB": 3, "G80_all_channels_dB": -2, "compression_ratio_increase": 0.3, "output_limiting": "compression"}, "clinical_notes": "失真通常由 MPO 過低或峰值削切引起。提高 MPO 前須確認未超過 UCL。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="火車引擎聲太吵了",
        scenario_id="SC-23",
        problem_id="#37",
        reasoning="Variant 1 of Example 42",
        adjustment={"action_summary": "交通噪音中的語音增強", "parameters": {"noise_reduction_level": 5, "speech_enhancement": "on", "G65_low_freq_dB": -4}, "clinical_notes": "有語音需求時優先選 #37 而非 #28。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="火車引擎聲真的好大，朋友講什麼我全都聽不清楚",
        scenario_id="SC-23",
        problem_id="#37",
        reasoning="Variant 2 of Example 42",
        adjustment={"action_summary": "交通噪音中的語音增強", "parameters": {"noise_reduction_level": 5, "speech_enhancement": "on", "G65_low_freq_dB": -4}, "clinical_notes": "有語音需求時優先選 #37 而非 #28。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="搭火車時引擎聲真的吵死人，完全蓋住旁邊朋友說話的聲音，背景噪音大到讓我根本沒辦法跟人好好聊天。",
        scenario_id="SC-23",
        problem_id="#37",
        reasoning="Variant 3 of Example 42",
        adjustment={"action_summary": "交通噪音中的語音增強", "parameters": {"noise_reduction_level": 5, "speech_enhancement": "on", "G65_low_freq_dB": -4}, "clinical_notes": "有語音需求時優先選 #37 而非 #28。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="火車引擎聲太吵了",
        scenario_id="SC-23",
        problem_id="#28",
        reasoning="Variant 1 of Example 43",
        adjustment={"action_summary": "抑制交通工具穩態噪音", "parameters": {"noise_reduction_level": 5, "G65_low_freq_dB": -6}, "clinical_notes": "無語音需求且無疲勞描述時選 #28。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="火車引擎的運轉聲好大，坐久了耳朵變得很不舒服。",
        scenario_id="SC-23",
        problem_id="#28",
        reasoning="Variant 2 of Example 43",
        adjustment={"action_summary": "抑制交通工具穩態噪音", "parameters": {"noise_reduction_level": 5, "G65_low_freq_dB": -6}, "clinical_notes": "無語音需求且無疲勞描述時選 #28。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="坐在火車上一直聽到巨大的引擎聲，時間久了耳朵會覺得非常吵雜且刺耳，讓我感到非常地不適。",
        scenario_id="SC-23",
        problem_id="#28",
        reasoning="Variant 3 of Example 43",
        adjustment={"action_summary": "抑制交通工具穩態噪音", "parameters": {"noise_reduction_level": 5, "G65_low_freq_dB": -6}, "clinical_notes": "無語音需求且無疲勞描述時選 #28。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="講話聲悶悶的不清脆",
        scenario_id="SC-01",
        problem_id="#36",
        reasoning="Variant 1 of Example 44",
        adjustment={"action_summary": "提升高頻增益改善音質悶糊感", "parameters": {"G65_2kHz_dB": 3, "G65_4kHz_dB": 3}, "clinical_notes": "「悶/糊」是音質問題 (#36)，非音量問題 (#5)。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="聽人講話都覺得糊糊的，好像隔著東西，聲音很不清晰。",
        scenario_id="SC-01",
        problem_id="#36",
        reasoning="Variant 2 of Example 44",
        adjustment={"action_summary": "提升高頻增益改善音質悶糊感", "parameters": {"G65_2kHz_dB": 3, "G65_4kHz_dB": 3}, "clinical_notes": "「悶/糊」是音質問題 (#36)，非音量問題 (#5)。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="每次跟人聊天，聲音聽起來都很沉悶且模糊，好像隔著一層東西，完全感受不到聲音該有的那種清脆感。",
        scenario_id="SC-01",
        problem_id="#36",
        reasoning="Variant 3 of Example 44",
        adjustment={"action_summary": "提升高頻增益改善音質悶糊感", "parameters": {"G65_2kHz_dB": 3, "G65_4kHz_dB": 3}, "clinical_notes": "「悶/糊」是音質問題 (#36)，非音量問題 (#5)。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="老婆說話太小聲聽不到。",
        scenario_id="SC-01",
        problem_id="#5",
        reasoning="Variant 1 of Example 45",
        adjustment={"action_summary": "提升低音量增益以增強可聽度", "parameters": {"G50_all_channels_dB": 4}, "clinical_notes": "「小聲/聽不到」是能力問題 (#5)，非音質問題 (#36)。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="我老婆在我面前講話很小聲，我聽得很累，都要用猜的才行。",
        scenario_id="SC-01",
        problem_id="#5",
        reasoning="Variant 2 of Example 45",
        adjustment={"action_summary": "提升低音量增益以增強可聽度", "parameters": {"G50_all_channels_dB": 4}, "clinical_notes": "「小聲/聽不到」是能力問題 (#5)，非音質問題 (#36)。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="太太明明就站在我對面而已，可是說話聲音卻很微弱，我需要非常專心去聽，甚至還要猜測內容，真的聽得很吃力。",
        scenario_id="SC-01",
        problem_id="#5",
        reasoning="Variant 3 of Example 45",
        adjustment={"action_summary": "提升低音量增益以增強可聽度", "parameters": {"G50_all_channels_dB": 4}, "clinical_notes": "「小聲/聽不到」是能力問題 (#5)，非音質問題 (#36)。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="熱炒店吵到聽不見",
        scenario_id="SC-02",
        problem_id="#37",
        reasoning="Variant 1 of Example 46",
        adjustment={"action_summary": "聚焦前方說話者", "parameters": {"directionality_mode": "adaptive_narrow", "noise_reduction_level": 5}, "clinical_notes": "對向坐姿明確時選 SC-02。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="這裡環境太吵，朋友坐對面我也聽不到他在講什麼",
        scenario_id="SC-02",
        problem_id="#37",
        reasoning="Variant 2 of Example 46",
        adjustment={"action_summary": "聚焦前方說話者", "parameters": {"directionality_mode": "adaptive_narrow", "noise_reduction_level": 5}, "clinical_notes": "對向坐姿明確時選 SC-02。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="在熱炒店這種環境下，周遭吵鬧聲完全蓋過了人聲，害我連坐在對面的朋友在說什麼都聽得非常吃力",
        scenario_id="SC-02",
        problem_id="#37",
        reasoning="Variant 3 of Example 46",
        adjustment={"action_summary": "聚焦前方說話者", "parameters": {"directionality_mode": "adaptive_narrow", "noise_reduction_level": 5}, "clinical_notes": "對向坐姿明確時選 SC-02。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="聚餐太吵聽不清。",
        scenario_id="SC-07",
        problem_id="#37",
        reasoning="Variant 1 of Example 47",
        adjustment={"action_summary": "啟用全方位語音偵測", "parameters": {"directionality_mode": "adaptive_spatial", "noise_reduction_level": 4}, "clinical_notes": "動態多人環境選 SC-07。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="這裡人多又吵，大家都在說話，我分不清到底是誰在講話。",
        scenario_id="SC-07",
        problem_id="#37",
        reasoning="Variant 2 of Example 47",
        adjustment={"action_summary": "啟用全方位語音偵測", "parameters": {"directionality_mode": "adaptive_spatial", "noise_reduction_level": 4}, "clinical_notes": "動態多人環境選 SC-07。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="聚餐現場人多且走來走去，環境噪音很大，加上大家都在聊天，我完全沒辦法辨識到底是誰在說話。",
        scenario_id="SC-07",
        problem_id="#37",
        reasoning="Variant 3 of Example 47",
        adjustment={"action_summary": "啟用全方位語音偵測", "parameters": {"directionality_mode": "adaptive_spatial", "noise_reduction_level": 4}, "clinical_notes": "動態多人環境選 SC-07。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="大提琴聲分岔且破裂",
        scenario_id="SC-18",
        problem_id="#11",
        reasoning="Variant 1 of Example 48",
        adjustment={"action_summary": "減少音樂失真", "parameters": {"compression_ratio": 1.0}, "clinical_notes": "音質異變選 #11。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="我聽交響樂時，大提琴的聲音聽起來很粗，感覺都裂開了。",
        scenario_id="SC-18",
        problem_id="#11",
        reasoning="Variant 2 of Example 48",
        adjustment={"action_summary": "減少音樂失真", "parameters": {"compression_ratio": 1.0}, "clinical_notes": "音質異變選 #11。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="每當我在欣賞交響樂時，大提琴的音色聽起來就變得很粗糙，感覺聲音完全分岔裂開，非常不自然。",
        scenario_id="SC-18",
        problem_id="#11",
        reasoning="Variant 3 of Example 48",
        adjustment={"action_summary": "減少音樂失真", "parameters": {"compression_ratio": 1.0}, "clinical_notes": "音質異變選 #11。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="音樂太響，耳朵壓力很大。",
        scenario_id="SC-18",
        problem_id="#19",
        reasoning="Variant 1 of Example 49",
        adjustment={"action_summary": "降低音樂整體音量", "parameters": {"MPO_change_dB": -3, "G80_all_channels_dB": -4}, "clinical_notes": "音量不適選 #19。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="音樂開得好大聲，音量震得我耳朵很不舒服，壓力很大。",
        scenario_id="SC-18",
        problem_id="#19",
        reasoning="Variant 2 of Example 49",
        adjustment={"action_summary": "降低音樂整體音量", "parameters": {"MPO_change_dB": -3, "G80_all_channels_dB": -4}, "clinical_notes": "音量不適選 #19。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="剛才播放音樂的聲音實在太大了，那種強烈的音量衝擊讓我的耳朵感到非常有壓力，大聲到讓我感到非常不舒服。",
        scenario_id="SC-18",
        problem_id="#19",
        reasoning="Variant 3 of Example 49",
        adjustment={"action_summary": "降低音樂整體音量", "parameters": {"MPO_change_dB": -3, "G80_all_channels_dB": -4}, "clinical_notes": "音量不適選 #19。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="交響樂高音悶悶的",
        scenario_id="SC-18",
        problem_id="#36",
        reasoning="Variant 1 of Example 50",
        adjustment={"action_summary": "專屬音樂模式並提升高頻", "parameters": {"program": "music", "G65_4kHz_dB": 3, "G65_6kHz_dB": 3}, "clinical_notes": "室內音樂聆聽優先選 SC-18。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="用音響聽古典樂的高音很不清脆，感覺像被遮住了。",
        scenario_id="SC-18",
        problem_id="#36",
        reasoning="Variant 2 of Example 50",
        adjustment={"action_summary": "專屬音樂模式並提升高頻", "parameters": {"program": "music", "G65_4kHz_dB": 3, "G65_6kHz_dB": 3}, "clinical_notes": "室內音樂聆聽優先選 SC-18。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="在家裡客廳用音響播放交響樂的時候，高頻的段落聽起來很不通透，好像隔著布一樣悶悶的。",
        scenario_id="SC-18",
        problem_id="#36",
        reasoning="Variant 3 of Example 50",
        adjustment={"action_summary": "專屬音樂模式並提升高頻", "parameters": {"program": "music", "G65_4kHz_dB": 3, "G65_6kHz_dB": 3}, "clinical_notes": "室內音樂聆聽優先選 SC-18。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="音樂祭太震聽不到",
        scenario_id="SC-15",
        problem_id="#19",
        reasoning="Variant 1 of Example 51",
        adjustment={"action_summary": "現場演出降低 MPO 保護聽力", "parameters": {"MPO_change_dB": -5, "G80_all_channels_dB": -4}, "clinical_notes": "現場高音壓環境選 SC-15。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="音樂祭喇叭震到心臟不適，旁人講話也完全聽不清",
        scenario_id="SC-15",
        problem_id="#19",
        reasoning="Variant 2 of Example 51",
        adjustment={"action_summary": "現場演出降低 MPO 保護聽力", "parameters": {"MPO_change_dB": -5, "G80_all_channels_dB": -4}, "clinical_notes": "現場高音壓環境選 SC-15。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="參加戶外音樂祭時，音響的低音震動讓我感到胸口很不舒服，而且現場太吵，旁邊朋友說的話我一個字都沒聽到",
        scenario_id="SC-15",
        problem_id="#19",
        reasoning="Variant 3 of Example 51",
        adjustment={"action_summary": "現場演出降低 MPO 保護聽力", "parameters": {"MPO_change_dB": -5, "G80_all_channels_dB": -4}, "clinical_notes": "現場高音壓環境選 SC-15。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="客運引擎聲吵到睡不著",
        scenario_id="SC-23",
        problem_id="#53",
        reasoning="Variant 1 of Example 52",
        adjustment={"action_summary": "降低低頻噪音以減少旅行疲勞", "parameters": {"comfort_program": "enabled", "G65_low_freq_dB": -3}, "clinical_notes": "長時間交通引起的疲勞煩躁感選 #53，並用 SC-23 定位。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="搭客運時引擎震動的嗡嗡聲很吵，害我沒辦法好好睡覺",
        scenario_id="SC-23",
        problem_id="#53",
        reasoning="Variant 2 of Example 52",
        adjustment={"action_summary": "降低低頻噪音以減少旅行疲勞", "parameters": {"comfort_program": "enabled", "G65_low_freq_dB": -3}, "clinical_notes": "長時間交通引起的疲勞煩躁感選 #53，並用 SC-23 定位。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="搭客運回老家的時候，車內引擎震動的嗡嗡聲一直傳來，吵得我心情煩躁，在車上根本沒辦法好好睡覺",
        scenario_id="SC-23",
        problem_id="#53",
        reasoning="Variant 3 of Example 52",
        adjustment={"action_summary": "降低低頻噪音以減少旅行疲勞", "parameters": {"comfort_program": "enabled", "G65_low_freq_dB": -3}, "clinical_notes": "長時間交通引起的疲勞煩躁感選 #53，並用 SC-23 定位。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="捷運上班吵到心情差",
        scenario_id="SC-23",
        problem_id="#28",
        reasoning="Variant 1 of Example 53",
        adjustment={"action_summary": "強效抑制交通低頻噪音", "parameters": {"noise_reduction_level": 5, "G65_low_freq_dB": -6, "speech_enhancement": "off"}, "clinical_notes": "純粹噪音過大 (心情差/很吵) 選 #28。若伴隨疲勞感、頭痛則選 #53。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="每次坐捷運去上班，車廂的噪音都好大，吵得我心煩氣躁",
        scenario_id="SC-23",
        problem_id="#28",
        reasoning="Variant 2 of Example 53",
        adjustment={"action_summary": "強效抑制交通低頻噪音", "parameters": {"noise_reduction_level": 5, "G65_low_freq_dB": -6, "speech_enhancement": "off"}, "clinical_notes": "純粹噪音過大 (心情差/很吵) 選 #28。若伴隨疲勞感、頭痛則選 #53。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="早上搭捷運通勤時，車廂行駛的巨大聲響在耳邊迴盪，助聽器收到的噪音讓我心情變得很糟，壓力好大",
        scenario_id="SC-23",
        problem_id="#28",
        reasoning="Variant 3 of Example 53",
        adjustment={"action_summary": "強效抑制交通低頻噪音", "parameters": {"noise_reduction_level": 5, "G65_low_freq_dB": -6, "speech_enhancement": "off"}, "clinical_notes": "純粹噪音過大 (心情差/很吵) 選 #28。若伴隨疲勞感、頭痛則選 #53。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="高鐵低頻聲吵到頭好重",
        scenario_id="SC-23",
        problem_id="#53",
        reasoning="Variant 1 of Example 54",
        adjustment={"action_summary": "啟用舒適程式降低認知疲勞", "parameters": {"comfort_program": "enabled", "G65_all_channels_dB": -2, "noise_reduction_level": 4}, "clinical_notes": "長時間暴露後出現頭痛/腦疲勞選 #53，重點在降低認知負荷。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="高鐵低鳴聲連續吵了三小時，下車後我覺得頭脹又疲倦",
        scenario_id="SC-23",
        problem_id="#53",
        reasoning="Variant 2 of Example 54",
        adjustment={"action_summary": "啟用舒適程式降低認知疲勞", "parameters": {"comfort_program": "enabled", "G65_all_channels_dB": -2, "noise_reduction_level": 4}, "clinical_notes": "長時間暴露後出現頭痛/腦疲勞選 #53，重點在降低認知負荷。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="去開會搭長途高鐵回來，車上持續的低頻噪音讓我壓力很大，到家後覺得頭部發脹且精神非常疲倦",
        scenario_id="SC-23",
        problem_id="#53",
        reasoning="Variant 3 of Example 54",
        adjustment={"action_summary": "啟用舒適程式降低認知疲勞", "parameters": {"comfort_program": "enabled", "G65_all_channels_dB": -2, "noise_reduction_level": 4}, "clinical_notes": "長時間暴露後出現頭痛/腦疲勞選 #53，重點在降低認知負荷。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="哥哥說話悶悶的",
        scenario_id="SC-01",
        problem_id="#36",
        reasoning="Variant 1 of Example 55",
        adjustment={"action_summary": "提升高頻增益改善音質沈悶感", "parameters": {"G65_2kHz_dB": 2, "G65_4kHz_dB": 3, "G65_6kHz_dB": 3}, "clinical_notes": "能聽到但質地不對 (#36) 需提升高頻；完全聽不到才是 #5。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="跟哥哥說話聲音悶悶的，好像隔著東西，聽起來不夠清脆。",
        scenario_id="SC-01",
        problem_id="#36",
        reasoning="Variant 2 of Example 55",
        adjustment={"action_summary": "提升高頻增益改善音質沈悶感", "parameters": {"G65_2kHz_dB": 2, "G65_4kHz_dB": 3, "G65_6kHz_dB": 3}, "clinical_notes": "能聽到但質地不對 (#36) 需提升高頻；完全聽不到才是 #5。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="跟我哥哥聊天時，雖然聽得到聲音，但聽起來總覺得隔了一層紙，少了點清脆感，感覺非常沉悶。",
        scenario_id="SC-01",
        problem_id="#36",
        reasoning="Variant 3 of Example 55",
        adjustment={"action_summary": "提升高頻增益改善音質沈悶感", "parameters": {"G65_2kHz_dB": 2, "G65_4kHz_dB": 3, "G65_6kHz_dB": 3}, "clinical_notes": "能聽到但質地不對 (#36) 需提升高頻；完全聽不到才是 #5。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="先生在家說話聽不清楚",
        scenario_id="SC-01",
        problem_id="#5",
        reasoning="Variant 1 of Example 56",
        adjustment={"action_summary": "增強輕柔語音可聽性", "parameters": {"G50_speech_frequencies_dB": 5, "compression_ratio": 2.2, "expansion_threshold_dB": 35}, "clinical_notes": "聽不到才是 #5；聽得到但音質差才是 #36，兩者不可混淆。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="在家很安靜時，老公說話我也常聽不清楚，得請他多講幾次",
        scenario_id="SC-01",
        problem_id="#5",
        reasoning="Variant 2 of Example 56",
        adjustment={"action_summary": "增強輕柔語音可聽性", "parameters": {"G50_speech_frequencies_dB": 5, "compression_ratio": 2.2, "expansion_threshold_dB": 35}, "clinical_notes": "聽不到才是 #5；聽得到但音質差才是 #36，兩者不可混淆。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="在家裡這麼安靜的環境下，我先生因為講話聲音比較小，我還是沒辦法聽清楚，總是要請他再重複一遍剛剛說的內容",
        scenario_id="SC-01",
        problem_id="#5",
        reasoning="Variant 3 of Example 56",
        adjustment={"action_summary": "增強輕柔語音可聽性", "parameters": {"G50_speech_frequencies_dB": 5, "compression_ratio": 2.2, "expansion_threshold_dB": 35}, "clinical_notes": "聽不到才是 #5；聽得到但音質差才是 #36，兩者不可混淆。"}
    ).with_inputs("user_input"),

]
