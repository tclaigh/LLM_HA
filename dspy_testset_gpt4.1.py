# -*- coding: utf-8 -*-
"""
DSPy 測試集 (Copilot GPT-4.1)

此測試集包含 111 個範例，
由 dspy_trainset 的語言變體擴充，並參考知識庫臨床規範生成 reasoning。
"""

import dspy

testset = [
    dspy.Example(
        user_input="吵雜刺耳，難聽清",
        scenario_id="SC-02",
        problem_id="#37",
        reasoning="依 NAL-NL2 以語音清晰度為優先；噪音環境需降低低頻以減少上行遮蔽，並搭配方向性與降噪。",
        adjustment={"action_summary": "最大化降噪並聚焦前方方向性", "parameters": {"noise_reduction_level": 5, "directionality_mode": "adaptive_narrow", "G65_low_freq_dB": -3, "impulse_noise_reduction": "on"}, "clinical_notes": "餐廳環境建議使用窄波束方向性。可考慮遠端麥克風配件。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="餐廳吵死人，我聽不到朋友說話，盤子聲也很尖銳。",
        scenario_id="SC-02",
        problem_id="#37",
        reasoning="依 NAL-NL2 以語音清晰度為優先；噪音環境需降低低頻以減少上行遮蔽，並搭配方向性與降噪。",
        adjustment={"action_summary": "最大化降噪並聚焦前方方向性", "parameters": {"noise_reduction_level": 5, "directionality_mode": "adaptive_narrow", "G65_low_freq_dB": -3, "impulse_noise_reduction": "on"}, "clinical_notes": "餐廳環境建議使用窄波束方向性。可考慮遠端麥克風配件。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="身處這間餐廳，周遭環境噪音極大，導致我難以辨識朋友所言，連同背景傳來的碗盤碰撞聲都顯得格外刺耳。",
        scenario_id="SC-02",
        problem_id="#37",
        reasoning="依 NAL-NL2 以語音清晰度為優先；噪音環境需降低低頻以減少上行遮蔽，並搭配方向性與降噪。",
        adjustment={"action_summary": "最大化降噪並聚焦前方方向性", "parameters": {"noise_reduction_level": 5, "directionality_mode": "adaptive_narrow", "G65_low_freq_dB": -3, "impulse_noise_reduction": "on"}, "clinical_notes": "餐廳環境建議使用窄波束方向性。可考慮遠端麥克風配件。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="引擎吵雜，聽不清老婆。",
        scenario_id="SC-03",
        problem_id="#51",
        reasoning="以語音清晰度為主並降低低頻噪音遮蔽；需擴展拾音範圍以涵蓋後方語音。",
        adjustment={"action_summary": "降低引擎噪音，擴展拾音範圍以接收後方語音", "parameters": {"directionality_mode": "omnidirectional", "G65_low_freq_dB": -5, "noise_reduction_level": 3, "speech_enhancement": "on", "rear_focus": "enabled"}, "clinical_notes": "車內環境特殊，需平衡引擎噪音與後座語音。可考慮專用 Car Program。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="開車時引擎聲很吵，後座老婆講什麼我根本聽不清。",
        scenario_id="SC-03",
        problem_id="#51",
        reasoning="以語音清晰度為主並降低低頻噪音遮蔽；需擴展拾音範圍以涵蓋後方語音。",
        adjustment={"action_summary": "降低引擎噪音，擴展拾音範圍以接收後方語音", "parameters": {"directionality_mode": "omnidirectional", "G65_low_freq_dB": -5, "noise_reduction_level": 3, "speech_enhancement": "on", "rear_focus": "enabled"}, "clinical_notes": "車內環境特殊，需平衡引擎噪音與後座語音。可考慮專用 Car Program。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="當我正在開車行駛時，引擎的噪音非常大聲，導致我完全聽不到坐在後座的太太對我說了些什麼。",
        scenario_id="SC-03",
        problem_id="#51",
        reasoning="以語音清晰度為主並降低低頻噪音遮蔽；需擴展拾音範圍以涵蓋後方語音。",
        adjustment={"action_summary": "降低引擎噪音，擴展拾音範圍以接收後方語音", "parameters": {"directionality_mode": "omnidirectional", "G65_low_freq_dB": -5, "noise_reduction_level": 3, "speech_enhancement": "on", "rear_focus": "enabled"}, "clinical_notes": "車內環境特殊，需平衡引擎噪音與後座語音。可考慮專用 Car Program。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="風聲刺耳，通話困難。",
        scenario_id="SC-11",
        problem_id="#76",
        reasoning="風噪多為低頻；採低頻抑制與風噪阻擋，以提高語音可聽度。",
        adjustment={"action_summary": "最大化風噪阻擋並優先電話音訊", "parameters": {"wind_noise_reduction": "max", "G65_low_freq_dB": -4, "microphone_mode": "wind_guard", "noise_reduction_level": 4}, "clinical_notes": "風噪主要影響低頻。若使用開放式耳塞，效果可能有限。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="我在外面走路講電話，風聲吵得頭很痛，根本聽不到對方。",
        scenario_id="SC-11",
        problem_id="#76",
        reasoning="風噪多為低頻；採低頻抑制與風噪阻擋，以提高語音可聽度。",
        adjustment={"action_summary": "最大化風噪阻擋並優先電話音訊", "parameters": {"wind_noise_reduction": "max", "G65_low_freq_dB": -4, "microphone_mode": "wind_guard", "noise_reduction_level": 4}, "clinical_notes": "風噪主要影響低頻。若使用開放式耳塞，效果可能有限。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="當我在戶外走路講電話時，風聲極其巨大且刺耳，不僅讓我頭痛不已，還完全蓋過對方聲音，導致我聽不清電話內容。",
        scenario_id="SC-11",
        problem_id="#76",
        reasoning="風噪多為低頻；採低頻抑制與風噪阻擋，以提高語音可聽度。",
        adjustment={"action_summary": "最大化風噪阻擋並優先電話音訊", "parameters": {"wind_noise_reduction": "max", "G65_low_freq_dB": -4, "microphone_mode": "wind_guard", "noise_reduction_level": 4}, "clinical_notes": "風噪主要影響低頻。若使用開放式耳塞，效果可能有限。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="演唱會又破又吵。",
        scenario_id="SC-15",
        problem_id="#11",
        reasoning="依 MPO 標準避免削波失真，保留頭房；音樂情境採線性或低壓縮以維持自然動態。 演唱會屬高動態音樂情境。",
        adjustment={"action_summary": "切換音樂模式以減少失真並降低音量", "parameters": {"program": "music", "compression_ratio": 1.0, "feedback_cancellation_strength": 1, "G65_all_channels_dB": -2, "frequency_lowering": "off", "noise_reduction_level": 0}, "clinical_notes": "音樂需要更寬的動態範圍。建議關閉所有自動功能以保留音樂細節。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="演唱會聲音破破爛爛的，又大聲到耳朵受不了。",
        scenario_id="SC-15",
        problem_id="#11",
        reasoning="依 MPO 標準避免削波失真，保留頭房；音樂情境採線性或低壓縮以維持自然動態。 演唱會屬高動態音樂情境。",
        adjustment={"action_summary": "切換音樂模式以減少失真並降低音量", "parameters": {"program": "music", "compression_ratio": 1.0, "feedback_cancellation_strength": 1, "G65_all_channels_dB": -2, "frequency_lowering": "off", "noise_reduction_level": 0}, "clinical_notes": "音樂需要更寬的動態範圍。建議關閉所有自動功能以保留音樂細節。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="在演唱會現場，我聽到的聲音不僅有爆音破裂的問題，而且音量實在太大，讓我感到非常刺耳與不適。",
        scenario_id="SC-15",
        problem_id="#11",
        reasoning="依 MPO 標準避免削波失真，保留頭房；音樂情境採線性或低壓縮以維持自然動態。 演唱會屬高動態音樂情境。",
        adjustment={"action_summary": "切換音樂模式以減少失真並降低音量", "parameters": {"program": "music", "compression_ratio": 1.0, "feedback_cancellation_strength": 1, "G65_all_channels_dB": -2, "frequency_lowering": "off", "noise_reduction_level": 0}, "clinical_notes": "音樂需要更寬的動態範圍。建議關閉所有自動功能以保留音樂細節。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="居家雜音干擾閱讀。",
        scenario_id="SC-22",
        problem_id="#4",
        reasoning="依 G50/Expansion 原則，抑制過度放大的微弱環境音，避免安靜環境噪底過高。",
        adjustment={"action_summary": "抑制輕柔背景音", "parameters": {"expansion_threshold_dB": 45, "expansion_ratio": 2.0, "G50_all_channels_dB": -3, "G65_low_freq_dB": -2}, "clinical_notes": "適用於安靜環境中的機械聲 (時鐘、冰箱)。不可與 #28 混淆。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="我在家裡看書，時鐘和冰箱的聲音大到讓我無法專心。",
        scenario_id="SC-22",
        problem_id="#4",
        reasoning="依 G50/Expansion 原則，抑制過度放大的微弱環境音，避免安靜環境噪底過高。",
        adjustment={"action_summary": "抑制輕柔背景音", "parameters": {"expansion_threshold_dB": 45, "expansion_ratio": 2.0, "G50_all_channels_dB": -3, "G65_low_freq_dB": -2}, "clinical_notes": "適用於安靜環境中的機械聲 (時鐘、冰箱)。不可與 #28 混淆。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="當我在家中閱讀時，周圍環境的背景噪音，特別是時鐘的滴答聲和冰箱的嗡嗡聲，大到讓我難以集中精神閱讀。",
        scenario_id="SC-22",
        problem_id="#4",
        reasoning="依 G50/Expansion 原則，抑制過度放大的微弱環境音，避免安靜環境噪底過高。",
        adjustment={"action_summary": "抑制輕柔背景音", "parameters": {"expansion_threshold_dB": 45, "expansion_ratio": 2.0, "G50_all_channels_dB": -3, "G65_low_freq_dB": -2}, "clinical_notes": "適用於安靜環境中的機械聲 (時鐘、冰箱)。不可與 #28 混淆。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="孫女尖聲刺耳",
        scenario_id="SC-04",
        problem_id="#36",
        reasoning="高頻過量會造成尖銳感；依高頻增益調整與適應期降頻策略降低不適。",
        adjustment={"action_summary": "降低高頻增益以減少尖銳感", "parameters": {"G65_2kHz_dB": -3, "G65_4kHz_dB": -4, "G65_6kHz_dB": -5, "frequency_lowering_corner": "adjust_down", "treble_reduction": "on"}, "clinical_notes": "新用戶適應期常見。2-4 週後可逐步恢復目標增益。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="我孫女聲音尖，用助聽器聽起來很刺耳，像金屬敲打。",
        scenario_id="SC-04",
        problem_id="#36",
        reasoning="高頻過量會造成尖銳感；依高頻增益調整與適應期降頻策略降低不適。",
        adjustment={"action_summary": "降低高頻增益以減少尖銳感", "parameters": {"G65_2kHz_dB": -3, "G65_4kHz_dB": -4, "G65_6kHz_dB": -5, "frequency_lowering_corner": "adjust_down", "treble_reduction": "on"}, "clinical_notes": "新用戶適應期常見。2-4 週後可逐步恢復目標增益。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="我孫女的聲音天生就比較尖細，當我戴著助聽器時，她的嗓音聽起來特別刺耳，彷彿帶有尖銳的金屬摩擦聲，讓人感到很不舒服。",
        scenario_id="SC-04",
        problem_id="#36",
        reasoning="高頻過量會造成尖銳感；依高頻增益調整與適應期降頻策略降低不適。",
        adjustment={"action_summary": "降低高頻增益以減少尖銳感", "parameters": {"G65_2kHz_dB": -3, "G65_4kHz_dB": -4, "G65_6kHz_dB": -5, "frequency_lowering_corner": "adjust_down", "treble_reduction": "on"}, "clinical_notes": "新用戶適應期常見。2-4 週後可逐步恢復目標增益。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="家裡通話，對方聲模糊。",
        scenario_id="SC-10",
        problem_id="#10",
        reasoning="電話語音清晰度以 1-3kHz 為主；提高中頻增益並啟用電話模式。",
        adjustment={"action_summary": "優化電話語音頻率", "parameters": {"program": "phone_acoustic", "G65_1kHz_dB": 2, "G65_2kHz_dB": 3, "noise_reduction_level": 2, "acoustic_phone_detection": "on"}, "clinical_notes": "確認電話相容性評等 (M/T rating)。若有 Telecoil，建議使用 T-coil 模式。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="在家講電話時，環境明明很安靜，卻聽不清對方說什麼。",
        scenario_id="SC-10",
        problem_id="#10",
        reasoning="電話語音清晰度以 1-3kHz 為主；提高中頻增益並啟用電話模式。",
        adjustment={"action_summary": "優化電話語音頻率", "parameters": {"program": "phone_acoustic", "G65_1kHz_dB": 2, "G65_2kHz_dB": 3, "noise_reduction_level": 2, "acoustic_phone_detection": "on"}, "clinical_notes": "確認電話相容性評等 (M/T rating)。若有 Telecoil，建議使用 T-coil 模式。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="當我在家裡接聽電話時，儘管周遭環境非常安靜，沒有任何干擾，我仍難以清楚分辨對方所說的內容。",
        scenario_id="SC-10",
        problem_id="#10",
        reasoning="電話語音清晰度以 1-3kHz 為主；提高中頻增益並啟用電話模式。",
        adjustment={"action_summary": "優化電話語音頻率", "parameters": {"program": "phone_acoustic", "G65_1kHz_dB": 2, "G65_2kHz_dB": 3, "noise_reduction_level": 2, "acoustic_phone_detection": "on"}, "clinical_notes": "確認電話相容性評等 (M/T rating)。若有 Telecoil，建議使用 T-coil 模式。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="吸塵器太吵，得摘助聽器。",
        scenario_id="SC-20",
        problem_id="#19",
        reasoning="符合 AAA 緊急舒適原則：優先下調 MPO 3-5 dB，必要時降低整體增益並最大化降噪。",
        adjustment={"action_summary": "緊急舒適模式：降低 MPO 與高音量增益", "parameters": {"MPO_change_dB": -5, "G80_all_channels_dB": -3, "compression_ratio_increase": 0.3, "noise_reduction_level": 5, "attack_time_ms": 5}, "clinical_notes": "符合 AAA 緊急舒適指引。若持續不適，建議重測 UCL。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="吸塵器聲音超大，吵到我非得把助聽器拿下來不可。",
        scenario_id="SC-20",
        problem_id="#19",
        reasoning="符合 AAA 緊急舒適原則：優先下調 MPO 3-5 dB，必要時降低整體增益並最大化降噪。",
        adjustment={"action_summary": "緊急舒適模式：降低 MPO 與高音量增益", "parameters": {"MPO_change_dB": -5, "G80_all_channels_dB": -3, "compression_ratio_increase": 0.3, "noise_reduction_level": 5, "attack_time_ms": 5}, "clinical_notes": "符合 AAA 緊急舒適指引。若持續不適，建議重測 UCL。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="當我使用吸塵器時，它發出的運轉聲響過於巨大且刺耳，讓我的耳朵感到極度不適，不得不將助聽器取下。",
        scenario_id="SC-20",
        problem_id="#19",
        reasoning="符合 AAA 緊急舒適原則：優先下調 MPO 3-5 dB，必要時降低整體增益並最大化降噪。",
        adjustment={"action_summary": "緊急舒適模式：降低 MPO 與高音量增益", "parameters": {"MPO_change_dB": -5, "G80_all_channels_dB": -3, "compression_ratio_increase": 0.3, "noise_reduction_level": 5, "attack_time_ms": 5}, "clinical_notes": "符合 AAA 緊急舒適指引。若持續不適，建議重測 UCL。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="左右耳聲音不平衡",
        scenario_id="SC-01",
        problem_id="#26",
        reasoning="雙耳不平衡需進行雙耳響度平衡與驗證，避免單側過度放大。",
        adjustment={"action_summary": "調整雙耳平衡", "parameters": {"balance_adjustment_dB": {"right": 2, "left": 0}, "binaural_sync": "on"}, "clinical_notes": "雙耳平衡應透過臨床雙耳響度平衡測試 (Binaural Loudness Balancing) 確定。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="跟老婆在家聊天，左耳聲音就是比右耳大聲，很不平衡。",
        scenario_id="SC-01",
        problem_id="#26",
        reasoning="雙耳不平衡需進行雙耳響度平衡與驗證，避免單側過度放大。",
        adjustment={"action_summary": "調整雙耳平衡", "parameters": {"balance_adjustment_dB": {"right": 2, "left": 0}, "binaural_sync": "on"}, "clinical_notes": "雙耳平衡應透過臨床雙耳響度平衡測試 (Binaural Loudness Balancing) 確定。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="當我在家裡和太太聊天時，總是覺得左耳聽到的聲音特別清晰，而右耳則相對較小聲，使得雙耳的聽覺平衡感很差。",
        scenario_id="SC-01",
        problem_id="#26",
        reasoning="雙耳不平衡需進行雙耳響度平衡與驗證，避免單側過度放大。",
        adjustment={"action_summary": "調整雙耳平衡", "parameters": {"balance_adjustment_dB": {"right": 2, "left": 0}, "binaural_sync": "on"}, "clinical_notes": "雙耳平衡應透過臨床雙耳響度平衡測試 (Binaural Loudness Balancing) 確定。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="餐桌聽得，廚房聽無",
        scenario_id="SC-06",
        problem_id="#78",
        reasoning="遠距或輕聲語音以 G50 可聽度為核心，適度提高輕聲增益與壓縮。",
        adjustment={"action_summary": "增加低音量增益以接收遠距語音", "parameters": {"G50_all_channels_dB": 3, "expansion_ratio": 1.2, "directionality_mode": "omnidirectional"}, "clinical_notes": "若距離超過 2 公尺，考慮遠端麥克風或 Remote Mic 配件。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="吃飯時，對面講話聽得到，但女兒從廚房喊我就聽不見。",
        scenario_id="SC-06",
        problem_id="#78",
        reasoning="遠距或輕聲語音以 G50 可聽度為核心，適度提高輕聲增益與壓縮。",
        adjustment={"action_summary": "增加低音量增益以接收遠距語音", "parameters": {"G50_all_channels_dB": 3, "expansion_ratio": 1.2, "directionality_mode": "omnidirectional"}, "clinical_notes": "若距離超過 2 公尺，考慮遠端麥克風或 Remote Mic 配件。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="一家人聚餐時，即使坐在對面的人講話，我都能清楚聽到，然而女兒若從廚房裡喊我，我就完全聽不到了。",
        scenario_id="SC-06",
        problem_id="#78",
        reasoning="遠距或輕聲語音以 G50 可聽度為核心，適度提高輕聲增益與壓縮。",
        adjustment={"action_summary": "增加低音量增益以接收遠距語音", "parameters": {"G50_all_channels_dB": 3, "expansion_ratio": 1.2, "directionality_mode": "omnidirectional"}, "clinical_notes": "若距離超過 2 公尺，考慮遠端麥克風或 Remote Mic 配件。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="電視音樂大聲，對白聽不清。",
        scenario_id="SC-16",
        problem_id="#8",
        reasoning="語音清晰度依中頻增益與低頻抑制，減少背景音樂遮蔽。",
        adjustment={"action_summary": "優化電視語音清晰度", "parameters": {"program": "tv", "G65_1kHz_dB": 3, "G65_2kHz_dB": 4, "G65_low_freq_dB": -3, "noise_reduction_level": 2}, "clinical_notes": "最佳方案為使用電視串流配件 (TV Streamer)。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="看電視時，背景音樂總是太大聲，演員的對白完全聽不清楚。",
        scenario_id="SC-16",
        problem_id="#8",
        reasoning="語音清晰度依中頻增益與低頻抑制，減少背景音樂遮蔽。",
        adjustment={"action_summary": "優化電視語音清晰度", "parameters": {"program": "tv", "G65_1kHz_dB": 3, "G65_2kHz_dB": 4, "G65_low_freq_dB": -3, "noise_reduction_level": 2}, "clinical_notes": "最佳方案為使用電視串流配件 (TV Streamer)。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="在家裡看電視的時候，背景音樂的音量總是特別大聲，嚴重干擾到我聽演員講話的聲音，讓我無法清楚辨識對白，比用耳機還糟糕。",
        scenario_id="SC-16",
        problem_id="#8",
        reasoning="語音清晰度依中頻增益與低頻抑制，減少背景音樂遮蔽。",
        adjustment={"action_summary": "優化電視語音清晰度", "parameters": {"program": "tv", "G65_1kHz_dB": 3, "G65_2kHz_dB": 4, "G65_low_freq_dB": -3, "noise_reduction_level": 2}, "clinical_notes": "最佳方案為使用電視串流配件 (TV Streamer)。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="教堂回音重，聽不清。",
        scenario_id="SC-05",
        problem_id="#37",
        reasoning="依 NAL-NL2 以語音清晰度為優先；噪音環境需降低低頻以減少上行遮蔽，並搭配方向性與降噪。",
        adjustment={"action_summary": "最大化降噪並聚焦前方方向性", "parameters": {"noise_reduction_level": 5, "directionality_mode": "adaptive_narrow", "G65_low_freq_dB": -3, "impulse_noise_reduction": "on", "spatial_noise_management": "on"}, "clinical_notes": "適用於餐廳、派對等多說話者環境。若仍有困難，考慮遠端麥克風配件。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="在教堂禮拜，回音太重，牧師說話都糊了，聽不明白。",
        scenario_id="SC-05",
        problem_id="#37",
        reasoning="依 NAL-NL2 以語音清晰度為優先；噪音環境需降低低頻以減少上行遮蔽，並搭配方向性與降噪。",
        adjustment={"action_summary": "最大化降噪並聚焦前方方向性", "parameters": {"noise_reduction_level": 5, "directionality_mode": "adaptive_narrow", "G65_low_freq_dB": -3, "impulse_noise_reduction": "on", "spatial_noise_management": "on"}, "clinical_notes": "適用於餐廳、派對等多說話者環境。若仍有困難，考慮遠端麥克風配件。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="在教堂做禮拜時，因為空間廣闊導致回音嚴重，牧師的講道聲音完全糊在一起，根本無法清楚辨識內容。",
        scenario_id="SC-05",
        problem_id="#37",
        reasoning="依 NAL-NL2 以語音清晰度為優先；噪音環境需降低低頻以減少上行遮蔽，並搭配方向性與降噪。",
        adjustment={"action_summary": "最大化降噪並聚焦前方方向性", "parameters": {"noise_reduction_level": 5, "directionality_mode": "adaptive_narrow", "G65_low_freq_dB": -3, "impulse_noise_reduction": "on", "spatial_noise_management": "on"}, "clinical_notes": "適用於餐廳、派對等多說話者環境。若仍有困難，考慮遠端麥克風配件。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="雞尾酒會嘈雜難專注。",
        scenario_id="SC-07",
        problem_id="#37",
        reasoning="依 NAL-NL2 以語音清晰度為優先；噪音環境需降低低頻以減少上行遮蔽，並搭配方向性與降噪。",
        adjustment={"action_summary": "最大化降噪並聚焦前方方向性", "parameters": {"noise_reduction_level": 5, "directionality_mode": "adaptive_narrow", "G65_low_freq_dB": -3, "impulse_noise_reduction": "on", "spatial_noise_management": "on"}, "clinical_notes": "適用於餐廳、派對等多說話者環境。若仍有困難，考慮遠端麥克風配件。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="派對上人聲笑聲太多，我聽不清楚朋友講什麼。",
        scenario_id="SC-07",
        problem_id="#37",
        reasoning="依 NAL-NL2 以語音清晰度為優先；噪音環境需降低低頻以減少上行遮蔽，並搭配方向性與降噪。",
        adjustment={"action_summary": "最大化降噪並聚焦前方方向性", "parameters": {"noise_reduction_level": 5, "directionality_mode": "adaptive_narrow", "G65_low_freq_dB": -3, "impulse_noise_reduction": "on", "spatial_noise_management": "on"}, "clinical_notes": "適用於餐廳、派對等多說話者環境。若仍有困難，考慮遠端麥克風配件。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="在雞尾酒會的嘈雜環境中，背景交談聲與笑聲不斷，導致我難以辨識並專心聽取朋友所說的內容。",
        scenario_id="SC-07",
        problem_id="#37",
        reasoning="依 NAL-NL2 以語音清晰度為優先；噪音環境需降低低頻以減少上行遮蔽，並搭配方向性與降噪。",
        adjustment={"action_summary": "最大化降噪並聚焦前方方向性", "parameters": {"noise_reduction_level": 5, "directionality_mode": "adaptive_narrow", "G65_low_freq_dB": -3, "impulse_noise_reduction": "on", "spatial_noise_management": "on"}, "clinical_notes": "適用於餐廳、派對等多說話者環境。若仍有困難，考慮遠端麥克風配件。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="火車太吵，難聊天。",
        scenario_id="SC-08",
        problem_id="#37",
        reasoning="依 NAL-NL2 以語音清晰度為優先；噪音環境需降低低頻以減少上行遮蔽，並搭配方向性與降噪。",
        adjustment={"action_summary": "交通噪音中的語音增強", "parameters": {"noise_reduction_level": 5, "speech_enhancement_level": 4, "directionality_mode": "split_adaptive", "G65_low_freq_dB": -5, "transient_noise_reduction": "high"}, "clinical_notes": "雖有背景噪音(#28)，但因涉及溝通需求，應優先歸類為噪音下語音(#37)。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="火車上跟朋友說話，背景聲太大根本聽不到。",
        scenario_id="SC-08",
        problem_id="#37",
        reasoning="依 NAL-NL2 以語音清晰度為優先；噪音環境需降低低頻以減少上行遮蔽，並搭配方向性與降噪。",
        adjustment={"action_summary": "交通噪音中的語音增強", "parameters": {"noise_reduction_level": 5, "speech_enhancement_level": 4, "directionality_mode": "split_adaptive", "G65_low_freq_dB": -5, "transient_noise_reduction": "high"}, "clinical_notes": "雖有背景噪音(#28)，但因涉及溝通需求，應優先歸類為噪音下語音(#37)。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="搭火車時想跟朋友好好聊個天，但列車行駛的噪音太吵了，讓我很難聽清楚他們說的話。",
        scenario_id="SC-08",
        problem_id="#37",
        reasoning="依 NAL-NL2 以語音清晰度為優先；噪音環境需降低低頻以減少上行遮蔽，並搭配方向性與降噪。",
        adjustment={"action_summary": "交通噪音中的語音增強", "parameters": {"noise_reduction_level": 5, "speech_enhancement_level": 4, "directionality_mode": "split_adaptive", "G65_low_freq_dB": -5, "transient_noise_reduction": "high"}, "clinical_notes": "雖有背景噪音(#28)，但因涉及溝通需求，應優先歸類為噪音下語音(#37)。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="幼兒園尖叫，耳刺痛。",
        scenario_id="SC-09",
        problem_id="#19",
        reasoning="符合 AAA 緊急舒適原則：優先下調 MPO 3-5 dB，必要時降低整體增益並最大化降噪。",
        adjustment={"action_summary": "緊急舒適模式：降低 MPO 與高音量增益", "parameters": {"MPO_change_dB": -5, "G80_all_channels_dB": -3, "compression_ratio_increase": 0.3, "noise_reduction_level": 5, "attack_time_ms": 5}, "clinical_notes": "符合 AAA 緊急舒適指引。若持續不適，建議重測 UCL。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="幼兒園小孩尖叫，吵得我耳朵刺痛受不了。",
        scenario_id="SC-09",
        problem_id="#19",
        reasoning="符合 AAA 緊急舒適原則：優先下調 MPO 3-5 dB，必要時降低整體增益並最大化降噪。",
        adjustment={"action_summary": "緊急舒適模式：降低 MPO 與高音量增益", "parameters": {"MPO_change_dB": -5, "G80_all_channels_dB": -3, "compression_ratio_increase": 0.3, "noise_reduction_level": 5, "attack_time_ms": 5}, "clinical_notes": "符合 AAA 緊急舒適指引。若持續不適，建議重測 UCL。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="我去幼兒園接孫子時，一群小朋友尖叫大笑，那種高頻尖銳的聲音，讓我的耳朵感到非常刺痛難受。",
        scenario_id="SC-09",
        problem_id="#19",
        reasoning="符合 AAA 緊急舒適原則：優先下調 MPO 3-5 dB，必要時降低整體增益並最大化降噪。",
        adjustment={"action_summary": "緊急舒適模式：降低 MPO 與高音量增益", "parameters": {"MPO_change_dB": -5, "G80_all_channels_dB": -3, "compression_ratio_increase": 0.3, "noise_reduction_level": 5, "attack_time_ms": 5}, "clinical_notes": "符合 AAA 緊急舒適指引。若持續不適，建議重測 UCL。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="會議遠音不清",
        scenario_id="SC-12",
        problem_id="#5",
        reasoning="依 G50 與 WDRC 原則提升輕聲語音可聽度，避免與 #4 混淆。",
        adjustment={"action_summary": "增強輕柔語音可聽性", "parameters": {"compression_ratio": 2.5, "G50_speech_frequencies_dB": 5, "speech_enhancement": "on", "adaptive_directionality": "on"}, "clinical_notes": "視訊會議中，距離與音量差異需透過壓縮與增益解決。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="視訊會議時，離麥克風遠的同事聲音我聽不太到。",
        scenario_id="SC-12",
        problem_id="#5",
        reasoning="依 G50 與 WDRC 原則提升輕聲語音可聽度，避免與 #4 混淆。",
        adjustment={"action_summary": "增強輕柔語音可聽性", "parameters": {"compression_ratio": 2.5, "G50_speech_frequencies_dB": 5, "speech_enhancement": "on", "adaptive_directionality": "on"}, "clinical_notes": "視訊會議中，距離與音量差異需透過壓縮與增益解決。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="在視訊會議中，我用電腦喇叭聽，有些同事聲音很清楚。但如果發言者離麥克風遠，聲音就會變得模糊，根本聽不清楚內容。",
        scenario_id="SC-12",
        problem_id="#5",
        reasoning="依 G50 與 WDRC 原則提升輕聲語音可聽度，避免與 #4 混淆。",
        adjustment={"action_summary": "增強輕柔語音可聽性", "parameters": {"compression_ratio": 2.5, "G50_speech_frequencies_dB": 5, "speech_enhancement": "on", "adaptive_directionality": "on"}, "clinical_notes": "視訊會議中，距離與音量差異需透過壓縮與增益解決。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="演講遠，聽不清楚",
        scenario_id="SC-13",
        problem_id="#75",
        reasoning="講者距離遠時需聚焦方向性並優先語音清晰度，必要時搭配遠端麥克風。",
        adjustment={"action_summary": "聚焦遠距講者", "parameters": {"program": "lecture", "directionality_mode": "narrow_front", "noise_reduction_level": 3, "G65_1kHz_dB": 2, "G65_2kHz_dB": 3}, "clinical_notes": "教室/會議環境建議搭配 FM 系統或 Remote Mic。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="聽演講時講者離太遠，有麥克風也聽得很吃力又不清楚。",
        scenario_id="SC-13",
        problem_id="#75",
        reasoning="講者距離遠時需聚焦方向性並優先語音清晰度，必要時搭配遠端麥克風。",
        adjustment={"action_summary": "聚焦遠距講者", "parameters": {"program": "lecture", "directionality_mode": "narrow_front", "noise_reduction_level": 3, "G65_1kHz_dB": 2, "G65_2kHz_dB": 3}, "clinical_notes": "教室/會議環境建議搭配 FM 系統或 Remote Mic。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="我在聽演講時，講者站得離我比較遠，即使他有透過麥克風講話，我還是聽得相當吃力且模糊不清。",
        scenario_id="SC-13",
        problem_id="#75",
        reasoning="講者距離遠時需聚焦方向性並優先語音清晰度，必要時搭配遠端麥克風。",
        adjustment={"action_summary": "聚焦遠距講者", "parameters": {"program": "lecture", "directionality_mode": "narrow_front", "noise_reduction_level": 3, "G65_1kHz_dB": 2, "G65_2kHz_dB": 3}, "clinical_notes": "教室/會議環境建議搭配 FM 系統或 Remote Mic。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="戲劇音量忽大忽小。",
        scenario_id="SC-14",
        problem_id="#2",
        reasoning="突發強聲需強化瞬態抑制並保護 MPO 上限，以降低驚嚇反應。 劇院聲音動態範圍大。",
        adjustment={"action_summary": "抑制突發大聲並平衡動態範圍", "parameters": {"impulse_noise_reduction": "max", "attack_time_ms": 5, "compression_ratio_increase": 0.3, "MPO_change_dB": -3, "transient_noise_reduction": "high"}, "clinical_notes": "針對'嚇一跳' (#2) 需優先處理瞬態噪音，其次才是動態範圍 (#19)。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="看舞台劇時，小聲聽不到，大聲又會把我嚇到。",
        scenario_id="SC-14",
        problem_id="#2",
        reasoning="突發強聲需強化瞬態抑制並保護 MPO 上限，以降低驚嚇反應。 劇院聲音動態範圍大。",
        adjustment={"action_summary": "抑制突發大聲並平衡動態範圍", "parameters": {"impulse_noise_reduction": "max", "attack_time_ms": 5, "compression_ratio_increase": 0.3, "MPO_change_dB": -3, "transient_noise_reduction": "high"}, "clinical_notes": "針對'嚇一跳' (#2) 需優先處理瞬態噪音，其次才是動態範圍 (#19)。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="在戲院觀賞演出時，演員細語部分難以辨識，但高亢的叫聲卻突然響亮到讓我受到驚嚇，音量高低起伏十分劇烈。",
        scenario_id="SC-14",
        problem_id="#2",
        reasoning="突發強聲需強化瞬態抑制並保護 MPO 上限，以降低驚嚇反應。 劇院聲音動態範圍大。",
        adjustment={"action_summary": "抑制突發大聲並平衡動態範圍", "parameters": {"impulse_noise_reduction": "max", "attack_time_ms": 5, "compression_ratio_increase": 0.3, "MPO_change_dB": -3, "transient_noise_reduction": "high"}, "clinical_notes": "針對'嚇一跳' (#2) 需優先處理瞬態噪音，其次才是動態範圍 (#19)。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="廣播聲扁平刺耳",
        scenario_id="SC-17",
        problem_id="#36",
        reasoning="高頻過量會造成尖銳感；依高頻增益調整與適應期降頻策略降低不適。",
        adjustment={"action_summary": "降低高頻增益以減少尖銳感", "parameters": {"G65_2kHz_dB": -3, "G65_4kHz_dB": -4, "G65_6kHz_dB": -5, "frequency_lowering_corner": "adjust_down", "treble_reduction": "on"}, "clinical_notes": "新用戶適應期常見。2-4 週後可逐步恢復目標增益。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="聽廣播新聞，播報員聲音扁扁的，像鐵罐音，聽了不舒服。",
        scenario_id="SC-17",
        problem_id="#36",
        reasoning="高頻過量會造成尖銳感；依高頻增益調整與適應期降頻策略降低不適。",
        adjustment={"action_summary": "降低高頻增益以減少尖銳感", "parameters": {"G65_2kHz_dB": -3, "G65_4kHz_dB": -4, "G65_6kHz_dB": -5, "frequency_lowering_corner": "adjust_down", "treble_reduction": "on"}, "clinical_notes": "新用戶適應期常見。2-4 週後可逐步恢復目標增益。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="早上收聽廣播新聞時，播報員的聲音聽起來扁平又僵硬，就像隔著鐵罐說話一樣，久聽下來會感到很不舒服。",
        scenario_id="SC-17",
        problem_id="#36",
        reasoning="高頻過量會造成尖銳感；依高頻增益調整與適應期降頻策略降低不適。",
        adjustment={"action_summary": "降低高頻增益以減少尖銳感", "parameters": {"G65_2kHz_dB": -3, "G65_4kHz_dB": -4, "G65_6kHz_dB": -5, "frequency_lowering_corner": "adjust_down", "treble_reduction": "on"}, "clinical_notes": "新用戶適應期常見。2-4 週後可逐步恢復目標增益。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="小提琴高音分叉。",
        scenario_id="SC-18",
        problem_id="#11",
        reasoning="依 MPO 標準避免削波失真，保留頭房；音樂情境採線性或低壓縮以維持自然動態。 高傳真音樂需保留動態範圍。",
        adjustment={"action_summary": "切換音樂模式以減少失真並降低音量", "parameters": {"program": "music", "compression_ratio": 1.0, "feedback_cancellation_strength": 1, "G65_all_channels_dB": -2, "frequency_lowering": "off", "noise_reduction_level": 0}, "clinical_notes": "音樂需要更寬的動態範圍。建議關閉所有自動功能以保留音樂細節。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="在家聽黑膠，小提琴高音總分叉，沒現場那種感覺。",
        scenario_id="SC-18",
        problem_id="#11",
        reasoning="依 MPO 標準避免削波失真，保留頭房；音樂情境採線性或低壓縮以維持自然動態。 高傳真音樂需保留動態範圍。",
        adjustment={"action_summary": "切換音樂模式以減少失真並降低音量", "parameters": {"program": "music", "compression_ratio": 1.0, "feedback_cancellation_strength": 1, "G65_all_channels_dB": -2, "frequency_lowering": "off", "noise_reduction_level": 0}, "clinical_notes": "音樂需要更寬的動態範圍。建議關閉所有自動功能以保留音樂細節。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="在家裡用音響欣賞黑膠唱片時，特別是小提琴的高音部分，聽起來總是模糊或分叉，完全失去了現場聆聽時的清晰與美感。",
        scenario_id="SC-18",
        problem_id="#11",
        reasoning="依 MPO 標準避免削波失真，保留頭房；音樂情境採線性或低壓縮以維持自然動態。 高傳真音樂需保留動態範圍。",
        adjustment={"action_summary": "切換音樂模式以減少失真並降低音量", "parameters": {"program": "music", "compression_ratio": 1.0, "feedback_cancellation_strength": 1, "G65_all_channels_dB": -2, "frequency_lowering": "off", "noise_reduction_level": 0}, "clinical_notes": "音樂需要更寬的動態範圍。建議關閉所有自動功能以保留音樂細節。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="路噪壓過音樂",
        scenario_id="SC-19",
        problem_id="#28",
        reasoning="穩態噪音以低頻抑制為主，避免低頻遮蔽其他聲音。",
        adjustment={"action_summary": "抑制穩態噪音", "parameters": {"noise_reduction_level": 5, "directionality_mode": "split_adaptive", "G65_low_freq_dB": -5, "transient_noise_reduction": "high"}, "clinical_notes": "適用於交通、工地等持續性噪音。安靜環境機械聲應用 #4。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="開車想聽音樂，但輪胎聲太吵，音樂細節都糊了。",
        scenario_id="SC-19",
        problem_id="#28",
        reasoning="穩態噪音以低頻抑制為主，避免低頻遮蔽其他聲音。",
        adjustment={"action_summary": "抑制穩態噪音", "parameters": {"noise_reduction_level": 5, "directionality_mode": "split_adaptive", "G65_low_freq_dB": -5, "transient_noise_reduction": "high"}, "clinical_notes": "適用於交通、工地等持續性噪音。安靜環境機械聲應用 #4。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="開車時想聽音樂放鬆，但輪胎摩擦路面的聲音很明顯，讓音樂裡的旋律與人聲細節都聽不清楚，難以享受。",
        scenario_id="SC-19",
        problem_id="#28",
        reasoning="穩態噪音以低頻抑制為主，避免低頻遮蔽其他聲音。",
        adjustment={"action_summary": "抑制穩態噪音", "parameters": {"noise_reduction_level": 5, "directionality_mode": "split_adaptive", "G65_low_freq_dB": -5, "transient_noise_reduction": "high"}, "clinical_notes": "適用於交通、工地等持續性噪音。安靜環境機械聲應用 #4。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="公車喇叭聲太嚇人",
        scenario_id="SC-21",
        problem_id="#2",
        reasoning="突發強聲需強化瞬態抑制並保護 MPO 上限，以降低驚嚇反應。 街道環境常有突發聲。",
        adjustment={"action_summary": "抑制突發脈衝噪音", "parameters": {"impulse_noise_reduction": "max", "MPO_change_dB": -5, "attack_time_ms": 1, "transient_noise_reduction": "max"}, "clinical_notes": "常見於磗盤碰撞、關門聲。需確認 MPO 設定是否過高。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="走在路邊，公車突然響喇叭，那聲音真的把我嚇壞了。",
        scenario_id="SC-21",
        problem_id="#2",
        reasoning="突發強聲需強化瞬態抑制並保護 MPO 上限，以降低驚嚇反應。 街道環境常有突發聲。",
        adjustment={"action_summary": "抑制突發脈衝噪音", "parameters": {"impulse_noise_reduction": "max", "MPO_change_dB": -5, "attack_time_ms": 1, "transient_noise_reduction": "max"}, "clinical_notes": "常見於磗盤碰撞、關門聲。需確認 MPO 設定是否過高。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="我正在街上走著，旁邊一輛公車突然發出震耳欲聾的喇叭聲，那個巨大聲響讓我瞬間嚇得魂飛魄散，心臟狂跳不止。",
        scenario_id="SC-21",
        problem_id="#2",
        reasoning="突發強聲需強化瞬態抑制並保護 MPO 上限，以降低驚嚇反應。 街道環境常有突發聲。",
        adjustment={"action_summary": "抑制突發脈衝噪音", "parameters": {"impulse_noise_reduction": "max", "MPO_change_dB": -5, "attack_time_ms": 1, "transient_noise_reduction": "max"}, "clinical_notes": "常見於磗盤碰撞、關門聲。需確認 MPO 設定是否過高。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="火車聲吵得頭痛。",
        scenario_id="SC-23",
        problem_id="#53",
        reasoning="持續噪音造成疲勞時，降低整體增益並提高舒適度，符合臨床驗證原則。",
        adjustment={"action_summary": "最大化舒適度，降低聆聽疲勞", "parameters": {"noise_reduction_level": 5, "G65_all_channels_dB": -2, "comfort_program": "enabled", "own_voice_processing": "on"}, "clinical_notes": "聆聽疲勞可能是過度放大的徵兆。考慮降低整體增益或縮短配戴時間。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="搭長途火車時，那隆隆聲吵到我頭很痛。",
        scenario_id="SC-23",
        problem_id="#53",
        reasoning="持續噪音造成疲勞時，降低整體增益並提高舒適度，符合臨床驗證原則。",
        adjustment={"action_summary": "最大化舒適度，降低聆聽疲勞", "parameters": {"noise_reduction_level": 5, "G65_all_channels_dB": -2, "comfort_program": "enabled", "own_voice_processing": "on"}, "clinical_notes": "聆聽疲勞可能是過度放大的徵兆。考慮降低整體增益或縮短配戴時間。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="我搭長途火車的時候，雖然沒特別在做什麼，但持續不斷的隆隆噪音真的讓我的頭痛到受不了。",
        scenario_id="SC-23",
        problem_id="#53",
        reasoning="持續噪音造成疲勞時，降低整體增益並提高舒適度，符合臨床驗證原則。",
        adjustment={"action_summary": "最大化舒適度，降低聆聽疲勞", "parameters": {"noise_reduction_level": 5, "G65_all_channels_dB": -2, "comfort_program": "enabled", "own_voice_processing": "on"}, "clinical_notes": "聆聽疲勞可能是過度放大的徵兆。考慮降低整體增益或縮短配戴時間。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="風噪蓋過海浪聲。",
        scenario_id="SC-24",
        problem_id="#76",
        reasoning="風噪多為低頻；採低頻抑制與風噪阻擋，以提高語音可聽度。",
        adjustment={"action_summary": "最大化風噪阻擋並優先電話音訊", "parameters": {"wind_noise_reduction": "max", "G65_low_freq_dB": -4, "microphone_mode": "wind_guard", "noise_reduction_level": 4}, "clinical_notes": "風噪主要影響低頻。若使用開放式耳塞，效果可能有限。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="海邊散步想聽海浪，助聽器風聲太大，完全蓋過海浪聲了。",
        scenario_id="SC-24",
        problem_id="#76",
        reasoning="風噪多為低頻；採低頻抑制與風噪阻擋，以提高語音可聽度。",
        adjustment={"action_summary": "最大化風噪阻擋並優先電話音訊", "parameters": {"wind_noise_reduction": "max", "G65_low_freq_dB": -4, "microphone_mode": "wind_guard", "noise_reduction_level": 4}, "clinical_notes": "風噪主要影響低頻。若使用開放式耳塞，效果可能有限。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="我到海邊散步本來想好好感受海浪聲，但助聽器被風一吹就發出很大的呼呼聲，結果海浪聲完全被這些風聲掩蓋住了。",
        scenario_id="SC-24",
        problem_id="#76",
        reasoning="風噪多為低頻；採低頻抑制與風噪阻擋，以提高語音可聽度。",
        adjustment={"action_summary": "最大化風噪阻擋並優先電話音訊", "parameters": {"wind_noise_reduction": "max", "G65_low_freq_dB": -4, "microphone_mode": "wind_guard", "noise_reduction_level": 4}, "clinical_notes": "風噪主要影響低頻。若使用開放式耳塞，效果可能有限。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="教堂聽道，迴音模糊。",
        scenario_id="SC-05",
        problem_id="#37",
        reasoning="依 NAL-NL2 以語音清晰度為優先；噪音環境需降低低頻以減少上行遮蔽，並搭配方向性與降噪。",
        adjustment={"action_summary": "降低低頻增益以減少混響遮蔽", "parameters": {"G65_low_freq_dB": -4, "noise_reduction_level": 3, "directionality_mode": "fixed_directional"}, "clinical_notes": "回音環境（Reverberation）應視為 #37 噪音問題處理。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="在教堂聽牧師講道，迴音重到聲音都混淆了。",
        scenario_id="SC-05",
        problem_id="#37",
        reasoning="依 NAL-NL2 以語音清晰度為優先；噪音環境需降低低頻以減少上行遮蔽，並搭配方向性與降噪。",
        adjustment={"action_summary": "降低低頻增益以減少混響遮蔽", "parameters": {"G65_low_freq_dB": -4, "noise_reduction_level": 3, "directionality_mode": "fixed_directional"}, "clinical_notes": "回音環境（Reverberation）應視為 #37 噪音問題處理。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="當我在教堂裡聆聽牧師講道時，建築空間的迴音非常嚴重，導致所有聲音都混雜在一起，讓我難以清楚地理解他所說的內容。",
        scenario_id="SC-05",
        problem_id="#37",
        reasoning="依 NAL-NL2 以語音清晰度為優先；噪音環境需降低低頻以減少上行遮蔽，並搭配方向性與降噪。",
        adjustment={"action_summary": "降低低頻增益以減少混響遮蔽", "parameters": {"G65_low_freq_dB": -4, "noise_reduction_level": 3, "directionality_mode": "fixed_directional"}, "clinical_notes": "回音環境（Reverberation）應視為 #37 噪音問題處理。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="冰箱持續嗡嗡響。",
        scenario_id="SC-22",
        problem_id="#4",
        reasoning="依 G50/Expansion 原則，抑制過度放大的微弱環境音，避免安靜環境噪底過高。",
        adjustment={"action_summary": "增強擴展 (Expansion) 以抑制微弱環境音", "parameters": {"expansion_threshold_dB": 50, "G50_low_freq_dB": -5}, "clinical_notes": "安靜環境下的微弱持續音應歸類為 #4。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="明明房間很靜，但冰箱嗡嗡聲還是很清楚，一直都在。",
        scenario_id="SC-22",
        problem_id="#4",
        reasoning="依 G50/Expansion 原則，抑制過度放大的微弱環境音，避免安靜環境噪底過高。",
        adjustment={"action_summary": "增強擴展 (Expansion) 以抑制微弱環境音", "parameters": {"expansion_threshold_dB": 50, "G50_low_freq_dB": -5}, "clinical_notes": "安靜環境下的微弱持續音應歸類為 #4。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="即使房間整體環境非常安靜，我還是能清晰地聽到冰箱發出的持續性嗡嗡聲，這個聲音一直存在，讓我覺得很困擾。",
        scenario_id="SC-22",
        problem_id="#4",
        reasoning="依 G50/Expansion 原則，抑制過度放大的微弱環境音，避免安靜環境噪底過高。",
        adjustment={"action_summary": "增強擴展 (Expansion) 以抑制微弱環境音", "parameters": {"expansion_threshold_dB": 50, "G50_low_freq_dB": -5}, "clinical_notes": "安靜環境下的微弱持續音應歸類為 #4。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="派對太吵聽不清。",
        scenario_id="SC-07",
        problem_id="#37",
        reasoning="依 NAL-NL2 以語音清晰度為優先；噪音環境需降低低頻以減少上行遮蔽，並搭配方向性與降噪。",
        adjustment={"action_summary": "派對模式：最大化語音清晰度", "parameters": {"program": "speech_in_loud_noise", "noise_reduction_level": 5, "directionality_mode": "adaptive_spatial", "speech_enhancement": "max"}, "clinical_notes": "SC-07 極端噪音環境需啟用最高等級降噪與空間語音追蹤。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="派對這麼吵，朋友說什麼我都聽不明白。",
        scenario_id="SC-07",
        problem_id="#37",
        reasoning="依 NAL-NL2 以語音清晰度為優先；噪音環境需降低低頻以減少上行遮蔽，並搭配方向性與降噪。",
        adjustment={"action_summary": "派對模式：最大化語音清晰度", "parameters": {"program": "speech_in_loud_noise", "noise_reduction_level": 5, "directionality_mode": "adaptive_spatial", "speech_enhancement": "max"}, "clinical_notes": "SC-07 極端噪音環境需啟用最高等級降噪與空間語音追蹤。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="身處大型派對中，數百人同時講話，現場極其喧嘩，我完全聽不清朋友的對話內容。",
        scenario_id="SC-07",
        problem_id="#37",
        reasoning="依 NAL-NL2 以語音清晰度為優先；噪音環境需降低低頻以減少上行遮蔽，並搭配方向性與降噪。",
        adjustment={"action_summary": "派對模式：最大化語音清晰度", "parameters": {"program": "speech_in_loud_noise", "noise_reduction_level": 5, "directionality_mode": "adaptive_spatial", "speech_enhancement": "max"}, "clinical_notes": "SC-07 極端噪音環境需啟用最高等級降噪與空間語音追蹤。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="會議室聽不清老闆。",
        scenario_id="SC-01",
        problem_id="#5",
        reasoning="依 G50 與 WDRC 原則提升輕聲語音可聽度，避免與 #4 混淆。",
        adjustment={"action_summary": "最大化降噪並聚焦前方方向性", "parameters": {"noise_reduction_level": 5, "directionality_mode": "narrow_front", "G65_low_freq_dB": -3, "impulse_noise_reduction": "on", "spatial_noise_management": "off"}, "clinical_notes": "一對一會議 (SC-01) 應聚焦前方，而非開啟全向性會議模式 (SC-06)。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="助聽器太爛了，安靜會議室裡卻完全聽不到對面老闆講話。",
        scenario_id="SC-01",
        problem_id="#5",
        reasoning="依 G50 與 WDRC 原則提升輕聲語音可聽度，避免與 #4 混淆。",
        adjustment={"action_summary": "最大化降噪並聚焦前方方向性", "parameters": {"noise_reduction_level": 5, "directionality_mode": "narrow_front", "G65_low_freq_dB": -3, "impulse_noise_reduction": "on", "spatial_noise_management": "off"}, "clinical_notes": "一對一會議 (SC-01) 應聚焦前方，而非開啟全向性會議模式 (SC-06)。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="我真的很生氣，明明在很安靜的小會議室裡，老闆就在我對面講話，這助聽器卻讓我一句話都聽不到！",
        scenario_id="SC-01",
        problem_id="#5",
        reasoning="依 G50 與 WDRC 原則提升輕聲語音可聽度，避免與 #4 混淆。",
        adjustment={"action_summary": "最大化降噪並聚焦前方方向性", "parameters": {"noise_reduction_level": 5, "directionality_mode": "narrow_front", "G65_low_freq_dB": -3, "impulse_noise_reduction": "on", "spatial_noise_management": "off"}, "clinical_notes": "一對一會議 (SC-01) 應聚焦前方，而非開啟全向性會議模式 (SC-06)。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="音質差，耳朵很痛。",
        scenario_id="Global",
        problem_id="#19",
        reasoning="符合 AAA 緊急舒適原則：優先下調 MPO 3-5 dB，必要時降低整體增益並最大化降噪。",
        adjustment={"action_summary": "緊急舒適模式：降低 MPO 與高音量增益", "parameters": {"MPO_change_dB": -5, "G80_all_channels_dB": -3, "compression_ratio_increase": 0.3, "noise_reduction_level": 5, "attack_time_ms": 5}, "clinical_notes": "符合 AAA 緊急舒適指引。若持續不適，建議重測 UCL。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="這個助聽器音質很差，戴著耳朵很不舒服，我不想再用了。",
        scenario_id="Global",
        problem_id="#19",
        reasoning="符合 AAA 緊急舒適原則：優先下調 MPO 3-5 dB，必要時降低整體增益並最大化降噪。",
        adjustment={"action_summary": "緊急舒適模式：降低 MPO 與高音量增益", "parameters": {"MPO_change_dB": -5, "G80_all_channels_dB": -3, "compression_ratio_increase": 0.3, "noise_reduction_level": 5, "attack_time_ms": 5}, "clinical_notes": "符合 AAA 緊急舒適指引。若持續不適，建議重測 UCL。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="這助聽器的聲音品質實在太差了，戴上去不僅聽不清楚，還會讓我的耳朵感到陣陣刺痛，我完全不想再使用了。",
        scenario_id="Global",
        problem_id="#19",
        reasoning="符合 AAA 緊急舒適原則：優先下調 MPO 3-5 dB，必要時降低整體增益並最大化降噪。",
        adjustment={"action_summary": "緊急舒適模式：降低 MPO 與高音量增益", "parameters": {"MPO_change_dB": -5, "G80_all_channels_dB": -3, "compression_ratio_increase": 0.3, "noise_reduction_level": 5, "attack_time_ms": 5}, "clinical_notes": "符合 AAA 緊急舒適指引。若持續不適，建議重測 UCL。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="音質糟透了",
        scenario_id="Global",
        problem_id="#19",
        reasoning="符合 AAA 緊急舒適原則：優先下調 MPO 3-5 dB，必要時降低整體增益並最大化降噪。",
        adjustment={"action_summary": "緊急舒適模式：降低 MPO 與高音量增益", "parameters": {"MPO_change_dB": -5, "G80_all_channels_dB": -3, "compression_ratio_increase": 0.3, "noise_reduction_level": 5, "attack_time_ms": 5}, "clinical_notes": "符合 AAA 緊急舒適指引。若持續不適，建議重測 UCL。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="這助聽器音質爛透了，根本聽不清楚。",
        scenario_id="Global",
        problem_id="#19",
        reasoning="符合 AAA 緊急舒適原則：優先下調 MPO 3-5 dB，必要時降低整體增益並最大化降噪。",
        adjustment={"action_summary": "緊急舒適模式：降低 MPO 與高音量增益", "parameters": {"MPO_change_dB": -5, "G80_all_channels_dB": -3, "compression_ratio_increase": 0.3, "noise_reduction_level": 5, "attack_time_ms": 5}, "clinical_notes": "符合 AAA 緊急舒適指引。若持續不適，建議重測 UCL。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="這款助聽器的聲音品質真的糟透了，聽起來非常模糊且不自然，完全無法達到預期的輔助效果，讓人非常失望。",
        scenario_id="Global",
        problem_id="#19",
        reasoning="符合 AAA 緊急舒適原則：優先下調 MPO 3-5 dB，必要時降低整體增益並最大化降噪。",
        adjustment={"action_summary": "緊急舒適模式：降低 MPO 與高音量增益", "parameters": {"MPO_change_dB": -5, "G80_all_channels_dB": -3, "compression_ratio_increase": 0.3, "noise_reduction_level": 5, "attack_time_ms": 5}, "clinical_notes": "符合 AAA 緊急舒適指引。若持續不適，建議重測 UCL。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="卡車喇叭，震耳欲聾",
        scenario_id="SC-21",
        problem_id="#2",
        reasoning="突發強聲需強化瞬態抑制並保護 MPO 上限，以降低驚嚇反應。 街道環境常有突發聲。",
        adjustment={"action_summary": "抑制突發脈衝噪音", "parameters": {"impulse_noise_reduction": "max", "attack_time_ms": 1, "transient_noise_reduction": "max", "MPO_change_dB": -3}, "clinical_notes": "針對突發性嚇人聲響，優先處理 Impulse Noise。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="走在路上，卡車喇叭突然超大聲，我整個人都嚇跳了。",
        scenario_id="SC-21",
        problem_id="#2",
        reasoning="突發強聲需強化瞬態抑制並保護 MPO 上限，以降低驚嚇反應。 街道環境常有突發聲。",
        adjustment={"action_summary": "抑制突發脈衝噪音", "parameters": {"impulse_noise_reduction": "max", "attack_time_ms": 1, "transient_noise_reduction": "max", "MPO_change_dB": -3}, "clinical_notes": "針對突發性嚇人聲響，優先處理 Impulse Noise。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="我在路上行走時，一台卡車突然鳴笛，那震耳欲聾的巨大聲響讓我整個人嚇得跳起來，心臟幾乎停止跳動。",
        scenario_id="SC-21",
        problem_id="#2",
        reasoning="突發強聲需強化瞬態抑制並保護 MPO 上限，以降低驚嚇反應。 街道環境常有突發聲。",
        adjustment={"action_summary": "抑制突發脈衝噪音", "parameters": {"impulse_noise_reduction": "max", "attack_time_ms": 1, "transient_noise_reduction": "max", "MPO_change_dB": -3}, "clinical_notes": "針對突發性嚇人聲響，優先處理 Impulse Noise。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="太太輕聲聽不清。",
        scenario_id="SC-01",
        problem_id="#5",
        reasoning="依 G50 與 WDRC 原則提升輕聲語音可聽度，避免與 #4 混淆。",
        adjustment={"action_summary": "增強輕柔語音可聽性", "parameters": {"G50_speech_frequencies_dB": 5, "compression_ratio": 2.2, "expansion_threshold_dB": 35}, "clinical_notes": "區分 '聽不到小聲' (#5/#78) 與 '小聲太吵' (#4) 至關重要。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="太太在安靜房間輕聲說話，我常聽不清楚，得請她重講。",
        scenario_id="SC-01",
        problem_id="#5",
        reasoning="依 G50 與 WDRC 原則提升輕聲語音可聽度，避免與 #4 混淆。",
        adjustment={"action_summary": "增強輕柔語音可聽性", "parameters": {"G50_speech_frequencies_dB": 5, "compression_ratio": 2.2, "expansion_threshold_dB": 35}, "clinical_notes": "區分 '聽不到小聲' (#5/#78) 與 '小聲太吵' (#4) 至關重要。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="雖然房間很安靜，但我太太如果講話聲音比較輕柔，我就很難分辨內容，常常得請她再說一次才聽懂。",
        scenario_id="SC-01",
        problem_id="#5",
        reasoning="依 G50 與 WDRC 原則提升輕聲語音可聽度，避免與 #4 混淆。",
        adjustment={"action_summary": "增強輕柔語音可聽性", "parameters": {"G50_speech_frequencies_dB": 5, "compression_ratio": 2.2, "expansion_threshold_dB": 35}, "clinical_notes": "區分 '聽不到小聲' (#5/#78) 與 '小聲太吵' (#4) 至關重要。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="太刺耳，轉小聽不清",
        scenario_id="SC-02",
        problem_id="#36",
        reasoning="高頻過量會造成尖銳感；依高頻增益調整與適應期降頻策略降低不適。",
        adjustment={"action_summary": "平衡舒適度與清晰度：降低大音量高頻增益", "parameters": {"G80_high_freq_dB": -4, "G50_high_freq_dB": 0, "frequency_lowering": "on", "treble_reduction": "moderate"}, "clinical_notes": "舒適度優先 (Rule #36)，但需保留語音線索。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="開大聲音太刺耳，轉小後在餐廳又聽不清朋友說話。",
        scenario_id="SC-02",
        problem_id="#36",
        reasoning="高頻過量會造成尖銳感；依高頻增益調整與適應期降頻策略降低不適。",
        adjustment={"action_summary": "平衡舒適度與清晰度：降低大音量高頻增益", "parameters": {"G80_high_freq_dB": -4, "G50_high_freq_dB": 0, "frequency_lowering": "on", "treble_reduction": "moderate"}, "clinical_notes": "舒適度優先 (Rule #36)，但需保留語音線索。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="我發現助聽器的音量很難平衡：開得大聲時，聲音尖銳刺耳如鐵罐；但若調小聲，在餐廳這種吵雜環境就完全聽不清朋友談話內容。",
        scenario_id="SC-02",
        problem_id="#36",
        reasoning="高頻過量會造成尖銳感；依高頻增益調整與適應期降頻策略降低不適。",
        adjustment={"action_summary": "平衡舒適度與清晰度：降低大音量高頻增益", "parameters": {"G80_high_freq_dB": -4, "G50_high_freq_dB": 0, "frequency_lowering": "on", "treble_reduction": "moderate"}, "clinical_notes": "舒適度優先 (Rule #36)，但需保留語音線索。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="聚餐吵雜，難辨人聲。",
        scenario_id="SC-07",
        problem_id="#37",
        reasoning="依 NAL-NL2 以語音清晰度為優先；噪音環境需降低低頻以減少上行遮蔽，並搭配方向性與降噪。",
        adjustment={"action_summary": "開啟派對模式：360度語音偵測", "parameters": {"program": "speech_in_loud_noise", "directionality_mode": "adaptive_spatial", "speech_enhancement_level": 5, "noise_reduction_level": 4}, "clinical_notes": "多重流動聲源環境 (SC-07) 需啟用空間語音追蹤功能，而非單純的前方聚焦 (SC-02)。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="公司聚餐聲音很雜，大家又走來走去，根本聽不清誰在叫我。",
        scenario_id="SC-07",
        problem_id="#37",
        reasoning="依 NAL-NL2 以語音清晰度為優先；噪音環境需降低低頻以減少上行遮蔽，並搭配方向性與降噪。",
        adjustment={"action_summary": "開啟派對模式：360度語音偵測", "parameters": {"program": "speech_in_loud_noise", "directionality_mode": "adaptive_spatial", "speech_enhancement_level": 5, "noise_reduction_level": 4}, "clinical_notes": "多重流動聲源環境 (SC-07) 需啟用空間語音追蹤功能，而非單純的前方聚焦 (SC-02)。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="在公司聚餐時，現場人員頻繁走動且多組對話同時進行，嘈雜的背景音讓我難以過濾，完全聽不清楚到底誰在叫我。",
        scenario_id="SC-07",
        problem_id="#37",
        reasoning="依 NAL-NL2 以語音清晰度為優先；噪音環境需降低低頻以減少上行遮蔽，並搭配方向性與降噪。",
        adjustment={"action_summary": "開啟派對模式：360度語音偵測", "parameters": {"program": "speech_in_loud_noise", "directionality_mode": "adaptive_spatial", "speech_enhancement_level": 5, "noise_reduction_level": 4}, "clinical_notes": "多重流動聲源環境 (SC-07) 需啟用空間語音追蹤功能，而非單純的前方聚焦 (SC-02)。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="看戲音量不穩，耳朵疲憊。",
        scenario_id="SC-14",
        problem_id="#19",
        reasoning="符合 AAA 緊急舒適原則：優先下調 MPO 3-5 dB，必要時降低整體增益並最大化降噪。 劇院聲音動態範圍大。",
        adjustment={"action_summary": "增加壓縮比以改善動態範圍舒適度", "parameters": {"compression_ratio_increase": 0.5, "MPO_change_dB": -4, "G80_all_channels_dB": -3, "attack_time_ms": 10}, "clinical_notes": "劇院環境 (SC-14) 的動態範圍常導致舒適度問題 (#19)，需透過壓縮處理而非單純降噪。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="每次看戲劇，聲音忽大忽小，耳朵壓力大又不舒服，真累。",
        scenario_id="SC-14",
        problem_id="#19",
        reasoning="符合 AAA 緊急舒適原則：優先下調 MPO 3-5 dB，必要時降低整體增益並最大化降噪。 劇院聲音動態範圍大。",
        adjustment={"action_summary": "增加壓縮比以改善動態範圍舒適度", "parameters": {"compression_ratio_increase": 0.5, "MPO_change_dB": -4, "G80_all_channels_dB": -3, "attack_time_ms": 10}, "clinical_notes": "劇院環境 (SC-14) 的動態範圍常導致舒適度問題 (#19)，需透過壓縮處理而非單純降噪。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="欣賞戲劇表演時，聲音忽大忽小的變化，常讓我的耳朵感到巨大壓力與不適，並因此感到身心俱疲。",
        scenario_id="SC-14",
        problem_id="#19",
        reasoning="符合 AAA 緊急舒適原則：優先下調 MPO 3-5 dB，必要時降低整體增益並最大化降噪。 劇院聲音動態範圍大。",
        adjustment={"action_summary": "增加壓縮比以改善動態範圍舒適度", "parameters": {"compression_ratio_increase": 0.5, "MPO_change_dB": -4, "G80_all_channels_dB": -3, "attack_time_ms": 10}, "clinical_notes": "劇院環境 (SC-14) 的動態範圍常導致舒適度問題 (#19)，需透過壓縮處理而非單純降噪。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="火車低頻隆隆聲吵死。",
        scenario_id="SC-23",
        problem_id="#28",
        reasoning="穩態噪音以低頻抑制為主，避免低頻遮蔽其他聲音。",
        adjustment={"action_summary": "強效抑制交通噪音", "parameters": {"noise_reduction_level": 5, "transient_noise_reduction": "medium", "G65_low_freq_dB": -6, "speech_enhancement": "off"}, "clinical_notes": "當明確指出低頻噪音源 (如火車隆隆聲) 且無語音需求時，歸類為 #28 並針對該頻譜進行抑制。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="火車低頻轟轟聲一直響，吵到其他聲音都聽不見了。",
        scenario_id="SC-23",
        problem_id="#28",
        reasoning="穩態噪音以低頻抑制為主，避免低頻遮蔽其他聲音。",
        adjustment={"action_summary": "強效抑制交通噪音", "parameters": {"noise_reduction_level": 5, "transient_noise_reduction": "medium", "G65_low_freq_dB": -6, "speech_enhancement": "off"}, "clinical_notes": "當明確指出低頻噪音源 (如火車隆隆聲) 且無語音需求時，歸類為 #28 並針對該頻譜進行抑制。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="搭乘火車時，那種持續性的低頻隆隆噪音實在太過強烈，完全蓋過了周遭所有聲音，讓我感到非常刺耳不適。",
        scenario_id="SC-23",
        problem_id="#28",
        reasoning="穩態噪音以低頻抑制為主，避免低頻遮蔽其他聲音。",
        adjustment={"action_summary": "強效抑制交通噪音", "parameters": {"noise_reduction_level": 5, "transient_noise_reduction": "medium", "G65_low_freq_dB": -6, "speech_enhancement": "off"}, "clinical_notes": "當明確指出低頻噪音源 (如火車隆隆聲) 且無語音需求時，歸類為 #28 並針對該頻譜進行抑制。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="處長輕聲，難聽清。",
        scenario_id="SC-01",
        problem_id="#5",
        reasoning="依 G50 與 WDRC 原則提升輕聲語音可聽度，避免與 #4 混淆。",
        adjustment={"action_summary": "工作會議模式：聚焦說話者", "parameters": {"program": "program_1", "directionality_mode": "narrow_front", "G50_speech_frequencies_dB": 4, "noise_reduction_level": 2}, "clinical_notes": "一對一工作溝通歸類為 SC-01，以獲得最佳信噪比。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="跟處長討論時，他聲音太小，我聽得很辛苦。",
        scenario_id="SC-01",
        problem_id="#5",
        reasoning="依 G50 與 WDRC 原則提升輕聲語音可聽度，避免與 #4 混淆。",
        adjustment={"action_summary": "工作會議模式：聚焦說話者", "parameters": {"program": "program_1", "directionality_mode": "narrow_front", "G50_speech_frequencies_dB": 4, "noise_reduction_level": 2}, "clinical_notes": "一對一工作溝通歸類為 SC-01，以獲得最佳信噪比。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="在我的安靜辦公室裡，跟處長討論專案時，他講話聲音實在太輕了，害我聽得很吃力。",
        scenario_id="SC-01",
        problem_id="#5",
        reasoning="依 G50 與 WDRC 原則提升輕聲語音可聽度，避免與 #4 混淆。",
        adjustment={"action_summary": "工作會議模式：聚焦說話者", "parameters": {"program": "program_1", "directionality_mode": "narrow_front", "G50_speech_frequencies_dB": 4, "noise_reduction_level": 2}, "clinical_notes": "一對一工作溝通歸類為 SC-01，以獲得最佳信噪比。"}
    ).with_inputs("user_input"),

]
