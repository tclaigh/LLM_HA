import dspy

# DSPy Few-Shot Examples for Hearing Aid Voice Tuning
# Based on CoSS (Common Sound Scenarios) and Bennett's Problem List

trainset = [
    # Example 1: SC-02 + #37 (Restaurant noise)
    dspy.Example(
        user_input="這餐廳太吵了，我完全聽不清楚對面朋友在說什麼，背景的盤子聲也很刺耳。",
        scenario_id="SC-02",
        problem_id="#37",
        reasoning="""1. 場景識別 (Environment): 餐廳環境，多重噪音源（人聲、餐具碰撞），歸類為 SC-02（吵雜環境一對一對話）。
2. 問題診斷 (Diagnosis): 背景噪音遮蔽語音，SNR 嚴重不足，導致語音清晰度下降。盤子碰撞聲屬於瞬態高頻噪音。對應 Bennett #37 (Speech in Noise)。
3. 聽力學策略 (Strategy): 依據 AAA Best Practice，需最大化 SNR：啟用窄波束方向性 (Narrow Beamforming) 聚焦前方說話者、提升降噪等級、啟用脈衝噪音抑制處理餐具瞬態噪音。
4. 參數動作 (Action): NR=5, Directionality=adaptive_narrow, 低頻增益 -3dB 以減少環境噪音遮蔽，啟用 Impulse NR。""",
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
        reasoning="""1. 場景識別 (Environment): 車內環境 (SC-03)，持續性低頻引擎噪音，說話者位於後方。
2. 問題診斷 (Diagnosis): 引擎低頻隆隆聲降低 SNR，且語音來源在使用者後方，標準前方指向性會遮蔽後座語音。對應 Bennett #51 (Transport Speech)。
3. 聽力學策略 (Strategy): 需平衡安全性與溝通需求。切換至全向性 (Omnidirectional) 或專用車內程式以接收後方語音，同時針對低頻引擎噪音進行頻譜抑制。
4. 參數動作 (Action): Directionality=omni, 低頻增益 -5dB 抑制引擎噪音, NR=3, 啟用語音增強。""",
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
        reasoning="""1. 場景識別 (Environment): 戶外行走環境 (SC-11)，強風噪音，同時進行電話通話。
2. 問題診斷 (Diagnosis): 風噪主要集中在低頻段 (<500Hz)，嚴重影響麥克風拾音品質，甚至造成使用者頭痛 (Physical Discomfort)。對應 Bennett #76 (Wind Noise)。
3. 聽力學策略 (Strategy): 最大化風噪抑制功能 (Wind Block/Guard)，降低低頻增益。若使用串流通話，確保 Phone Program 偏重電話音訊混音比例。
4. 參數動作 (Action): Wind NR=max, 低頻增益 -4dB, Mic Mode=wind_guard, NR=4。""",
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
        reasoning="""1. 場景識別 (Environment): 現場演唱會 (SC-15)，高音壓、寬動態範圍的音樂環境。
2. 問題診斷 (Diagnosis): 「破破的」指輸入信號超過助聽器處理上限，產生峰值削切 (Peak Clipping) 或過度壓縮失真。「大聲到不舒服」顯示 MPO 或整體增益設定過高。對應 Bennett #11 (Distortion)。
3. 聽力學策略 (Strategy): 切換音樂程式 (Music Program)，使用線性處理 (Linear Processing, CR≈1.0) 以保留音樂動態。關閉降噪、回授抑制與頻率壓縮等會破壞音樂信號的自動功能。
4. 參數動作 (Action): Program=music, CR=1.0, Feedback Cancel=1(最低), 整體增益 -2dB, 關閉 Freq Lowering 與 NR。""",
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
        reasoning="""1. 場景識別 (Environment): 安靜居家環境 (SC-22)，無顯著噪音源，使用者在閱讀。
2. 問題診斷 (Diagnosis): 時鐘滴答聲、冰箱嗡嗡聲為微弱持續性機械音，正常人通常不會注意。使用者抱怨「大到無法專心」，說明低音量增益 (G50) 或 Expansion 設定不當，導致這些微弱聲音被過度放大。對應 Bennett #4 (Soft Sounds Too Loud)。關鍵字陷阱：這裡的「大到」≠ #19 (整體太大聲)，而是安靜環境中微弱音被放大。
3. 聽力學策略 (Strategy): 增加 Expansion Threshold 與 Expansion Ratio，讓助聽器抑制低於語音層級的微弱聲音。同時降低 G50 (低音量增益) 以減少安靜環境中的過度放大。
4. 參數動作 (Action): Expansion Threshold=45dB, Expansion Ratio=2.0, G50 全頻 -3dB, 低頻增益 -2dB。""",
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
        reasoning="""1. 場景識別 (Environment): 使用者與孫女對話，屬於與兒童互動情境，歸類為 SC-04（與兒童對話）。
2. 問題診斷 (Diagnosis): 「尖 / 刺耳 / 金屬聲」是典型的高頻增益過大 (Excessive High Freq Gain) 症狀。兒童聲音基頻較高（250-400Hz），諧波能量集中於 2kHz-6kHz，過度放大導致 Tinny/Sharp 感。對應 Bennett #36 (Sound Quality)。
3. 聽力學策略 (Strategy): 降低 2kHz-6kHz 頻段增益，考慮啟用頻率壓縮 (Frequency Lowering) 以保留高頻語音線索但避免刺耳。新用戶可能需要 2-4 週的適應期。
4. 參數動作 (Action): G65 2kHz -3dB, 4kHz -4dB, 6kHz -5dB，啟用 Treble Reduction。""",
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
        reasoning="""1. 場景識別 (Environment): 使用者在家中安靜環境接電話，歸類為 SC-10（安靜環境中的電話通話）。
2. 問題診斷 (Diagnosis): 安靜環境中電話仍聽不清楚，可能是電話頻寬限制（300Hz-3.4kHz）或聲耦合 (Acoustic Coupling) 效率不佳。對應 Bennett #10 (Telephone Quality)。需排除 Feedback 問題。
3. 聽力學策略 (Strategy): 優先建議使用 Telecoil 或 Bluetooth 串流繞過聲耦合問題。若僅能使用聲學模式，需提升語音頻率增益 (1kHz-3kHz) 並啟用電話偵測程式。
4. 參數動作 (Action): 啟用 Phone 程式，G65 1kHz +2dB, 2kHz +3dB，NR=2，開啟聲學電話偵測。""",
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
        reasoning="""1. 場景識別 (Environment): 使用者在使用吸塵器，屬於高音壓家電噪音環境，歸類為 SC-20（嘈雜/大聲環境）。
2. 問題診斷 (Diagnosis): 吸塵器噪音導致「受不了 / 必須拿下助聽器」，屬於持續性大音量造成的物理不適。對應 Bennett #19 (Sounds Too Loud / Painful)。關鍵字陷阱：這是持續性大聲 (#19)，非突發嚇一跳 (#2)。
3. 聽力學策略 (Strategy): 依據 AAA 緊急舒適指引，需降低 MPO 確保不超過 UCL，同時增加壓縮比讓大音量輸入被有效壓縮。加速 Attack Time 使壓縮器更快響應。
4. 參數動作 (Action): MPO -5dB, G80 全頻 -3dB, CR 增加 0.3, NR=5, Attack Time=5ms。""",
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
        reasoning="""1. 場景識別 (Environment): 使用者在家與太太聊天，安靜環境一對一對話，歸類為 SC-01。
2. 問題診斷 (Diagnosis): 「左耳比右耳清楚 / 不平衡」是典型的雙耳增益不匹配 (Binaural Gain Mismatch) 問題。可能原因：處方增益不均、耳模密封度差異、或聽力不對稱未正確補償。對應 Bennett #26 (Binaural Balance)。
3. 聽力學策略 (Strategy): 需進行雙耳響度平衡測試 (Binaural Loudness Balancing)。軟體層面可先嘗試增加較弱側（右耳）的增益。確認 Binaural Sync 功能已啟用。
4. 參數動作 (Action): 右耳增益 +2dB，左耳維持不變，開啟雙耳同步。""",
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
        reasoning="""1. 場景識別 (Environment): 使用者全家吃飯，屬於群體對話情境，且有不同距離的說話者，歸類為 SC-06（群體對話）。
2. 問題診斷 (Diagnosis): 近距離語音聽得見但遠距離（廚房女兒喊叫）聽不到，是典型的遠距語音不可聽度 (Distance Speech Inaudibility) 問題。可能因方向性麥克風過度抑制側面/後方信號，或 Expansion 閾值過高。對應 Bennett #78 (Distance Speech)。
3. 聽力學策略 (Strategy): 增加低音量增益 (G50) 以提升遠距微弱語音的可聽性，降低 Expansion Ratio 讓更多微弱信號通過，切換至全向性模式以接收各方向聲源。
4. 參數動作 (Action): G50 全頻 +3dB, Expansion Ratio=1.2, 方向性切換至 Omnidirectional。""",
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
        reasoning="""1. 場景識別 (Environment): 使用者在看電視，歸類為 SC-16（電視聆聽）。
2. 問題診斷 (Diagnosis): 背景音樂蓋過演員對白，且與耳機體驗比較感覺差距大，屬於電視語音清晰度不足問題。混合音源中語音 SNR 不佳。對應 Bennett #8 (TV Quality)。
3. 聽力學策略 (Strategy): 最佳方案為使用 TV Streamer 配件直接串流音訊。若僅能聲學聆聽，需提升語音頻率 (1kHz-2kHz) 增益並降低低頻（背景音樂/音效）。
4. 參數動作 (Action): 啟用 TV 程式，G65 1kHz +3dB, 2kHz +4dB, 低頻 -3dB, NR=2。""",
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
        reasoning="""1. 場景識別 (Environment): 使用者在教堂做禮拜，大空間且回音嚴重，歸類為 SC-05（大型迴響空間）。
2. 問題診斷 (Diagnosis): 「回音很重 / 聲音糊成一團」是典型的混響 (Reverberation) 導致語音清晰度下降。RT60 過長使得直接聲被反射聲遮蔽。對應 Bennett #37 (Speech in Noise)。關鍵字陷阱：回音環境歸 #37 而非 #5。
3. 聽力學策略 (Strategy): 降低低頻增益以減少混響能量（混響主要集中於低頻），啟用窄波束方向性聚焦前方講者，開啟空間噪音管理。
4. 參數動作 (Action): NR=5, 方向性=adaptive_narrow, 低頻 -3dB, 開啟脈衝噪音抑制與空間噪音管理。""",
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
        reasoning="""1. 場景識別 (Environment): 使用者在雞尾酒會，多人同時交談且有笑聲，歸類為 SC-07（雞尾酒會/派對/群體對話）。
2. 問題診斷 (Diagnosis): 「完全無法專注聽朋友」是經典的雞尾酒會效應 (Cocktail Party Effect)，多重競爭語音源導致 SNR 極差。對應 Bennett #37 (Speech in Noise)。
3. 聽力學策略 (Strategy): 最大化語音增強與降噪。使用自適應窄波束方向性聚焦目標說話者，啟用空間噪音管理以追蹤流動語音源。
4. 參數動作 (Action): NR=5, 方向性=adaptive_narrow, 低頻 -3dB, 開啟脈衝噪音抑制與空間噪音管理。""",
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
        reasoning="""1. 場景識別 (Environment): 使用者在火車上與朋友群體聊天，屬於交通工具中的群體對話，歸類為 SC-08（交通工具中的對話）。
2. 問題診斷 (Diagnosis): 火車行進噪音嚴重影響對話，使用者目標是「聊天」而非單純降噪。雖有背景噪音 (#28)，但因涉及溝通需求，臨床優先歸類為 Bennett #37 (Speech in Noise)。關鍵字陷阱：「吵」+ 有對話需求 → #37 優先於 #28。
3. 聽力學策略 (Strategy): 強效降噪結合語音增強。使用分離式自適應方向性 (Split Adaptive) 前方聚焦說話者、後方抑制噪音。降低低頻以抑制火車引擎隆隆聲。
4. 參數動作 (Action): NR=5, Speech Enhancement=4, 方向性=split_adaptive, 低頻 -5dB, 瞬態噪音抑制=high。""",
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
        reasoning="""1. 場景識別 (Environment): 使用者在幼兒園，被大量兒童尖叫聲包圍，歸類為 SC-09（兒童遊戲區/幼兒園）。
2. 問題診斷 (Diagnosis): 兒童尖叫的高頻峰值聲壓極高（可達 100+ dB SPL），導致「耳朵很痛」的物理不適。對應 Bennett #19 (Sounds Too Loud / Painful)。關鍵區分：這是持續性高音壓環境的整體不適 (#19)，非單次突發嚇一跳 (#2)。
3. 聽力學策略 (Strategy): 依據 AAA 緊急舒適指引，降低 MPO 確保不超過 UCL。加強瞬態噪音抑制 (SoundRelax) 處理尖叫峰值。加速 Attack Time 提升壓縮反應速度。
4. 參數動作 (Action): MPO -5dB, G80 全頻 -3dB, CR 增加 0.3, NR=5, Attack Time=5ms。""",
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
        reasoning="""1. 場景識別 (Environment): 使用者在開視訊會議，透過電腦喭叭聽取不同距離的同事語音，歸類為 SC-12（視訊會議）。
2. 問題診斷 (Diagnosis): 部分同事清楚但離麥克風遠的聽不到，是音量差異導致的輕柔語音不可聽 (Soft Speech Inaudibility)。雖然距離是原因，但知覺上的問題是「聲音太小」。對應 Bennett #5 (Specific Person / Soft Speech)。
3. 聽力學策略 (Strategy): 增加壓縮比 (WDRC) 以縮小音量差異，提升低音量語音增益 (G50)，啟用語音增強。
4. 參數動作 (Action): CR=2.5, G50 語音頻率 +5dB, 啟用 Speech Enhancement 與自適應方向性。""",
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
        reasoning="""1. 場景識別 (Environment): 使用者在聽演講，講者站得較遠，歸類為 SC-13（演講/課堂環境）。
2. 問題診斷 (Diagnosis): 雖有麥克風但仍聽不清，距離是主要因素，麥克風音質可能不佳且室內可能有混響。對應 Bennett #75 (Auditorium/Lecture)。
3. 聽力學策略 (Strategy): 最佳方案為使用 Telecoil (T-coil) 接收感應迴路音訊。若無法使用，啟用最大前方聚焦方向性，提升語音頻率增益。考慮 FM 系統或 Remote Mic 配件。
4. 參數動作 (Action): 啟用 Lecture 程式，方向性=narrow_front, NR=3, G65 1kHz +2dB, 2kHz +3dB。""",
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
        reasoning="""1. 場景識別 (Environment): 使用者在看舞台劇，有講話與突然大叫的動態變化，歸類為 SC-14（劇場/表演環境）。
2. 問題診斷 (Diagnosis): 核心投訴是「突然大叫又嚇我一跳」，屬於對突發大聲的驚嚇反應 (Startle Response)。雖然也有「忽大忽小」描述，但關鍵訿是「嚇一跳」。對應 Bennett #2 (Sudden Loud Sound / Startle)。關鍵字陷阱：「突然/嚇一跳」 → #2，非持續性不適 (#19)。
3. 聽力學策略 (Strategy): 優先啟用最強脈衝噪音抑制 (Impulse NR) 處理峰值，同時使用 WDRC 壓縮處理動態範圍。加速 Attack Time 確保壓縮器快速反應。
4. 參數動作 (Action): Impulse NR=max, Attack Time=5ms, CR 增加 0.3, MPO -3dB, Transient NR=high。""",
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
        reasoning="""1. 場景識別 (Environment): 使用者早上聽廣播新聞，歸類為 SC-17（廣播/収音機聆聽）。
2. 問題診斷 (Diagnosis): 「很扁 / 鐵罐裡說話」是典型的 Tinny 音質，表示低頻不足或中高頻過量，導致聲音缺乏溫暖有厚度的感覺。對應 Bennett #36 (Sound Quality)。語義映射：Tinny/扁 → 低頻不足或中高頻過量。
3. 聽力學策略 (Strategy): 可提升低頻增益增加溫暖度，並稍降中高頻峰值。需平衡 Tinny 感與語音清晰度的關係。
4. 參數動作 (Action): G65 2kHz -3dB, 4kHz -4dB, 6kHz -5dB，啟用 Treble Reduction。""",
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
        reasoning="""1. 場景識別 (Environment): 使用者在家放黑膠唱片聽 Hi-Fi 音樂，歸類為 SC-18（音樂聆聽）。
2. 問題診斷 (Diagnosis): 「小提琴高音分叉」是典型的音樂失真 (Music Distortion) 症狀。可能原因：Feedback Cancellation 演算法將持續純音（小提琴）誤判為回授而抑制，或 WDRC 壓縮比過高導致動態失真。對應 Bennett #11 (Music Quality / Distortion)。
3. 聽力學策略 (Strategy): 專用音樂程式 (Music Program) 是關鍵——關閉 Feedback Cancellation、線性化壓縮 (CR≈1.0)、關閉降噪與頻率壓縮，保留音樂動態範圍與細節。
4. 參數動作 (Action): 啟用 Music 程式, CR=1.0, Feedback Cancellation=1, G65 全頻 -2dB, Frequency Lowering=off, NR=0。""",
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
        reasoning="""1. 場景識別 (Environment): 使用者在車內聽音樂，有輪胎滾動噪音，歸類為 SC-19（車內音樂聆聽）。
2. 問題診斷 (Diagnosis): 「輪胎滾動聲音蓋過音樂細節」屬於穩態低頻噪音（路面噪音）遮蔽音樂的問題。對應 Bennett #28 (Unwanted Sounds)。關鍵區分：無語音需求 → #28 非 #37。
3. 聽力學策略 (Strategy): 增加低頻降噪以抑制路面噪音 (Road Rumble)，但盡量保留音樂頻率範圍的清晰度。使用分離式方向性。需平衡降噪與音樂音質。
4. 參數動作 (Action): NR=5, 方向性=split_adaptive, 低頻 -5dB, Transient NR=high。""",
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
        reasoning="""1. 場景識別 (Environment): 使用者走在馬路上，屬於戶外交通環境，歸類為 SC-21（繁忙街道）。
2. 問題診斷 (Diagnosis): 「公車突然按喇叭 / 心臟都要跳出來」是典型的對突發大聲的驚嚇反應 (Startle Response)。對應 Bennett #2 (Sudden Loud Sound)。關鍵字陷阱：「突然/嚇一跳/心臟跳」 → #2，非持續性不適 (#19)。
3. 聽力學策略 (Strategy): 啟用最強的突發脈衝噪音抑制 (Impulse NR)，檢查 MPO 是否設定過高。極短 Attack Time 確保壓縮器立即反應。
4. 參數動作 (Action): Impulse NR=max, MPO -5dB, Attack Time=1ms, Transient NR=max。""",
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
        reasoning="""1. 場景識別 (Environment): 使用者搭火車長途旅行，無特定活動，歸類為 SC-23（交通工具中休息）。
2. 問題診斷 (Diagnosis): 「持續的轟隆聲 / 頭很痛」是典型的聆聽疲勞 (Listening Fatigue) 症狀。持續性噪音暴露導致認知負荷過大，非突發性疼痛。對應 Bennett #53 (Listening Fatigue)。
3. 聽力學策略 (Strategy): 最大化舒適度與噪音抑制。可降低整體增益減少聆聽負擔。啟用 Own Voice Processing 確保自己說話自然。
4. 參數動作 (Action): NR=5, G65 全頻 -2dB, 啟用舒適程式與 Own Voice Processing。""",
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
        reasoning="""1. 場景識別 (Environment): 使用者在海邊散步，戶外自然環境，歸類為 SC-24（戶外/自然環境）。
2. 問題診斷 (Diagnosis): 「風吹過助聽器呼呼叫」是典型的風噪 (Wind Noise) 問題。風流越過麥克風接口產生低頻渦流噪音，遮蔽其他聲音。對應 Bennett #76 (Wind Noise)。
3. 聽力學策略 (Strategy): 最大化風噪阻擋 (Wind Block)，降低低頻增益以減少風噪影響。啟用 Wind Guard 麥克風模式。若使用開放式耳塞，風噪阻擋效果可能有限。
4. 參數動作 (Action): Wind NR=max, 低頻 -4dB, 麥克風模式=wind_guard, NR=4。""",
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
        reasoning="""1. 場景識別 (Environment): 使用者在教堂聽牧師講道，大空間且回音重，歸類為 SC-05（大型迴響空間）。
2. 問題診斷 (Diagnosis): 「回音很重 / 聲音糊在一起」是混響 (Reverberation) 導致語音清晰度下降。歸類為 Bennett #37 (Speech in Noise)。關鍵字陷阱：回音/糊 = 環境問題 (#37)，非個人聲音特徵問題 (#5)。
3. 聽力學策略 (Strategy): 削減低頻以減少混響遮蔽。啟用固定方向性聚焦前方講壇。
4. 參數動作 (Action): 低頻 -4dB, NR=3, 方向性=fixed_directional。""",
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
        reasoning="""1. 場景識別 (Environment): 使用者在安靜房間，歸類為 SC-22（安靜環境）。
2. 問題診斷 (Diagnosis): 「安靜房間 / 冰箱嗡嗡聲很明顯」是典型的微弱持續性機械音被過度放大。對應 Bennett #4 (Soft Sounds Too Loud)。關鍵字陷阱：「安靜環境 + 機械聲吵」= #4，非「嘈雜環境噪音」= #28。
3. 聽力學策略 (Strategy): 增加 Expansion 閾值讓助聽器抑制低於語音層級的微弱聲音。降低 G50 低頻增益以減少低頻機械音放大。
4. 參數動作 (Action): Expansion Threshold=50dB, G50 低頻 -5dB。""",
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
        reasoning="""1. 場景識別 (Environment): 使用者在「大型派對」，「幾百人」同時講話，明確屬於大型群體社交場合，歸類為 SC-07（派對/群體對話），非 SC-02（餐廳一對一）。
2. 問題診斷 (Diagnosis): 「完全聽不清朋友們」屬於極端噪音中的語音理解困難。對應 Bennett #37 (Speech in Noise)。
3. 聽力學策略 (Strategy): 最大化 SNR：啟用最高等級降噪、空間語音追蹤、語音增強。
4. 參數動作 (Action): Speech in Loud Noise 程式, NR=5, 方向性=adaptive_spatial, Speech Enhancement=max。""",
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
        reasoning="""1. 場景識別 (Environment): 使用者在「安靜的小會議室」與老闆「坐在對面」對話。雖然是會議環境，但聲學上屬於安靜環境一對一對話，歸類為 SC-01。
2. 問題診斷 (Diagnosis): 「完全聽不到老闆說什麼」屬於特定人声音清晰度問題。使用者有強烈憤怒情緒。對應 Bennett #5 (Specific Person / Soft Speech)。
3. 聽力學策略 (Strategy): SC-01 優先使用窄波束前方聚焦方向性，而非 SC-06 的全向性會議模式。情緒急迫時應優先處理可聽度。
4. 參數動作 (Action): NR=5, 方向性=narrow_front, 低頻 -3dB, Impulse NR=on, Spatial NR=off（一對一不需要）。""",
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
        reasoning="""1. 場景識別 (Environment): 輸入極短且帶有強烈負面情緒（痛苦/拒絕），觸發緊急舒適規則，歸類為 Global。
2. 問題診斷 (Diagnosis): 「爛透了 / 耳朵很痛 / 不想戴」含有疼痛指標與極端拒絕。對應 Bennett #19 (Sounds Too Loud / Painful)。緊急舒適規則：當使用者表達疼痛時，無論技術分析結果如何，必須優先降低音量。
3. 聽力學策略 (Strategy): 依據 AAA 緊急舒適指引，立即降低 MPO 與大音量增益，確保使用者不會因疼痛而拒絕配戴。
4. 參數動作 (Action): MPO -5dB, G80 全頻 -3dB, CR 增加 0.3, NR=5, Attack Time=5ms。""",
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
        reasoning="""1. 場景識別 (Environment): 輸入極短且高度負面 ('Terrible')，觸發緊急舒適規則，歸類為 Global。
2. 問題診斷 (Diagnosis): 英文短輸入 (≤5 words) 且極端負面情緒，強制對應 Bennett #19 (Too Loud / Painful) 以立即紓解不適。
3. 聽力學策略 (Strategy): 緊急舒適模式：立即降低 MPO 與大音量增益，最大化降噪。
4. 參數動作 (Action): MPO -5dB, G80 全頻 -3dB, CR 增加 0.3, NR=5, Attack Time=5ms。""",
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
        reasoning="""1. 場景識別 (Environment): 使用者走在路上，屬於戶外交通環境，歸類為 SC-21（繁忙街道）。
2. 問題診斷 (Diagnosis): 「突然卡車按喇叭 / 整個人跳起來 / 心臟都要停了」是典型的驚嚇反應。對應 Bennett #2 (Sudden Loud Sound)。關鍵字陷阱：「突然 + 嚇一跳」 → #2，非 #19。雖然聲音「大到」，但核心反應是 startle。
3. 聽力學策略 (Strategy): 最強脈衝噪音抑制處理突發峰值，而非單純降低整體增益 (#19)。極短 Attack Time 確保立即反應。
4. 參數動作 (Action): Impulse NR=max, Attack Time=1ms, Transient NR=max, MPO -3dB。""",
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
        reasoning="""1. 場景識別 (Environment): 使用者在安靜房間與太太對話，歸類為 SC-01（安靜環境一對一對話）。
2. 問題診斷 (Diagnosis): 「太太說話比較小聲 / 聽不清楚 / 要請她重複」是輕柔語音不可聽 (Soft Speech Inaudibility)。對應 Bennett #5 (Specific Person / Soft Speech)。關鍵字陷阱：「小聲」= 聽不到 (#5)，非「小聲太吵」(#4)。
3. 聽力學策略 (Strategy): 增加低音量語音增益 (G50)，提高壓縮比以擴大動態範圍，降低 Expansion 閾值讓更多微弱信號通過。
4. 參數動作 (Action): G50 語音頻率 +5dB, CR=2.2, Expansion Threshold=35dB。""",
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
        reasoning="""1. 場景識別 (Environment): 使用者描述「餐廳」環境，歸類為 SC-02（吵雜環境一對一對話）。
2. 問題診斷 (Diagnosis): 使用者有衝突需求：「尖/刺」(#36 Sound Quality) 且「餐廳聽不清」(#37)。降低高頻可修復 #36 但傷害 #37。優先歸類：物理不適 (#36) 會導致使用者拒絕配戴，必須優先處理。對應 Bennett #36。
3. 聽力學策略 (Strategy): 折衷策略：降低大音量 (G80) 高頻增益改善舒適度，但保留小音量 (G50) 高頻增益以維持語音清晰度。使用頻率壓縮 (Frequency Lowering)。
4. 參數動作 (Action): G80 高頻 -4dB, G50 高頻 不變, Frequency Lowering=on, Treble Reduction=moderate。""",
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
        reasoning="""1. 場景識別 (Environment): 使用者在「公司聚餐」，「走來走去聊天」且「一堆人同時講話」，屬於多人流動社交場合，歸類為 SC-07（派對/群體對話）。區分：「走來走去」（動態聲源）= SC-07，「固定對面」= SC-02。
2. 問題診斷 (Diagnosis): 「聽不清誰在叫我」屬於嘈雜環境中的語音理解困難。對應 Bennett #37 (Speech in Noise)。
3. 聽力學策略 (Strategy): 使用空間語音取消和「噪音中語音」程式。SC-07 多重流動聲源需啟用空間語音追蹤，而非 SC-02 的單純前方聚焦。
4. 參數動作 (Action): Speech in Loud Noise 程式, 方向性=adaptive_spatial, Speech Enhancement=5, NR=4。""",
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
        reasoning="""1. 場景識別 (Environment): 使用者在看戲劇表演，有忽大忽小的動態聲音，歸類為 SC-14（劇場/表演環境）。
2. 問題診斷 (Diagnosis): 「忽大忽小 / 不舒服 / 耳朵壓力大 / 很累」是持續性耽受度問題，與 #2 (Startle) 的立即驚嚇反應不同。對應 Bennett #19 (Sounds Too Loud)。關鍵區分：「累/壓力/持續不適」= #19，「突然嚇一跳」= #2。
3. 聽力學策略 (Strategy): 增加 WDRC 壓縮比以壓縮動態範圍，降低 MPO。與 #2 不同，此處需的是刺壓縮而非脈衝抑制。
4. 參數動作 (Action): CR 增加 0.5, MPO -4dB, G80 全頻 -3dB, Attack Time=10ms。""",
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
        reasoning="""1. 場景識別 (Environment): 使用者坐火車，歸類為 SC-23（交通工具中）。
2. 問題診斷 (Diagnosis): 「低頻隆隆聲一直在響 / 蓋過所有聲音 / 太吵」明確指出低頻噪音源且無語音或疲勞描述。對應 Bennett #28 (Unwanted Sounds)。關鍵區分：無語音需求 → #28；若有對話需求 → #37；若有疲勞描述 → #53。
3. 聽力學策略 (Strategy): 針對低頻噪音頻譜進行抑制。不需啟用語音增強（無對話需求）。
4. 參數動作 (Action): NR=5, Transient NR=medium, 低頻 -6dB, Speech Enhancement=off。""",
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
        reasoning="""1. 場景識別 (Environment): 使用者在「安靜個人辦公室」與「處長」一對一討論，聲學場景屬於安靜環境一對一對話，歸類為 SC-01。雖為工作環境，但最佳策略是 SC-01 而非 SC-06。
2. 問題診斷 (Diagnosis): 「講話很小聲 / 聽得很吃力」屬於特定人声音太小的問題。對應 Bennett #5 (Specific Person / Soft Speech)。
3. 聽力學策略 (Strategy): 使用窄波束前方聚焦方向性 (Narrow Front) 以獲得最佳 SNR，提升低音量語音增益。一對一安靜環境不需要群體空間感知 (SC-06)。
4. 參數動作 (Action): 基本程式 (Program 1), 方向性=narrow_front, G50 語音頻率 +4dB, NR=2。""",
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

    # ============================================================================
    # 語義映射範例組 (Semantic Mapping Examples)
    # 專門處理主觀形容詞的對應，建立向量空間中的語義橋樑
    # ============================================================================

    # Example 38: 語義映射 - "悶悶的 / 糊糊的" (Muddy/Muffled)
    dspy.Example(
        user_input="戴助聽器聽人說話，聲音悶悶的，好像隔了一層布，不夠清楚。",
        scenario_id="SC-01",
        problem_id="#36",
        reasoning="""1. 場景識別 (Environment): 使用者提到「聽人說話」，屬於一對一對話情境，歸類為 SC-01（安靜環境一對一對話）。
2. 問題診斷 (Diagnosis): 「悶悶的 / 隔了一層布」是典型的高頻增益不足 (Lack of High Freq Gain) 症狀。高頻語音線索（如 /s/, /f/, /th/）被遮蔽，導致語音清晰度下降。對應 Bennett #36 (Sound Quality)。語義映射：Muddy/Muffled → 高頻增益不足。關鍵字陷阱：「不夠清楚」≠ #5 (Specific Person)，因為問題在於音質而非說話者音量。
3. 聽力學策略 (Strategy): 依據 NAL-NL2，需檢查 2kHz-6kHz 頻段的增益是否達到處方目標。若為新用戶適應問題，可分階段提升。需排除通氣孔 (Vent) 過小造成的堵耳效應。
4. 參數動作 (Action): 提升高頻增益 (G65 2kHz-6kHz +2~4dB)，確認通氣孔尺寸適當。""",
        adjustment={
            "action_summary": "提升高頻增益以改善語音清晰度",
            "parameters": {
                "G65_2kHz_dB": 2,
                "G65_4kHz_dB": 3,
                "G65_6kHz_dB": 4,
                "vent_check": "recommend"
            },
            "clinical_notes": "「悶悶的」通常對應高頻增益不足。需確認 REM (Real Ear Measurement) 是否達標。"
        }
    ).with_inputs("user_input"),

    # Example 39: 語義映射 - "空空的 / 桶子裡" (Hollow/Barrel) - 堵耳效應
    dspy.Example(
        user_input="我自己講話的時候，聲音聽起來空空的，好像在桶子裡說話一樣，很不舒服。",
        scenario_id="SC-01",
        problem_id="#20",
        reasoning="""1. 場景識別 (Environment): 使用者描述「自己講話」時感受異常，隱含一對一對話情境，歸類為 SC-01。
2. 問題診斷 (Diagnosis): 「空空的 / 桶子裡」加上「自己講話」，是典型的堵耳效應 (Occlusion Effect)。耳模或耳塞過於密封，低頻骨導聲能被困在耳道中放大，導致自己的聲音聽起來異常。對應 Bennett #20 (Own Voice Sounds Odd/Unnatural)。語義映射：Hollow/Barrel + 自己講話 → Occlusion Effect → #20。
3. 聽力學策略 (Strategy): 首選處理方式是增加通氣孔尺寸或改用開放式耳塞 (Open Dome)。若物理改變不可行，可降低 1kHz 以下的增益作為軟體補償。
4. 參數動作 (Action): 降低低頻增益 (G65 250Hz-1kHz -3~5dB)，建議臨床檢查耳模密封度。""",
        adjustment={
            "action_summary": "降低低頻增益以減輕堵耳效應",
            "parameters": {
                "G65_250Hz_dB": -5,
                "G65_500Hz_dB": -4,
                "G65_1kHz_dB": -2,
                "occlusion_management": "on"
            },
            "clinical_notes": "堵耳效應 (Occlusion) 最佳解法是增大通氣孔。軟體補償僅為暫時措施。"
        }
    ).with_inputs("user_input"),

    # Example 40: 語義映射 - "薄薄的" (Thin) - 低頻不足
    dspy.Example(
        user_input="聽音樂的時候覺得聲音薄薄的，沒有厚度，低音都不見了。",
        scenario_id="SC-18",
        problem_id="#11",
        reasoning="""1. 場景識別 (Environment): 使用者在聽音樂 (SC-18)，描述整體音質缺乏厚度。
2. 問題診斷 (Diagnosis): 「薄薄的 / 沒有厚度 / 低音不見了」指向低頻增益不足 (Lack of Low Freq Gain)。在音樂聆聽情境中，音質問題歸類為 Bennett #11 (Music Quality/Distortion)。語義映射：Thin → 低頻不足，與 Tinny/Sharp 雖在向量空間接近但方向不同——Thin 偏向缺少低頻，Tinny 偏向高頻過多。
3. 聽力學策略 (Strategy): 適度增加 250Hz-1kHz 增益以恢復低頻豐富度。但須注意不可過量導致語音遮蔽效應 (Upward Spread of Masking)。音樂模式下可允許較寬的頻率響應，使用線性壓縮保留動態。
4. 參數動作 (Action): 提升低頻增益 (G65 250Hz-1kHz +2~3dB)，啟用音樂模式，CR≈1.2。""",
        adjustment={
            "action_summary": "提升低頻增益以恢復音樂厚度",
            "parameters": {
                "program": "music",
                "G65_250Hz_dB": 3,
                "G65_500Hz_dB": 2,
                "G65_1kHz_dB": 1,
                "compression_ratio": 1.2
            },
            "clinical_notes": "「薄薄的」與「尖銳」不同：前者缺低頻，後者高頻過多。增加低頻時注意語音遮蔽風險。"
        }
    ).with_inputs("user_input"),

    # Example 41: 語義映射 - "破破的 / 裂開" (Distorted/Crackle) - MPO 問題
    dspy.Example(
        user_input="大聲說話或拍手的時候，助聽器發出破破的聲音，像喇叭壞掉一樣。",
        scenario_id="Global",
        problem_id="#11",
        reasoning="""1. 場景識別 (Environment): 使用者描述在大音量輸入（大聲說話、拍手）時出現失真，無特定環境線索，屬於設備整體高音壓問題，歸類為 Global。
2. 問題診斷 (Diagnosis): 「破破的 / 喇叭壞掉」在大聲時出現，是典型的 MPO (Maximum Power Output) 設定過低或峰值削切 (Peak Clipping) 問題。輸入信號超過助聽器處理能力上限時產生非線性失真。對應 Bennett #11 (Distortion)。語義映射：Distorted/Crackle → MPO too low 或 Peak Clipping。
3. 聽力學策略 (Strategy): 依據 AAA 指引，需提高 MPO 但不超過使用者的 UCL (Uncomfortable Loudness Level)。若 MPO 已在安全範圍上限，則改用 WDRC 壓縮來限制峰值而非硬削切。
4. 參數動作 (Action): 提高 MPO (+3~5dB)，降低 G80 增益，確保使用壓縮限幅而非峰值削切。""",
        adjustment={
            "action_summary": "提高 MPO 並改用壓縮限幅以消除失真",
            "parameters": {
                "MPO_change_dB": 3,
                "G80_all_channels_dB": -2,
                "compression_ratio_increase": 0.3,
                "output_limiting": "compression"
            },
            "clinical_notes": "失真通常由 MPO 過低或峰值削切引起。提高 MPO 前須確認未超過 UCL。"
        }
    ).with_inputs("user_input"),

    # ============================================================================
    # 對照範例強化組 (Contrastive Learning Pairs)
    # 針對 Benchmark 失敗的 6 個核心邊界點進行「成對校正」
    # ============================================================================

    # Pair 1: 噪音中的語音 (#37) vs. 單純環境噪音 (#28)
    dspy.Example(
        user_input="火車引擎一直轟隆隆地響，搞得我完全聽不到旁邊朋友在說什麼，太吵了。",
        scenario_id="SC-03",
        problem_id="#37",
        reasoning="""1. 場景識別 (Environment): 火車內部環境，且有明確的對話意圖，歸類為 SC-03 (交通工具中的一對一對話)。
2. 問題診斷 (Diagnosis): 雖然有強烈背景噪音 (#28)，但使用者明確指出「聽不到朋友在說什麼」，表示存在溝通意圖。臨床邏輯中，語音需求優先於單純降噪。對應 Bennett #37 (Speech in Noise)。
3. 聽力學策略 (Strategy): 結合強效降噪與語音增強，使用方向性麥克風聚焦前方。
4. 參數動作 (Action): NR=5, Speech Enhancement=on, 低頻 -4dB。""",
        adjustment={"action_summary": "交通噪音中的語音增強", "parameters": {"noise_reduction_level": 5, "speech_enhancement": "on", "G65_low_freq_dB": -4}, "clinical_notes": "有語音需求時優先選 #37 而非 #28。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="這火車的引擎聲真的很大，在這邊坐久了耳朵很吵，很不舒服。",
        scenario_id="SC-23",
        problem_id="#28",
        reasoning="""1. 場景識別 (Environment): 火車內部環境，且有明確的對話意圖，歸類為 SC-03 (交通工具中的一對一對話)。
2. 問題診斷 (Diagnosis): 使用者抱怨噪音本身導致「耳朵很吵/不舒服」，未提到任何語音或溝通意圖。此時應優先處理環境噪音干擾。對應 Bennett #28 (Unwanted Sounds)。
3. 聽力學策略 (Strategy): 使用強效穩態降噪抑制低頻頻譜。
4. 參數動作 (Action): NR=5, Transient NR=on, 低頻 -6dB。""",
        adjustment={"action_summary": "抑制交通工具穩態噪音", "parameters": {"noise_reduction_level": 5, "G65_low_freq_dB": -6}, "clinical_notes": "無語音需求且無疲勞描述時選 #28。"}
    ).with_inputs("user_input"),

    # Pair 2: 音質悶糊 (#36) vs. 音量太小 (#5)
    dspy.Example(
        user_input="聽人說話感覺聲音悶悶的，好像中間隔了一層毛玻璃，很不清脆。",
        scenario_id="SC-01",
        problem_id="#36",
        reasoning="""1. 場景識別 (Environment): 安靜環境對話 (SC-01)。
2. 問題診斷 (Diagnosis): 「悶悶的/隔了一層處/不清脆」是指音質 (Sound Quality) 發生質變，典型的高頻增益不足。對應 Bennett #36 (Sound Quality)。關鍵字辨析：這是音質「悶」，不是聲音「小」。
3. 聽力學策略 (Strategy): 提升 2kHz 以上的高頻增益。
4. 參數動作 (Action): G65 2k-6k +3dB。""",
        adjustment={"action_summary": "提升高頻增益改善音質悶糊感", "parameters": {"G65_2kHz_dB": 3, "G65_4kHz_dB": 3}, "clinical_notes": "「悶/糊」是音質問題 (#36)，非音量問題 (#5)。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="老婆站在我對面說話小小聲的，我聽得好辛苦，都要猜她在講什麼。",
        scenario_id="SC-01",
        problem_id="#5",
        reasoning="""1. 場景識別 (Environment): 安靜環境對話 (SC-01)。
2. 問題診斷 (Diagnosis): 「小小聲/聽得辛苦/要用猜的」是典型的量能不足導致的可聽度 (Inaudibility) 問題。對應 Bennett #5 (Specific Person / Soft Speech)。
3. 聽力學策略 (Strategy): 提升低音量 (G50) 語音增益。
4. 參數動作 (Action): G50 全頻 +4dB。""",
        adjustment={"action_summary": "提升低音量增益以增強可聽度", "parameters": {"G50_all_channels_dB": 4}, "clinical_notes": "「小聲/聽不到」是能力問題 (#5)，非音質問題 (#36)。"}
    ).with_inputs("user_input"),

    # Pair 3: 固定 1對1 (SC-02) vs. 流動聚會 (SC-07)
    dspy.Example(
        user_input="在吵雜的熱炒店，我朋友就坐在我對面，但我完全聽不到他在說什麼。",
        scenario_id="SC-02",
        problem_id="#37",
        reasoning="""1. 場景識別 (Environment): 雖然環境吵雜，但明確指出「朋友坐在對面」，屬於固定位置的一對一對話，歸類為 SC-02。
2. 問題診斷 (Diagnosis): 噪音下語音清晰度問題 (#37)。
3. 聽力學策略 (Strategy): 啟用適自應窄波束 (Narrow Beamforming) 聚焦前方。
4. 參數動作 (Action): Directionality=adaptive_narrow, NR=5。""",
        adjustment={"action_summary": "聚焦前方說話者", "parameters": {"directionality_mode": "adaptive_narrow", "noise_reduction_level": 5}, "clinical_notes": "對向坐姿明確時選 SC-02。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="這裡聚餐人好多，大家走來走去聊天，聲音有夠吵，我根本分不清誰在說話。",
        scenario_id="SC-07",
        problem_id="#37",
        reasoning="""1. 場景識別 (Environment): 「人好多/走來走去/多人同時聊天」，屬於流動聲源的多人社交場景，歸類為 SC-07。
2. 問題診斷 (Diagnosis): 噪音下語音清晰度問題 (#37)。
3. 聽力學策略 (Strategy): 啟用空間語音追蹤 (Adaptive Spatial) 以接收全方位語音。
4. 參數動作 (Action): Directionality=adaptive_spatial, NR=4。""",
        adjustment={"action_summary": "啟用全方位語音偵測", "parameters": {"directionality_mode": "adaptive_spatial", "noise_reduction_level": 4}, "clinical_notes": "動態多人環境選 SC-07。"}
    ).with_inputs("user_input"),

    # Pair 4: 音樂失真 (#11) vs. 持續太大聲 (#19)
    dspy.Example(
        user_input="我在聽交響樂，那個大提琴聲音變得很粗糙，聽起來分叉裂開了。",
        scenario_id="SC-18",
        problem_id="#11",
        reasoning="""1. 場景識別 (Environment): 音樂聆聽 (SC-18)。
2. 問題診斷 (Diagnosis): 「粗糙/分叉/裂開」是典型的失真描述，表示信號處理過度。對應 Bennett #11 (Music Distortion)。
3. 聽力學策略 (Strategy): 使用線性壓縮減少失真。
4. 參數動作 (Action): CR=1.0, NR=ref off。""",
        adjustment={"action_summary": "減少音樂失真", "parameters": {"compression_ratio": 1.0}, "clinical_notes": "音質異變選 #11。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="音樂放很大聲，那個音量衝擊力讓我耳朵很有壓力，好大聲。",
        scenario_id="SC-18",
        problem_id="#19",
        reasoning="""1. 場景識別 (Environment): 音樂聆聽 (SC-18)。
2. 問題診斷 (Diagnosis): 「壓力大/好大聲」是持續性高音壓導致的不適感。對應 Bennett #19 (Too Loud)。
3. 聽力學策略 (Strategy): 降低整體增益與 MPO。
4. 參數動作 (Action): MPO -3dB, G80 -4dB。""",
        adjustment={"action_summary": "降低音樂整體音量", "parameters": {"MPO_change_dB": -3, "G80_all_channels_dB": -4}, "clinical_notes": "音量不適選 #19。"}
    ).with_inputs("user_input"),

    # Pair 5: 音樂場景 (SC-18) vs 演唱會/群聚 (SC-15/SC-07)
    dspy.Example(
        user_input="我在家裡客廳用音響放著古典交響樂，有些高音段落聽起來像蒙著一層布。",
        scenario_id="SC-18",
        problem_id="#36",
        reasoning="""1. 場景識別 (Environment): 「在家裡客廳用音響放古典交響樂」，明確指出是室內個人的音樂聆聽，歸類為 SC-18 (音樂聆聽)。關鍵區別：這不是現場演唱會 (SC-15) 或派對音樂 (SC-07)。
2. 問題診斷 (Diagnosis): 「高音像蒙著一層布」是高頻增益不足造成的音質悶糊。對應 Bennett #36 (Sound Quality)。
3. 聽力學策略 (Strategy): 在音樂程式中增加高頻增益。
4. 參數動作 (Action): 啟用 Music Program, G65 4kHz-6kHz +3dB。""",
        adjustment={"action_summary": "專屬音樂模式並提升高頻", "parameters": {"program": "music", "G65_4kHz_dB": 3, "G65_6kHz_dB": 3}, "clinical_notes": "室內音樂聆聽優先選 SC-18。"}
    ).with_inputs("user_input"),

    dspy.Example(
        user_input="去看戶外音樂祭，那個喇叭震到我心臟很不舒服，而且旁邊講話完全聽不到。",
        scenario_id="SC-15",
        problem_id="#19",
        reasoning="""1. 場景識別 (Environment): 「戶外音樂祭」屬於大型高音壓音樂現場，歸類為 SC-15 (演唱會/現場音樂)。
2. 問題診斷 (Diagnosis): 「喇叭震到心臟不舒服」是持續大音壓造成的物理不適。對應 Bennett #19 (Too Loud / Painful)。
3. 聽力學策略 (Strategy): 啟動緊急舒適保護，降低 MPO 與大音量增益。
4. 參數動作 (Action): MPO -5dB, G80 -4dB。""",
        adjustment={"action_summary": "現場演出降低 MPO 保護聽力", "parameters": {"MPO_change_dB": -5, "G80_all_channels_dB": -4}, "clinical_notes": "現場高音壓環境選 SC-15。"}
    ).with_inputs("user_input"),

    # Pair 6: 大眾運輸休息 (SC-23) vs 交通工具對話 (SC-03/SC-08)
    dspy.Example(
        user_input="搭客運回老家，車上雖然安靜但引擎震動頻率那個嗡嗡聲讓我睡不著，覺得有點煩躁。",
        scenario_id="SC-23",
        problem_id="#53",
        reasoning="""1. 場景識別 (Environment): 「搭客運回老家 / 車上安靜」，明確是大眾運輸工具中的個人休息時間，歸類為 SC-23 (交通工具中休息)。
2. 問題診斷 (Diagnosis): 「震動頻率嗡嗡聲讓我睡不著 / 煩躁」，這是典型持續低頻噪音引起的聆聽疲勞 (Listening Fatigue)。對應 Bennett #53 (Fatigue)。關鍵字陷阱：「煩躁/睡不著」指向疲勞 (#53)，如果是單純說「太吵」則是 #28。
3. 聽力學策略 (Strategy): 啟動舒適程式，降低低頻增益，重點在減少大腦的認知負荷。
4. 參數動作 (Action): 舒適程式=on, 低頻 -3dB。""",
        adjustment={"action_summary": "降低低頻噪音以減少旅行疲勞", "parameters": {"comfort_program": "enabled", "G65_low_freq_dB": -3}, "clinical_notes": "長時間交通引起的疲勞煩躁感選 #53，並用 SC-23 定位。"}
    ).with_inputs("user_input"),


    # ============================================================================
    # Pair 7: SC-23 + #28 vs #53 (交通噪音 vs 聆聽疲勞)
    # 針對 Benchmark 高頻失敗點：案例 36, 43
    # ============================================================================

    # 案例 7A: 純粹覺得噪音吵 — #28 (噪音干擾)
    dspy.Example(
        user_input="坐捷運上班，車廂行進的轟轟聲太大聲了，每次都被吵得心情很差。",
        scenario_id="SC-23",
        problem_id="#28",
        reasoning="""1. 場景識別 (Environment): 「坐捷運上班」，使用大眾運輸工具，歸類為 SC-23 (交通工具中)。
2. 問題診斷 (Diagnosis): 核心抱怨是「行進聲太大聲 / 心情差」，語意是噪音本身的音壓過高讓人討厭，屬於不想要的環境聲音干擾。對應 Bennett #28 (Unwanted Sounds)。
   關鍵字辨析：「太大聲/很吵 + 心情差」= 噪音干擾 (#28)。若是「頭痛/累了/睡不著」才是疲勞 (#53)。
3. 聽力學策略 (Strategy): 針對低頻穩態噪音進行頻譜抑制，降低低頻增益。不需要開啟舒適程式。
4. 參數動作 (Action): NR=5, 低頻 -6dB, Speech Enhancement=off。""",
        adjustment={
            "action_summary": "強效抑制交通低頻噪音",
            "parameters": {"noise_reduction_level": 5, "G65_low_freq_dB": -6, "speech_enhancement": "off"},
            "clinical_notes": "純粹噪音過大 (心情差/很吵) 選 #28。若伴隨疲勞感、頭痛則選 #53。"
        }
    ).with_inputs("user_input"),

    # 案例 7B: 長時間暴露後身體疲勞 — #53 (聆聽疲勞)
    dspy.Example(
        user_input="搭高鐵去開會回來，坐了三個小時，那個低鳴聲讓我到家以後頭很脹，腦袋很累。",
        scenario_id="SC-23",
        problem_id="#53",
        reasoning="""1. 場景識別 (Environment): 「搭高鐵 / 坐了三小時」，長時間在交通工具上，歸類為 SC-23 (交通工具中)。
2. 問題診斷 (Diagnosis): 「到家以後頭很脹/腦袋很累」，這是長時間暴露於持續噪音後的生理疲勞反應，屬於聆聽疲勞 (Listening Fatigue)。對應 Bennett #53 (Listening Fatigue)。
   關鍵字辨析：「頭脹/腦袋累/到家後還不舒服」= 疲勞累積 (#53)。若只是說「現在很吵/心情差」是當下噪音問題 (#28)。疲勞的特徵是「延遲性症狀」或「長時間後的身體反應」。
3. 聽力學策略 (Strategy): 啟動舒適程式以降低大腦認知負荷，整體降低增益減少過度刺激。
4. 參數動作 (Action): 舒適程式=on, G65 全頻 -2dB, NR=4。""",
        adjustment={
            "action_summary": "啟用舒適程式降低認知疲勞",
            "parameters": {"comfort_program": "enabled", "G65_all_channels_dB": -2, "noise_reduction_level": 4},
            "clinical_notes": "長時間暴露後出現頭痛/腦疲勞選 #53，重點在降低認知負荷。"
        }
    ).with_inputs("user_input"),

    # ============================================================================
    # Pair 8: SC-01 + #36 vs #5 (音質悶糊 vs 說話小聲)
    # 針對 Benchmark 高頻失敗點：案例 38, 44
    # ============================================================================

    # 案例 8A: 聲音聽起來「質地」發生改變 — #36 (音質問題)
    dspy.Example(
        user_input="跟我哥哥講話，他的聲音我聽得到，但是講話感覺像是隔著一層紙，少了點清脆感，有點沈悶。",
        scenario_id="SC-01",
        problem_id="#36",
        reasoning="""1. 場景識別 (Environment): 安靜環境中與兄長一對一對話，歸類為 SC-01 (安靜環境一對一)。
2. 問題診斷 (Diagnosis): 「聽得到，但像隔著一層紙 / 少了清脆感 / 沈悶」，這是音質 (Sound Quality) 的質變描述。使用者能聽到聲音（音量足夠），但音色不對，屬於高頻增益不足。對應 Bennett #36 (Sound Quality)。
   排除 #5 的邏輯：#5 是「聲音太小聽不到」，此處使用者說「聽得到」，問題在質地而非音量。「悶悶的/像隔著紙」是音質描述，絕非音量描述。
3. 聽力學策略 (Strategy): 提升高頻段 (2kHz-6kHz) 增益以增加清脆感與語音清晰度。
4. 參數動作 (Action): G65 2kHz +2dB, 4kHz +3dB, 6kHz +3dB。""",
        adjustment={
            "action_summary": "提升高頻增益改善音質沈悶感",
            "parameters": {"G65_2kHz_dB": 2, "G65_4kHz_dB": 3, "G65_6kHz_dB": 3},
            "clinical_notes": "能聽到但質地不對 (#36) 需提升高頻；完全聽不到才是 #5。"
        }
    ).with_inputs("user_input"),

    # 案例 8B: 聲音「音量」不足，根本聽不到 — #5 (輕柔語音)
    dspy.Example(
        user_input="我先生說話比較小聲，在家很安靜的情況下，他一般說話我還是常常聽不到，要請他重複。",
        scenario_id="SC-01",
        problem_id="#5",
        reasoning="""1. 場景識別 (Environment): 在家安靜環境中與先生對話，歸類為 SC-01 (安靜環境一對一)。
2. 問題診斷 (Diagnosis): 「說話比較小聲 / 常常聽不到 / 要請他重複」，核心問題是輕柔語音的可聽度 (Soft Speech Inaudibility)。對應 Bennett #5 (Specific Person / Soft Speech)。
   排除 #36 的邏輯：#36 是「聽得到但音色改變 (悶/尖)」，此處說的是「聽不到 / 要請重複」，問題完全在於音量不足，沒有任何關於音色、質地的描述。
3. 聽力學策略 (Strategy): 提升低音量語音增益 (G50) 以擴大對微弱語音的放大倍率，降低 Expansion 閾值。
4. 參數動作 (Action): G50 語音頻率 +5dB, CR=2.2, Expansion Threshold=35dB。""",
        adjustment={
            "action_summary": "增強輕柔語音可聽性",
            "parameters": {"G50_speech_frequencies_dB": 5, "compression_ratio": 2.2, "expansion_threshold_dB": 35},
            "clinical_notes": "聽不到才是 #5；聽得到但音質差才是 #36，兩者不可混淆。"
        }
    ).with_inputs("user_input"),

    # ============================================================================
    # Pair 9: Global #19 vs 具體場景不適
    # 補強極短高度負面輸入，避免誤判成一般場景
    # ============================================================================

    dspy.Example(
        user_input="爛透了，戴一下就痛死了。",
        scenario_id="Global",
        problem_id="#19",
        reasoning="""1. 場景識別 (Environment): 輸入極短，且帶有強烈負面與疼痛描述（「爛透了 / 痛死了」），符合 Global 緊急舒適規則。
2. 問題診斷 (Diagnosis): 核心訴求是整體配戴後立刻產生劇烈不適，而非特定環境或特定聲源。對應 Bennett #19 (Too Loud / Painful)。
3. 聽力學策略 (Strategy): 直接啟動緊急舒適模式，優先降低 MPO 與高音量增益，避免使用者拒戴。
4. 參數動作 (Action): MPO -5dB, G80 全頻 -3dB, 提高壓縮比並加強降噪。""",
        adjustment={
            "action_summary": "緊急舒適模式：立即降低輸出",
            "parameters": {
                "MPO_change_dB": -5,
                "G80_all_channels_dB": -3,
                "compression_ratio_increase": 0.3,
                "noise_reduction_level": 5
            },
            "clinical_notes": "極短且高度負面的疼痛抱怨應走 Global + #19，避免硬套一般場景。"
        }
    ).with_inputs("user_input"),

    # ============================================================================
    # Pair 10: SC-05 回音場景 vs SC-13 遠距演講
    # 補強「不是距離遠，而是回音拖尾」的教堂/大禮堂語意
    # ============================================================================

    dspy.Example(
        user_input="在大禮堂做禮拜，牧師其實不遠，但整個回音拖很長，句子都糊在一起。",
        scenario_id="SC-05",
        problem_id="#37",
        reasoning="""1. 場景識別 (Environment): 使用者位於大禮堂/禮拜空間，核心線索是「回音拖很長」，屬於大型迴響空間，歸類為 SC-05。
2. 問題診斷 (Diagnosis): 使用者明確指出問題不是距離，而是整個句子被回音拖尾糊掉，這是混響 (Reverberation) 造成的語音清晰度下降。對應 Bennett #37 (Speech in Noise / Reverberation)。
3. 聽力學策略 (Strategy): 以降低混響遮蔽為主，使用方向性聚焦前方講者，並抑制低頻混響能量。
4. 參數動作 (Action): adaptive_narrow, NR=5, 低頻 -3dB, 開啟空間噪音管理。""",
        adjustment={
            "action_summary": "針對回音空間提升語音清晰度",
            "parameters": {
                "directionality_mode": "adaptive_narrow",
                "noise_reduction_level": 5,
                "G65_low_freq_dB": -3,
                "spatial_noise_management": "on"
            },
            "clinical_notes": "關鍵語意是回音拖尾，不是講者距離遠；因此選 SC-05 + #37，不是 SC-13 + #75。"
        }
    ).with_inputs("user_input"),

    # ============================================================================
    # Pair 11: SC-15 #19 vs #53
    # 補強現場音樂的「當下疼痛」與「長時間疲勞」差異
    # ============================================================================

    dspy.Example(
        user_input="演唱會聽到後半場，我不是被某個聲音嚇到，是整個人越聽越累，回家頭還在脹。",
        scenario_id="SC-15",
        problem_id="#53",
        reasoning="""1. 場景識別 (Environment): 使用者在演唱會現場，屬於高音壓音樂環境，歸類為 SC-15。
2. 問題診斷 (Diagnosis): 抱怨重點是「越聽越累 / 回家頭還在脹」，這是長時間暴露後的延遲性疲勞反應，而非當下立即疼痛。對應 Bennett #53 (Listening Fatigue)。
3. 聽力學策略 (Strategy): 優先降低整體聆聽負荷與認知壓力，而不是只做緊急輸出限制。可啟用舒適程式並適度下修整體增益。
4. 參數動作 (Action): 舒適程式=on, G65 全頻 -2dB, NR=4, Own Voice Processing=on。""",
        adjustment={
            "action_summary": "降低現場音樂造成的長時間疲勞",
            "parameters": {
                "comfort_program": "enabled",
                "G65_all_channels_dB": -2,
                "noise_reduction_level": 4,
                "own_voice_processing": "on"
            },
            "clinical_notes": "若描述是「越聽越累、回家還不舒服」應選 #53；若是當下耳朵痛、受不了則選 #19。"
        }
    ).with_inputs("user_input"),

]
