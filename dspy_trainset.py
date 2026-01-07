import dspy

# DSPy Few-Shot Examples for Hearing Aid Voice Tuning
# Based on CoSS (Common Sound Scenarios) and Bennett's Problem List

trainset = [
    # SC-02: 吵雜公共環境中的單人對話 + #37: Noise difficulty
    dspy.Example(
        user_input="這餐廳太吵了，我完全聽不清楚對面朋友在說什麼，背景的盤子聲也很刺耳。",
        scenario_id="SC-02",
        problem_id="#37",
        reasoning="User is in a noisy restaurant (SC-02) and struggling with speech intelligibility due to background noise (#37). 'Clinking plates' suggests high-frequency transient noise (#28). Strategy: Maximize Noise Reduction, Narrow Directionality to focus on front speaker, and enable Impulse Noise Reduction.",
        adjustment={
            "action_summary": "Maximize noise reduction and focus on front speaker.",
            "parameters": {
                "noise_reduction": "max",
                "directionality": "narrow",
                "gain_low_freq": "-3",
                "impulse_noise_reduction": "on"
            }
        }
    ).with_inputs("user_input"),

    # SC-03: 交通工具中的單人對話 + #51: Speech from behind
    dspy.Example(
        user_input="我在開車，後座的老婆跟我說話我都聽不到，引擎聲也很煩。",
        scenario_id="SC-03",
        problem_id="#51",
        reasoning="User is driving (SC-03) and cannot hear speech from behind (#51). Engine noise is low-frequency rumble. Strategy: Since the user needs to hear from behind/side while facing forward, 'Reverse Cardioid' or 'Omni' might be needed, but safety first. Usually, 'Car Mode' programs switch to specific patterns. We will reduce low-freq gain for engine noise.",
        adjustment={
            "action_summary": "Reduce engine noise and broaden pickup pattern for rear speech.",
            "parameters": {
                "directionality": "omnidirectional",
                "gain_low_freq": "-5",
                "noise_reduction": "medium",
                "speech_enhancement": "on"
            }
        }
    ).with_inputs("user_input"),

    # SC-11: 繁忙街道使用手機 + #76: Wind noise
    dspy.Example(
        user_input="我在外面走路講電話，風聲大到我頭很痛，根本聽不到對方聲音。",
        scenario_id="SC-11",
        problem_id="#76",
        reasoning="User is outdoors on a phone call (SC-11) experiencing heavy wind noise (#76) causing physical discomfort/headache (#53). Strategy: Maximize Wind Block features. If streaming, ensure 'Phone Program' is active and mix is biased towards phone audio.",
        adjustment={
            "action_summary": "Maximize wind block and prioritize phone audio.",
            "parameters": {
                "wind_block": "max",
                "gain_low_freq": "-2",
                "streaming_mix": "100% phone",
                "noise_reduction": "high"
            }
        }
    ).with_inputs("user_input"),

    # SC-15: 吵雜人群中的現場音樂會 + #11: Music distortion
    dspy.Example(
        user_input="我在聽演唱會，聲音聽起來破破的，而且大聲到我不舒服。",
        scenario_id="SC-15",
        problem_id="#11",
        reasoning="User is at a live concert (SC-15). 'Broken/distorted' sound (#11) indicates input clipping or aggressive compression. 'Too loud' (#53) suggests MPO (Maximum Power Output) or overall gain is too high. Strategy: Switch to 'Music Program' (linear processing, minimal compression), reduce overall gain, but ensure MPO isn't causing the distortion (or increase MPO headroom if device allows).",
        adjustment={
            "action_summary": "Switch to Music mode to reduce distortion and lower volume.",
            "parameters": {
                "program": "music",
                "feedback_cancellation": "low",
                "noise_reduction": "off",
                "gain_master": "-4",
                "compression": "linear"
            }
        }
    ).with_inputs("user_input"),

    # SC-22: 安靜房間放鬆 + #4: Soft sounds too loud
    dspy.Example(
        user_input="我在家裡看書，但時鐘的滴答聲和冰箱的嗡嗡聲大到讓我無法專心。",
        scenario_id="SC-22",
        problem_id="#4",
        reasoning="User is in a quiet environment (SC-22) but soft sounds are annoying (#4). This indicates the 'Expansion' (squelch) setting is too weak or low-level gain is too high. Strategy: Increase Expansion to suppress very soft sounds below the speech floor.",
        adjustment={
            "action_summary": "Suppress soft background sounds.",
            "parameters": {
                "expansion": "strong",
                "gain_soft_sounds": "-3",
                "gain_low_freq": "-2"
            }
        }
    ).with_inputs("user_input"),

    # SC-04: 與兒童對話 + #36: Tinny/Sharp sound
    dspy.Example(
        user_input="我孫女聲音比較尖，戴助聽器聽起來很刺耳，像金屬聲。",
        scenario_id="SC-04",
        problem_id="#36",
        reasoning="User is talking to a child (SC-04). High-pitched voices sounding 'tinny' or 'sharp' (#36) usually means excessive high-frequency gain. Strategy: Apply a 'High Cut' or reduce gain at 3kHz-6kHz.",
        adjustment={
            "action_summary": "Soften high frequencies to reduce sharpness.",
            "parameters": {
                "gain_high_freq": "-4",
                "sound_recover": "adjust_corner_freq",
                "treble": "reduce"
            }
        }
    ).with_inputs("user_input"),

    # SC-10: 安靜房間使用電話 + #10: Phone difficulty
    dspy.Example(
        user_input="我在家接電話，雖然很安靜，但我還是聽不太清楚對方的聲音。",
        scenario_id="SC-10",
        problem_id="#10",
        reasoning="User is on the phone in quiet (SC-10) but struggling (#10). Could be bandwidth limitations or lack of coupling. Strategy: If available, suggest using Telecoil or Bluetooth streaming. If acoustic, increase gain in speech frequencies (1k-3k) specifically for the phone program.",
        adjustment={
            "action_summary": "Boost speech frequencies for phone use.",
            "parameters": {
                "program": "phone_acoustic",
                "gain_mid_freq": "+3",
                "noise_reduction": "low"
            }
        }
    ).with_inputs("user_input"),



    # SC-20: 吸塵器聲音 + #19: Too loud
    dspy.Example(
        user_input="我一開吸塵器，那個聲音大到我受不了，必須把助聽器拿下來。",
        scenario_id="SC-20",
        problem_id="#19",
        reasoning="User is monitoring loud machinery (SC-20). The sound is physically intolerant (#19). Strategy: This requires 'Transient Noise Reduction' or simply lowering the MPO/Gain for loud inputs. A 'Comfort' program is suitable here.",
        adjustment={
            "action_summary": "Activate comfort mode for loud machinery.",
            "parameters": {
                "noise_reduction": "max",
                "gain_loud_sounds": "-5",
                "mpo": "-3"
            }
        }
    ).with_inputs("user_input"),

    # SC-01: 安靜環境中的單人對話 + #26: Ear imbalance
    dspy.Example(
        user_input="在家跟太太聊天時，總覺得左耳聽得比右耳清楚，兩邊聲音不太平衡。",
        scenario_id="SC-01",
        problem_id="#26",
        reasoning="User is in a quiet environment (SC-01) but experiencing an imbalance between ears (#26). Strategy: This is a fitting issue or gain mismatch. We can try to balance the loudness by increasing gain on the quieter side (Right ear implied) or verifying the prescription.",
        adjustment={
            "action_summary": "Balance volume between left and right ears.",
            "parameters": {
                "balance_control": "adjust_right_+2dB",
                "gain_master_right": "+2",
                "gain_master_left": "0"
            }
        }
    ).with_inputs("user_input"),

    # SC-06: 安靜環境中的多人對話 + #78: Distance speech
    dspy.Example(
        user_input="全家一起吃飯的時候，坐在對面的人講話我聽得見，但廚房裡女兒喊我就聽不到。",
        scenario_id="SC-06",
        problem_id="#78",
        reasoning="User is in a group setting (SC-06) and struggling with distance speech (#78). Hearing aids often reduce gain for distant sounds to focus on near speech. Strategy: Increase 'Gain for Soft/Distant Sounds' or reduce the aggressiveness of noise reduction for distant signals.",
        adjustment={
            "action_summary": "Increase sensitivity for distant speech.",
            "parameters": {
                "gain_soft_sounds": "+3",
                "expansion": "weak",
                "directionality": "omnidirectional"
            }
        }
    ).with_inputs("user_input"),

    # SC-16: 安靜房間看電視 + #8: TV clarity
    dspy.Example(
        user_input="我看電視的時候，背景音樂很大聲，演員講話卻聽不清楚，比戴耳機差多了。",
        scenario_id="SC-16",
        problem_id="#8",
        reasoning="User is watching TV (SC-16) and struggling with clarity compared to headphones (#8). Strategy: Suggest 'TV Streamer' accessory for best results. If acoustic only, increase mid-frequencies (speech) and reduce low frequencies (background music/effects).",
        adjustment={
            "action_summary": "Optimize for TV dialogue clarity.",
            "parameters": {
                "program": "tv_acoustic",
                "gain_mid_freq": "+4",
                "gain_low_freq": "-3",
                "streaming_mix": "suggest_tv_adapter"
            }
        }
    ).with_inputs("user_input"),


    # SC-05: 回音環境中的對話 + #37: Complex environment
    dspy.Example(
        user_input="我在教堂做禮拜，但因為空間很大回音很重，牧師說什麼我都聽不清楚，聲音糊成一團。",
        scenario_id="SC-05",
        problem_id="#37",
        reasoning="User is in a reverberant environment (Church, SC-05). Reverberation degrades speech intelligibility (#37). Strategy: Reduce low-frequency gain (to cut muddy reverb) and increase directionality to focus on the speaker.",
        adjustment={
            "action_summary": "Reduce reverb impact by cutting low frequencies.",
            "parameters": {
                "gain_low_freq": "-4",
                "directionality": "narrow",
                "reverb_reduction": "on"
            }
        }
    ).with_inputs("user_input"),

    # SC-07: 吵雜公共環境中的多人對話 + #37: Noisy environment
    dspy.Example(
        user_input="參加雞尾酒會，周圍大家都在講話，還有人在笑，我完全無法專注聽我朋友說話。",
        scenario_id="SC-07",
        problem_id="#37",
        reasoning="User is at a cocktail party (SC-07). This is the classic 'Cocktail Party Problem' (#37). Strategy: Maximize Noise Reduction and Speech Enhancement. Use 'Speech in Noise' program.",
        adjustment={
            "action_summary": "Maximize speech clarity in party noise.",
            "parameters": {
                "program": "speech_in_noise",
                "noise_reduction": "max",
                "directionality": "narrow_front",
                "gain_speech_freq": "+3"
            }
        }
    ).with_inputs("user_input"),

    # SC-08: 交通工具中的多人對話 + #28: Unwanted sounds
    dspy.Example(
        user_input="火車上跟幾個朋友聊天，但火車行進的聲音太吵了，我們講話都很吃力。",
        scenario_id="SC-08",
        problem_id="#28",
        reasoning="User is in a group on transport (SC-08). Background transport noise (#28) is interfering. Strategy: Strong noise reduction for steady-state noise (train rumble) while keeping directionality relatively open for group conversation.",
        adjustment={
            "action_summary": "Suppress train noise but keep group speech.",
            "parameters": {
                "program": "transport",
                "noise_reduction": "high",
                "directionality": "split_focus",
                "gain_low_freq": "-5"
            }
        }
    ).with_inputs("user_input"),

    # SC-09: 與多名兒童對話 + #19: Too loud
    dspy.Example(
        user_input="去幼兒園接孫子，一堆小朋友尖叫大笑，聲音尖銳到我耳朵很痛。",
        scenario_id="SC-09",
        problem_id="#19",
        reasoning="User is surrounded by children (SC-09). High-pitched screaming is physically painful (#19). Strategy: Strong Transient Noise Reduction (SoundRelax) and reduce high-frequency MPO.",
        adjustment={
            "action_summary": "Soften sharp screams and high-pitched noise.",
            "parameters": {
                "impulse_noise_reduction": "strong",
                "mpo_high_freq": "-5",
                "gain_high_freq": "-3"
            }
        }
    ).with_inputs("user_input"),

    # SC-12: 安靜房間多人電話/設備 + #5: Difficulty hearing certain people
    dspy.Example(
        user_input="開視訊會議的時候，有些同事的聲音很清楚，但有些離麥克風遠的就聽不太到。",
        scenario_id="SC-12",
        problem_id="#5",
        reasoning="User is on a conference call (SC-12). Dynamic range of voices is the issue (#5). Strategy: Increase compression (WDRC) to boost soft voices without amplifying loud ones too much. If possible, suggest direct streaming.",
        adjustment={
            "action_summary": "Balance soft and loud voices in conference.",
            "parameters": {
                "compression": "high",
                "gain_soft_sounds": "+4",
                "gain_loud_sounds": "0",
                "streaming_mix": "increase_stream_volume"
            }
        }
    ).with_inputs("user_input"),

    # SC-13: 聆聽演講 + #75: Distance
    dspy.Example(
        user_input="去聽演講，講者站得有點遠，雖然有麥克風，但我聽起來還是很吃力，很不清楚。",
        scenario_id="SC-13",
        problem_id="#75",
        reasoning="User is listening to a lecture (SC-13). Distance is the main factor (#75). Strategy: Telecoil is best if available ('T-coil'). Otherwise, 'Speech in Loud Noise' settings with max forward focus.",
        adjustment={
            "action_summary": "Focus on distant speaker.",
            "parameters": {
                "program": "lecture/telecoil",
                "directionality": "narrow_front",
                "noise_reduction": "medium",
                "gain_mid_freq": "+3"
            }
        }
    ).with_inputs("user_input"),

    # SC-14: 聆聽現場戲劇 + #4: Soft sounds too loud / #19: Loud sounds too loud
    dspy.Example(
        user_input="看舞台劇的時候，演員小聲說話聽不到，突然大叫又嚇我一跳，聲音忽大忽小。",
        scenario_id="SC-14",
        problem_id="#19", # and #4
        reasoning="User is at a theater (SC-14). Wide dynamic range is the challenge. Strategy: Increase WDRC (Wide Dynamic Range Compression) - boost soft sounds, compress loud sounds.",
        adjustment={
            "action_summary": "Normalize volume range for theater.",
            "parameters": {
                "compression_ratio": "3.0",
                "gain_soft_sounds": "+5",
                "mpo": "-2",
                "attack_time": "fast"
            }
        }
    ).with_inputs("user_input"),

    # SC-17: 安靜房間聽廣播 + #36: Tinny
    dspy.Example(
        user_input="早上聽廣播新聞，總覺得播報員的聲音很扁，像在鐵罐裡說話，聽久了不舒服。",
        scenario_id="SC-17",
        problem_id="#36",
        reasoning="User is listening to radio (SC-17). 'Tinny' sound (#36) implies lack of bass or too much mid/high gain. Strategy: Boost low frequencies (warmth) and slightly reduce mid/high peaks.",
        adjustment={
            "action_summary": "Add warmth to radio voice.",
            "parameters": {
                "gain_low_freq": "+3",
                "gain_mid_high_freq": "-2",
                "sound_quality": "warmer"
            }
        }
    ).with_inputs("user_input"),

    # SC-18: 在家聽音樂 + #11: Distortion
    dspy.Example(
        user_input="我在家放這張黑膠唱片，小提琴的高音部分聽起來分叉了，沒有現場聽那麼好聽。",
        scenario_id="SC-18",
        problem_id="#11",
        reasoning="User is listening to Hi-Fi music (SC-18). Distortion in highs (#11). Strategy: Dedicated 'Music Program' is essential. Remove feedback cancellation (which attacks pure tones like violin) and linearize compression.",
        adjustment={
            "action_summary": "Optimize for high-fidelity music.",
            "parameters": {
                "program": "music",
                "feedback_cancellation": "off",
                "compression": "linear",
                "bandwidth": "extended"
            }
        }
    ).with_inputs("user_input"),

    # SC-19: 行駛中的車內音響 + #28: Road noise
    dspy.Example(
        user_input="開車想聽點音樂放鬆，但輪胎滾動的聲音蓋過了音樂的細節。",
        scenario_id="SC-19",
        problem_id="#28",
        reasoning="User is listening to music in car (SC-19). Road noise covers music (#28). Strategy: Increase low-frequency noise reduction (specific to road rumble) but try to keep music freq range clear. Difficult balance.",
        adjustment={
            "action_summary": "Reduce road noise while preserving music.",
            "parameters": {
                "program": "car/music",
                "noise_reduction_low_freq": "max",
                "gain_music_freq": "+3",
                "microphone_mode": "omnidirectional"
            }
        }
    ).with_inputs("user_input"),

    # SC-21: 繁忙街道交通聲 + #2: Sudden loud noises
    dspy.Example(
        user_input="走在馬路上，旁邊公車突然按喇叭，那個聲音大到我心臟都要跳出來了。",
        scenario_id="SC-21",
        problem_id="#2",
        reasoning="User is on a busy street (SC-21). Sudden loud noise (#2) causes startle. Strategy: Aggressive 'Sudden Impulse Noise Reduction' and check MPO (Maximum Power Output).",
        adjustment={
            "action_summary": "Suppress sudden loud traffic noises.",
            "parameters": {
                "impulse_noise_reduction": "max",
                "mpo": "-5",
                "attack_time": "fast"
            }
        }
    ).with_inputs("user_input"),

    # SC-23: 移動火車上無所事事 + #53: Headache
    dspy.Example(
        user_input="搭火車長途旅行，雖然沒在幹嘛，但那種持續的轟隆聲讓我頭很痛。",
        scenario_id="SC-23",
        problem_id="#53",
        reasoning="User is idle on transport (SC-23). Continuous noise causes fatigue/headache (#53). Strategy: Maximum comfort / Noise suppression. Reduce overall gain if necessary.",
        adjustment={
            "action_summary": "Maximize comfort by reducing continuous noise.",
            "parameters": {
                "noise_reduction": "max",
                "gain_master": "-3",
                "comfort_mode": "on"
            }
        }
    ).with_inputs("user_input"),

    # SC-24: 大自然聲音 + #76: Wind noise
    dspy.Example(
        user_input="去海邊散步聽海浪聲，但風吹過助聽器的聲音呼呼叫，蓋過了海浪聲。",
        scenario_id="SC-24",
        problem_id="#76",
        reasoning="User is in nature (SC-24). Wind noise is the issue (#76). Strategy: Maximize Wind Block. 'Outdoor/Nature' program.",
        adjustment={
            "action_summary": "Block wind noise to clear up nature sounds.",
            "parameters": {
                "wind_block": "max",
                "gain_low_freq": "-2",
                "program": "outdoor"
            }
        }
    ).with_inputs("user_input"),

    # Conflict Case: Sharpness (#36) vs Intelligibility (#37)
    dspy.Example(
        user_input="我覺得聲音太尖了，很刺耳，但在吵雜的地方我又聽不清楚朋友說話。",
        scenario_id="SC-02",
        problem_id="#36", # Primary complaint implies #36, but context includes #37
        reasoning="User reports 'sharp/tinny' sound (#36) but also struggles to hear speech in noise (#37). CONFLICT DETECTED: Reducing highs for comfort might hurt speech clarity. Strategy: Trade-off. Cut extreme highs (>6kHz) for comfort, but BOOST mid-highs (2-4kHz) for intelligibility. Use 'Sound Recover' (Frequency Compression) to move high frequency cues to a lower audible range.",
        adjustment={
            "action_summary": "Trade-off: Soften extreme highs but boost speech frequencies.",
            "parameters": {
                "gain_high_freq": "-3",
                "gain_mid_freq": "+3",
                "sound_recover": "strong",
                "noise_reduction": "medium"
            }
        }
    ).with_inputs("user_input"),

    # Emotion Case: High Frustration (Anger)
    dspy.Example(
        user_input="(憤怒) 我真的受夠了！這助聽器一點用都沒有，我在開會的時候完全聽不到老闆在說什麼！",
        scenario_id="SC-06", # Meeting
        problem_id="#37",
        reasoning="User expresses strong ANGER/FRUSTRATION. Context is a meeting (SC-06). Problem is lack of speech clarity. Strategy: Due to high emotion, apply AGGRESSIVE adjustments. Maximize Speech Enhancement and Directionality. Do not be conservative.",
        adjustment={
            "action_summary": "Aggressive speech boost due to user frustration.",
            "parameters": {
                "program": "meeting",
                "speech_enhancement": "max",
                "directionality": "narrow_front",
                "noise_reduction": "high",
                "gain_master": "+2"
            }
        }
    ).with_inputs("user_input"),
    
    # Emergency Comfort Case: Poor Quality + Anger
    dspy.Example(
        user_input="爛透了，音質好差",
        scenario_id="Global",
        problem_id="#19", # Mapping to #19 for Comfort Mode despite generic "Quality" complaint
        reasoning="User input is short and highly negative ('Sucks/Terrible'). While 'Sound Quality' implies #11 or #36, the high emotion requires IMMEDIATE RELIEF (Emergency Comfort Rule). Therefore, force map to #19 (Too Loud/Painful) to activate Maximum Noise Reduction and Gain Reduction.",
        adjustment={
            "action_summary": "EMERGENCY: Maximize comfort due to negative user feedback.",
            "parameters": {
                "noise_reduction": "max",
                "gain_master": "-3",
                "treble": "reduce",
                "sound_quality": "warm"
            }
        }
    ).with_inputs("user_input"),
    
    # Emergency Comfort Case (English)
    dspy.Example(
        user_input="Terrible, sound quality is bad",
        scenario_id="Global",
        problem_id="#19",
        reasoning="User input is short and highly negative ('Terrible'). Emergency Comfort Rule applies. Force map to #19 (Too Loud/Painful) for immediate relief.",
        adjustment={
            "action_summary": "EMERGENCY: Maximize comfort.",
            "parameters": {
                "noise_reduction": "max",
                "gain_master": "-3",
                "treble": "reduce",
                "sound_quality": "warm"
            }
        }
    ).with_inputs("user_input")
]
