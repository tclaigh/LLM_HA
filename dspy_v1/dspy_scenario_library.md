# DSPy 場景庫：助聽器使用者真實生活挑戰

本場景庫基於 **CoSS (Common Sound Scenarios)** 架構建立，並整合 **Bennett et al. (2018, 2020)** 研究中發現的真實世界問題。

> [!NOTE]
> **資料來源**
> - **CoSS 架構**: Wolters et al. (2016) - 24 個聽覺場景
> - **問題集**: Bennett et al. (2018) - 80 個助聽器問題 (分為 4 大類)
> - **盛行率**: Bennett et al. (2020) - 標註 ★ 為高發或嚴重影響問題

## 1. 言語溝通 (Speech Communication)

此類別的核心意圖是**理解和參與口語對話**。這是助聽器使用者最重視但也最具挑戰性的領域。

### 1.1 單人對話 (One Person)

#### SC-01: 安靜環境中的單人對話
*   **情境**: 在家或辦公室與一人交談。
*   **挑戰**: 雖是最佳聽力環境，但特定語音特徵或設備底噪仍可能造成干擾。
*   **相關問題 (Bennett Mapping)**:
    *   **[音質]** #5 The HA owner has difficulty hearing certain people clearly (e.g., soft voices, accents) ★
    *   **[音質]** #19 The hearing aid makes everything sound too loud (即使在安靜環境)
    *   **[音質]** #20 The HA owners own voice sounds echoey (Occlusion effect)
    *   **[音質]** #26 Frustrated by the difference in clarity between each ear

#### SC-02: 吵雜公共環境中的單人對話
*   **情境**: 餐廳、咖啡廳或繁忙的商店中與一人交談。
*   **挑戰**: 背景噪音掩蓋語音 (SNR 降低)，需要方向性麥克風和降噪功能。
*   **相關問題 (Bennett Mapping)**:
    *   **[音質]** #37 Difficulty hearing in noisy environments (e.g., Speech in Noise) ★ (Top Reported Problem)
    *   **[音質]** #53 Loudness of background noise leaves them with a headache
    *   **[音質]** #28 The hearing aid picks up sounds that the HA owner does not want to hear (e.g., cutlery clinking)

#### SC-03: 交通工具中的一對一對話
*   **情境**: 在任一交通工具（汽車、火車、高鐵、客運、捷運等）上與一人交談。不區分私家車與大眾運輸。
*   **挑戰**: 引擎噪音、行駛噪音掩蓋語音，或座位安排導致無法看清唇形。
*   **相關問題 (Bennett Mapping)**:
    *   **[音質]** #51 Difficulty hearing people speaking from behind (e.g., back seat of the car) ★
    *   **[音質]** #2 Loud noises (like car horn) so loud it makes them jump

#### SC-04: 與兒童對話
*   **情境**: 與孫子女或兒童互動。
*   **挑戰**: 兒童語音頻率高、說話模式不可預測、活動量大。
*   **相關問題 (Bennett Mapping)**:
    *   **[音質]** #36 The hearing aid sounds tinny and sharp (高頻增益過多可能加劇此問題)
    *   **[管理]** #15 Afraid to touch buttons in fear they might break the HA (抱小孩時的顧慮)

#### SC-05: 回音環境中的對話
*   **情境**: 教堂、火車站大廳或挑高空間。
*   **挑戰**: 混響 (Reverberation) 降低語音清晰度。
*   **相關問題 (Bennett Mapping)**:
    *   **[音質]** #37 (General difficulty in complex acoustic environments)
    *   **[音質]** #5 Difficulty hearing certain people clearly

### 1.2 多人對話 (Several People)

#### SC-06: 安靜環境中的多人對話
*   **情境**: 家庭聚餐、小型會議。
*   **挑戰**: 說話者切換 (Turn-taking)、空間定位。
*   **相關問題 (Bennett Mapping)**:
    *   **[音質]** #78 The hearing aid cannot pick up people speaking from the next room (or distance)
    *   **[音質]** #75 Picks up people at a distance but not close by (Compression issues)

#### SC-07: 吵雜公共環境中的多人對話
*   **情境**: 雞尾酒會、繁忙餐廳聚餐。
*   **挑戰**: 雞尾酒會效應 (Cocktail Party Effect)，極需信噪比提升。
*   **相關問題 (Bennett Mapping)**:
    *   **[音質]** #37 Difficulty hearing in noisy environments ★
    *   **[感受]** #63 Doesn’t wear HA as they feel they don’t need to hear everything (Withdrawal from social noise)
    *   **[音質]** #53 Background noise causes headache

#### SC-08: 交通工具中的多人對話
*   **情境**: 任一交通工具（汽車、火車、高鐵、客運、捷運等）上的多人對話。不區分私家車與大眾運輸。
*   **挑戰**: 噪音 + 多聲源 + 座位限制。
*   **相關問題 (Bennett Mapping)**:
    *   **[音質]** #51 Difficulty hearing people speaking from behind
    *   **[音質]** #28 Picks up unwanted sounds (engine, road noise)
#### SC-09: 與多名兒童對話
*   **情境**: 幼兒園、家庭聚會。
*   **挑戰**: 高頻噪音、尖叫聲、混亂的聲源。
*   **相關問題 (Bennett Mapping)**:
    *   **[音質]** #19 Makes everything sound too loud
    *   **[音質]** #4 Soft sounds are too loud (or sudden screams)

### 1.3 透過設備 (Through Device)

#### SC-10: 安靜房間使用電話/設備
*   **情境**: 在家講電話、視訊會議。
*   **挑戰**: 缺乏視覺線索、頻寬限制、與助聽器串流的兼容性。
*   **相關問題 (Bennett Mapping)**:
    *   **[音質]** #10 Difficulty hearing people clearly over the phone ★
    *   **[音質]** #48 Hearing on the phone is still difficult (even with HA)
    *   **[管理]** #80 Unsure how to use HA with phone (telecoil/program/positioning)
    *   **[管理]** #38 Difficulties using remote control/Bluetooth streamer

#### SC-11: 繁忙街道使用手機
*   **情境**: 戶外行走時講電話。
*   **挑戰**: 環境噪音干擾通話、風切聲。
*   **相關問題 (Bennett Mapping)**:
    *   **[音質]** #48 Hearing on the phone difficult in noisy environment ★
    *   **[音質]** #76 HA doesn’t work well in windy environments

#### SC-12: 安靜房間多人電話/設備
*   **情境**: 開擴音會議、家庭視訊通話。
*   **挑戰**: 設備音質差、多人同時說話。
*   **相關問題 (Bennett Mapping)**:
    *   **[音質]** #5 Difficulty hearing certain people (due to device audio quality)

---

## 2. 專注聆聽 (Focused Listening)

此類別的核心意圖是**主動集中於特定非語音或單向語音來源**。

### 2.1 現場聲音 (Live Sounds)

#### SC-13: 聆聽演講
*   **情境**: 聽講座、佈道、致詞。
*   **挑戰**: 距離遠、回音、擴音系統品質。
*   **相關問題 (Bennett Mapping)**:
    *   **[音質]** #75 Picks up people at a distance but not close by (or vice versa issues)
    *   **[音質]** #22 Whistles (Feedback) - 可能因高增益需求產生

#### SC-14: 聆聽現場戲劇
*   **情境**: 劇院看戲。
*   **挑戰**: 動態範圍大（從耳語到大叫）、距離。
*   **相關問題 (Bennett Mapping)**:
    *   **[音質]** #4 Soft sounds are too loud (compression artifacts)
    *   **[音質]** #19 Everything sounds too loud (during climaxes)

#### SC-15: 吵雜人群中的現場音樂會
*   **情境**: 音樂會、現場表演。
*   **挑戰**: 極大音量、失真、人群噪音。
*   **相關問題 (Bennett Mapping)**:
    *   **[音質]** #11 Music isn’t enjoyable as HA distorts the sound ★
    *   **[音質]** #53 Loudness leaves them with a headache

### 2.2 透過媒體 (Through Media)

#### SC-16: 安靜房間看電視
*   **情境**: 在家看新聞、電影。
*   **挑戰**: 對白清晰度、背景音樂干擾語音、動態範圍。
*   **相關問題 (Bennett Mapping)**:
    *   **[音質]** #8 TV is not as clear through HAs as headphones
    *   **[音質]** #9 Still needs to concentrate hard when watching TV
    *   **[管理]** #38 Difficulties using TV streamer

#### SC-17: 安靜房間聽廣播
*   **情境**: 聽收音機、Podcast。
*   **挑戰**: 缺乏視覺輔助、語速快。
*   **相關問題 (Bennett Mapping)**:
    *   **[音質]** #36 Sounds tinny and sharp (Radio quality often lacks bass)

#### SC-18: 在家聽音樂
*   **情境**: 欣賞 Hi-Fi 音響。
*   **挑戰**: 頻率響應限制、壓縮技術破壞音樂動態。
*   **相關問題 (Bennett Mapping)**:
    *   **[音質]** #11 Music isn’t enjoyable / distorts ★
    *   **[音質]** #74 Difficult to sing in tune (Pitch perception issues)

#### SC-19: 行駛中的車內音響
*   **情境**: 開車聽廣播/音樂。
*   **挑戰**: 引擎與路面噪音掩蓋音樂細節。
*   **相關問題 (Bennett Mapping)**:
    *   **[音質]** #28 Picks up sounds owner does not want to hear (Road noise amplified)

---

## 3. 非特定聆聽 (Nonspecific)

此類別的核心意圖是**被動監控或享受環境聲音**。

### 3.1 監控 (Monitoring)

#### SC-20: 家務/家電噪音情境
*   **情境**: 明確使用會產生噪音的家用電器（如吸塵器、吹風機），或是正在進行產生聲響的家事操作。
*   **挑戰**: 持續性高噪音，或突發的機械音。
*   **相關問題 (Bennett Mapping)**:
    *   **[音質]** #19 Makes everything sound too loud
    *   **[管理]** #72 Unsure whether can wear HA with noisy machinery
#### SC-21: 繁忙街道交通聲
*   **情境**: 走路、過馬路。
*   **挑戰**: 安全警示聲（喇叭）過大、風切聲。
*   **相關問題 (Bennett Mapping)**:
    *   **[音質]** #2 Loud noises (car horn) make them jump (Recruitment/MPO issues)
    *   **[音質]** #76 Doesn’t work well in windy environments ★

### 3.2 被動聆聽 (Passive Listening)

#### SC-22: 安靜房間放鬆
*   **情境**: 安靜房間中的放鬆、閱讀或休息，僅有附帶的微弱機械聲（例如時鐘滴答聲、冰箱底噪）。
*   **挑戰**: 電路底噪、周遭極微弱聲音被過度放大。
*   **相關問題 (Bennett Mapping)**:
    *   **[音質]** #4 Soft sounds are too loud (keys jiggling, clock ticking)
    *   **[音質]** #28 Picks up sounds owner does not want to hear (Refrigerator hum)

#### SC-23: 大眾運輸上的被動活動
*   **情境**: 在大眾運輸工具（火車、捷運、客運高鐵）上的被動乘坐、發呆、休息，沒有明確的對話目標。
*   **挑戰**: 持續性低頻噪音導致的長期疲勞與不適。
*   **相關問題 (Bennett Mapping)**:
    *   **[音質]** #53 Loudness of background noise leaves them with a headache

#### SC-24: 大自然聲音
*   **情境**: 散步、聽鳥叫、海浪聲。
*   **挑戰**: 麥克風風切聲、將自然聲誤判為噪音而抑制。
*   **相關問題 (Bennett Mapping)**:
    *   **[音質]** #76 Doesn’t work well in windy environments
    *   **[感受]** #56 Feels they hear just as well without HAs (in quiet nature)

---

## 4. 全局性挑戰 (Global Challenges)

這些問題不限於特定聲學場景，代表**場景無關、裝置整體品質（如大聲拍手就破音）、管理類問題，或缺乏足夠的場景線索（Scenario-agnostic）**。
注意：Global 並不等於 emergency，極限痛苦（Emergency）應歸屬於 #19 並加上 is_emergency，但場景仍應盡量保留（若可識別）。

### 4.1 助聽器管理 (Management) - *高發且常被忽視*
*   **物理操作**:
    *   #6 Hard to change small components (battery/wax guard)
    *   #64 Difficulty inserting the hearing aid
    *   #35 Difficult to insert batteries
*   **設備維護**:
    *   #1 Wax blockage
    *   #54 Hassle cleaning blockages
    *   #60 Gets wet and don't know how to fix
*   **與其他物品干擾**:
    *   #12 Flicks off when taking off glasses
    *   #77 Doesn’t sit properly with glasses
    *   #58 Moulds work out when chewing

### 4.2 感受與心理 (Feelings & Psychology)
*   **期望落差**:
    *   #7 Unrealistic expectations
    *   #16 Expects more than HAs can provide
*   **外觀與舒適度**:
    *   #14 Looks clunky
    *   #18 Uncomfortable / #79 Hurts ear / #69 Itches
*   **成本效益感知**:
    *   #67 Disappointed given the cost
    *   #30 Frustrated at cost of batteries

### 4.3 資訊與訓練 (Information)
*   **缺乏指導**:
    *   #42 Clinician did not provide info on all features
    *   #57 Did not demonstrate how to clean
    *   #80 Unsure how to use with phone
*   **資訊過載**:
    *   #41 Overwhelmed with amount of information
    *   #25 Cannot memorize everything

> [!TIP]
> **DSPy 應用建議**:
> 在生成測試案例或模擬使用者行為時，應隨機注入「全局性挑戰」作為干擾變數。例如：使用者試圖在 SC-02 (吵雜餐廳) 進行對話，但同時面臨 #18 (耳朵不適) 和 #52 (擔心電池沒電) 的心理壓力。
