# AAA Standards of Practice for Audiology (2023)
**Source**: American Academy of Audiology (2023)
**Applicability**: Adult & Pediatric Hearing Aid Fitting

## 1. 評估與治療計畫 (Assessment & Treatment Planning)
- **全面評估**: 聽力師應進行完整的聽力評估，確認聽力損失的類型、程度與構形。
- **以患者為中心 (Patient-Centered Care)**: 治療計畫必須依據患者的溝通需求、生活型態、文化背景與個人偏好制定。
- **共同決策 (Shared Decision Making)**: 與患者（及家屬）共同設定實際可行的改善目標。

## 2. 技術驗配與驗證 (Technical Fitting & Verification)
*此階段確保助聽器的物理輸出符合聽力學標準。*

### A. 處方選擇 (Prescriptive Method)
- 必須使用經過驗證的處方公式（如 **NAL-NL2** 或 **DSL v5.0**）作為增益目標的基礎。

### B. 真耳測試 (Real-Ear Measures, REM)
- **黃金標準**: 必須使用探管麥克風測量 (Probe Microphone Measures) 來驗證助聽器在耳道內的實際輸出。
- **目標匹配**: 確保輕聲 (Soft)、中聲 (Average)、強聲 (Loud) 的輸入都能達到處方目標的可聽度，同時保持舒適。

### C. 最大輸出限制 (Maximum Power Output, MPO)
- **核心安全原則**: MPO 的設定必須確保助聽器的最大輸出**絕對不超過**患者的響度不適閾值 (Loudness Discomfort Levels, LDLs/UCLs)。
- **操作規範**: 必須在各個頻率上進行測量與確認，以防止聲音過大造成疼痛或進一步的聽力損傷。

## 3. 確認與成效評估 (Validation / Outcomes)
*此階段確認患者在真實生活中的獲益程度。*

- **主觀評估**: 使用標準化問卷 (如 COSI, APHAB, HHIE) 來量化患者的主觀滿意度與改善程度。
- **功能性增益**: 在無法進行 REM 時，或為了確認特定功能（如降噪、方向性麥克風）的效益，可進行功能性聽力測試。

## 5. 臨床實作協議 (Clinical Implementation / Algorithmic Protocols)
*Note: This section defines specific algorithmic actions derived from the AAA principles above to ensuring prompt safety responses in an automated system.*

### A. 緊急舒適協議 (Emergency Comfort Protocols)
**>>> CRITICAL SAFETY OVERRIDE <<<**
**原則來源**: AAA Section 2 (MPO Safety) & Section 3 (Validation/Comfort).

**觸發條件 (ANY ONE TRIGGERS IMMEDIATE #19 - MANDATORY)**:
1.  **極端負面詞彙 (MANDATORY TRIGGER)**: 
    - 中文: "痛", "爛透了", "受不了", "太吵", "尖銳", "快"
    - English: "Pain", "Terrible", "Sucks", "Unbearable", "Too loud", "Sharp", "Urgently"
2.  **情緒強度 (MANDATORY TRIGGER)**: 
    - Fury (憤怒), Anger (生氣), Panic (恐慌), High Frustration (極度挫折)

**執行規則 (MANDATORY - NO EXCEPTIONS)**:
- **一旦偵測到上述任一觸發條件，立即停止所有技術診斷**。
- **強制輸出**: `detected_problem.id = "#19"`, `scenario_id = "Global"`。
- **禁止推理 (DO NOT ATTEMPT)**:
  - 不得嘗試將「音質差」「聽不清楚」「尖銳」等技術問題視為主要問題。
  - 不得優先診斷 #5 (Difficulty Hearing) 或 #36 (Sound Quality)。
  - **緊急模式優先於技術精確度** (Comfort overrides Precision)。

**執行動作 (Actionable Steps)**:
1.  **MPO Reduction**: 立即降低 MPO **3-5 dB** (針對所有頻率或高頻)。這是防止物理傷害的第一道防線。
2.  **Global Gain Reduction**: 若 MPO 降低後仍有風險，降低整體增益 **3 dB**。
3.  **Maximum Noise Reduction**: 啟用最高等級降噪，以消除環境噪音造成的不適。
4.  **Transient Noise Reduction**: 開啟最大瞬態抑制 (Impulse Noise Reduction)。
。

### B. 適應期協議 (New User Adaptation Protocol)
**原則來源**: AAA Section 4 (Counseling/Acclimatization).
**觸發條件**:
**執行動作**:
1.  **Target Gain Adjustment**: 將 G65 (一般音量增益) 設定為處方目標的 **80%-90%** (或降低 2-3 dB)。
2.  **High Frequency Roll-off**: 輕微降低 3kHz 以上的高頻增益，減少「機械音」或「尖銳感」。

