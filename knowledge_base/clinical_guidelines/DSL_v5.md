# DSL v5.0 Clinical Guidelines
**Source**: Western University (Canada)
**Type**: Desired Sensation Level (v5.0)

## 核心原理
DSL (Desired Sensation Level) v5.0 的核心目標是確保所有頻率的語音訊號都能進入使用者的**聽覺動態範圍 (Dynamic Range)** 內，使其可聽 (Audible) 且舒適。與 NAL-NL2 相比，DSL 更強調**可聽度 (Audibility)**，特別是在高頻與低輸入音量下。

## 關鍵參數調整規則

### 1. 兒童 vs 成人 (Target Populations)
DSL v5 是目前**兒童驗配 (Pediatric Fitting)** 的黃金標準。
- **兒童模式 (DSL Child)**: 提供更多的整體增益，由其是高頻，以確保語言學習所需的語音細節不被遺漏。
- **成人模式 (DSL Adult)**: 稍微降低增益以符合成人的舒適度偏好，逐漸接近 NAL-NL2 的響度感受。

### 2. 輸出限制 (Output Limiting / MPO)
DSL 對於 MPO (Maximum Power Output) 的設定非常嚴謹，旨在防止強聲造成的聽力損傷 (Noise Induced Hearing Loss)，同時確保最大動態範圍。
- **MPO Targets**: 根據使用者的 UCL (Uncomfortable Loudness Level) 精確設定。若未測量 UCL，則使用預測值但會偏保守。

### 3. 頻率響應差異 (vs NAL-NL2)
- **低頻**: DSL 通常提供**較多的低頻增益**，保留環境氛圍感與語音基頻 (Fundamental Frequency)。
- **高頻**: 目標是最大化頻寬 (Bandwidth)，盡可能放大高頻語音線索。

## 適用情境
- **兒童**: 唯一推薦標準。
- **重度/極重度聽損**: 由於強調可聽度，對於重度聽損者，DSL 往往能提供比 NAL-NL2 更足夠的音量 (Headroom)。
- **安靜環境**: 在安靜環境下，DSL 提供的豐富聲音細節通常較受歡迎。

## 參數對照
- **G50/G80**: DSL 的壓縮策略傾向於 Curvilinear Compression，使得小聲增益 (G50) 與 大聲增益 (G80) 的比例與 NAL-NL2 不同，通常 G50 更高。
