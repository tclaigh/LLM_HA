# NAL-NL2 Clinical Guidelines
**Source**: National Acoustic Laboratories (Australia)
**Type**: Non-linear Fitting Prescription

## 核心原理
NAL-NL2 (National Acoustic Laboratories - Non-Linear 2) 是目前成人助聽器驗配最廣泛使用的處方公式。其核心目標是**最大化語言可懂度 (Speech Intelligibility)**，同時將整體響度限制在一般聽力正常者的舒適範圍內。

## 關鍵參數調整規則

### 1. 增益目標 (Gain Targets)
- **G50 (50 dB SPL Input)**: 針對輕柔語音的增益。NAL-NL2 給予較多增益以確保可聽度 (Audibility)，但也考慮到壓縮比限制。
- **G65 (65 dB SPL Input)**: 針對一般對話音量的增益。這是最核心的調整點。
- **G80 (80 dB SPL Input)**: 針對大聲語音的增益。增益量較少，以避免響度不適。

### 2. 頻率響應 (Frequency Response)
- **低頻 (Low Frequencies)**: NAL-NL2 相比 DSL v5 傾向於減少低頻增益，以避免向上遮蔽效應 (Upward Spread of Masking)，特別是在噪聲環境中。
- **高頻 (High Frequencies)**: 強調 1kHz - 4kHz 的語音重要頻帶。對於極高頻 (>6kHz)，若聽力損失過重，則建議移頻 (Frequency Lowering) 而非過度放大。

### 3. 壓縮特性 (Compression)
- **Compression Ratio (CR)**: 隨聽力損失程度增加而增加。
  - 輕度損失: CR < 2.0
  - 中重度損失: CR 2.0 - 3.0
- **Attack/Release Time**: 建議使用慢速釋放 (Slow Acting Compression) 以保持語音包絡 (Envelope) 的自然度，但在突發噪音下需結合快速瞬態抑制。

## 4. 進階微調參數 (Advanced Key Findings from Keidser et al., 2011)

### 聲調語言修正 (Tonal Language Correction)
- **原理**: 聲調語言（如中文、泰文）的語義依賴低頻基頻 (Fundamental Frequency)。
- **調整**: 對於中文使用者，應提供**較多的低頻增益** (G50_low_freq 增加 1-2 dB)，以確保聲調辨識度。這有別於傳統英語為主的公式。

### 性別差異 (Gender Corrections)
- **原理**: 女性聽損者平均偏好較少的增益，可能與對響度的生理敏感度或心理偏好有關。
- **調整**:
  - **女性**: 目標增益減少 ~1 dB (or -2 dB 相對於男性)。
  - **男性**: 目標增益增加 ~1 dB。

### 經驗值適應 (Experience Level)
- **原理**: 新用戶 (New Users) 尚未適應放大的聲音，對高頻與整體音量耐受度較低。
- **調整**:
  - **新用戶**: 初始設定建議比目標值**低 3 dB** (G65 -3dB)，再於 2-4 週內逐步恢復。
  - **資深用戶**: 直接使用 NAL-NL2 目標值。

## 適用情境
- **成人驗配**: 首選處方。
- **語言理解優先**: 在安靜與噪音環境中皆以語音清晰度為最優先考量。
- **舒適度**: 透過減少低頻與限制整體響度，提供較佳的配戴舒適度。
