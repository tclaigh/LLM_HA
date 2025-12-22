# 語音驅動助聽器參數調整系統設計指南

本指南說明如何構建一個由 LLM 驅動的系統，將使用者的語音反饋轉化為精確的助聽器調整參數，並深度利用 `DSPy 場景庫` 來提升準確度。

## 系統架構概觀

```mermaid
graph TD
    User[使用者語音] -->|Gemini 1.5 Pro/Flash| Understanding[語音轉錄 + 意圖理解]
    Understanding -->|Context| Library[DSPy 場景庫]
    Library -->|Retrieval| Context[場景特徵與調整策略]
    Context -->|DSPy Module| Tuning[參數調整生成]
    Tuning -->|JSON| HA_API[助聽器 API]
    HA_API -->|Update| HA[助聽器]
```

## 實作五大步驟

### 步驟 1 & 2: 多模態語音理解 (Multimodal Understanding Layer)
*   **目標**: 直接從語音中提取文字內容、情緒語氣以及場景意圖。
*   **工具**: **Google Gemini 1.5 Pro 或 Flash** (原生支援 Audio 輸入)。
*   **優勢**:
    *   **簡化架構**: 不再需要獨立的 ASR (Whisper) 模型，Gemini 可同時完成「聽寫」與「理解」。
    *   **情緒感知**: Gemini 能直接分析語音的語氣（如急促、憤怒、猶豫），這對於判斷助聽器問題（如聲音過大導致的不適）比純文字更準確。
    *   **Prompt 範例**:
        > "請分析這段語音。1. 轉錄文字。 2. 判斷使用者的情緒 (焦慮/生氣/平靜)。 3. 根據 `DSPy 場景庫`，識別這是哪個 CoSS 場景 (如 SC-02) 以及 Bennett 問題 (如 #37)。"

### 步驟 3: 參數映射策略 (Reasoning Layer)

### 步驟 3: 參數映射策略 (Reasoning Layer)
*   **目標**: 決定具體的聲學參數調整 (Gain, Compression, Noise Reduction)。
*   **核心邏輯**: 建立「症狀-解法」對照表 (Audiological Mapping)。
    *   *範例*: 若識別為 `SC-02 (吵雜餐廳)` + `#37 (噪音下聽不清)` -> 策略：提升降噪等級 (NR +3dB)，增加方向性 (Beamforming: Narrow)，稍微降低低頻增益 (Low Cut)。
*   **DSPy Signature**: `ScenarioID, ProblemID, CurrentSettings -> AdjustmentActions`

### 步驟 4: 格式化輸出與執行 (Action Layer)
*   **目標**: 產出助聽器韌體可讀的格式 (如 JSON)。
*   **格式**:
    ```json
    {
      "target_band": "high_freq",
      "adjustment_db": -2,
      "feature_toggle": {"noise_reduction": "max"}
    }
    ```

### 5. 評估與優化 (Optimization Layer)
*   **目標**: 確保調整有效且安全。
*   **利用 DSPy 場景庫**: 使用場景庫中的描述生成「合成數據集」來測試 LLM 的調整邏輯是否符合聽力學原則。

---

## 如何利用 `DSPy 場景庫` 達到更好效果？

這份場景庫是您系統的**知識核心 (Ground Truth)**，能透過以下三種方式大幅提升效果：

### 1. 增強檢索生成 (RAG) - *提供上下文*
當使用者說「我在聽音樂時覺得聲音破破的」：
1.  系統檢索場景庫，找到 `SC-15 (現場音樂會)` 或 `SC-18 (在家聽音樂)`。
2.  讀取庫中對應的 Bennett 問題 `#11 (Music distorts)`。
3.  **LLM 獲得提示**: 「此場景的挑戰是動態範圍被壓縮，解法應是關閉降噪、開啟音樂模式、增加 MPO (最大輸出)。」
4.  **結果**: 比單純依靠 LLM 常識更專業的聽力學調整。

### 2. DSPy Few-Shot Learning - *訓練範例*
您可以利用場景庫自動生成高品質的訓練範例 (Few-Shot Examples) 給 DSPy 優化器 (Teleprompter)：
*   **Input**: "風聲大到我頭痛" (源自 `SC-24` + `#76`)
*   **Reasoning**: 識別為風切噪音問題，Bennett #76。
*   **Output**: `{"wind_block": "on", "low_freq_gain": "-3dB"}`
*   **效果**: 讓模型在處理模糊指令時，能參考庫中的標準案例，做出更穩定的判斷。

### 3. 自動化評估 (Automated Evaluation)
使用場景庫中的「挑戰描述」作為評估標準。
*   建立一個 DSPy Metric：檢查 LLM 產出的調整參數，是否真正解決了該場景 (CoSS) 下的特定挑戰 (Bennett)。
*   例如：若場景是 `SC-03 (車內)`，但 LLM 建議「關閉方向性麥克風」，Metric 會判定為 Fail（因為車內需要聚焦前方或特定方向），進而自動修正 Prompt。

## 建議下一步
1.  **建立映射表**: 定義每個 Bennett 問題對應的「標準聽力學調整動作」。
2.  **撰寫 DSPy Module**: 實作上述的 `User -> Scenario` 和 `Scenario -> Adjustment` 模組。
3.  **生成測試集**: 從場景庫中提取 50 個典型案例，測試系統的反應。

## 參考標準與規範 (Standards & Guidelines)

本系統的「Audiological Best Practices」並非憑空杜撰，而是依據以下權威規章與學術研究整合而成：

1.  **臨床指引 (Clinical Guidelines)**:
    *   **AAA (American Academy of Audiology)**: *Guidelines for the Audiologic Management of Adult Hearing Impairment*. 強調以患者為中心 (Patient-Centered) 的評估與個體化調整。
    *   **BSA (British Society of Audiology)**: *Guidance on the Verification of Hearing Devices*. 提供具體的驗證程序與誤差容許範圍。
    *   **IHAFF (Independent Hearing Aid Fitting Forum)**: 提倡標準化的助聽器選配協議與成效評估。

2.  **聽力學原理與處方公式 (Principles & Prescriptions)**:
    *   **NAL-NL2 (National Acoustic Laboratories)**: 目前最通用的驗配公式，其核心原則是「在不超過響度不適閾值 (Loudness Discomfort Level) 的前提下最大化語音清晰度」。我們的參數調整策略 (如降噪、增益壓縮) 均需符合 NAL-NL2 的響度平衡原則。
    *   **Cocktail Party Effect 研究**: 關於雙耳聽覺處理與方向性麥克風效益的基礎聲學研究。

3.  **問題分類學 (Problem Taxonomy)**:
    *   **Bennett et al. (2018, 2020)**: 本專案的核心基礎。該研究系統性地整理了助聽器使用者的真實抱怨，並將其分類 (Management, Sound Quality等)。我們將這些臨床發現轉化為系統可識別的 `Problem ID`。

4.  **製造商最佳調整慣例 (Manufacturer Best Practices)**:
    *   各大助聽器大廠 (Phonak, Oticon, Resound等) 在其 Fitting Software 中採用的通用調整邏輯 (例如：噪音環境下自動切換指向性、音樂模式下關閉降噪等)。系統旨在模擬資深聽力師使用這些軟體時的決策過程。
