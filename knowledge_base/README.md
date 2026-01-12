# AI 助聽器驗配知識庫

此目錄包含用於驅動 AI 助聽器調整建議的核心臨床知識與參數標準。

## 目錄結構

### 1. [Clinical Guidelines](clinical_guidelines/)
核心臨床處方公式與實務指引：
- **NAL-NL2.md**: 成人非線性驗配處方公式原理
- **DSL_v5.md**: 兒童與成人 DSL 驗配標準
- **AAA_guidelines.md**: 美國聽力學會臨床實務指引 (緊急情況、MPO 設定)

### 2. [Parameter Standards](parameter_standards/)
助聽器參數的技術定義與調整規範：
- **gain_curves.md**: 頻率增益曲線 (G50, G65, G80)
- **compression.md**: 動態範圍壓縮 (Compression Ratio, Kneepoint, Attack/Release)
- **mpo_standards.md**: 最大輸出限制 (MPO / SSPL90)

### 3. [Problem Mapping](problem_mapping/)
使用者問題與情境的對照表：
- (待建置) Bennett's 79 Problems 詳細定義
- (待建置) CoSS 場景特徵

## 使用方式
本知識庫供 System Prompt 在進行推理時引用 (RAG - Retrieval Augmented Generation)，以確保建議符合聽力學黃金標準。
