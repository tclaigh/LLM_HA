# Compression Parameters (WDRC)
**Standard**: Wide Dynamic Range Compression (ANSI S3.22)

## 1. Compression Ratio (CR)
壓縮比定義了輸入音量變化與輸出音量變化的比例。
- **線性 (Linear, CR = 1.0)**: 輸入增加 10dB，輸出增加 10dB。適用於導電性聽損或音樂模式。
- **輕度壓縮 (CR 1.1 - 1.9)**: 輕度聽損，保留較多動態範圍。
- **標準壓縮 (CR 2.0 - 2.9)**: 中度感音神經性聽損，最常見設定。
- **重度壓縮 (CR 3.0+)**: 重度聽損或響度重振 (Recruitment) 現象嚴重者。

## 2. Attack / Release Time (動態參數)
- **Attack Time (啟動時間)**: 壓縮器對強聲反應的速度。
  - **Fast (<10ms)**: 防止突發強聲造成不適 (如 AAA Guidelines 建議)。
  - **Slow (>50ms)**: 保持語音包絡。
- **Release Time (釋放時間)**: 壓縮器停止作用恢復增益的速度。
  - **Fast (<200ms)**: 適合快速變化的語音，但可能造成 "Pumping" 效應。
  - **Slow (>1000ms)**: 音質較自然，但可能在強聲後短暫聽不到弱聲 (Audibility dip)。
  - **Adaptive**: 自動調整釋放時間，目前主流技術。

## 3. Knee Point (壓縮膝點)
- **Low TK (<45 dB SPL)**: 壓縮作用及於微弱聲音。增加微弱聲音的可聽度。
- **High TK (>60 dB SPL)**: 僅對大聲進行壓縮。類似於線性放大但有限制保護。
