from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.enum.text import PP_ALIGN

def add_slide(prs, title_text, content_list):
    slide_layout = prs.slide_layouts[1]
    slide = prs.slides.add_slide(slide_layout)
    shapes = slide.shapes
    title_shape = shapes.title
    body_shape = shapes.placeholders[1]
    
    title_shape.text = title_text
    tf = body_shape.text_frame
    tf.word_wrap = True
    
    for i, item in enumerate(content_list):
        if i == 0:
            p = tf.paragraphs[0]
            p.text = item['text']
            p.level = item['level']
        else:
            p = tf.add_paragraph()
            p.text = item['text']
            p.level = item['level']

def main():
    prs = Presentation()

    # Slide 1: Title Slide
    title_slide_layout = prs.slide_layouts[0]
    slide = prs.slides.add_slide(title_slide_layout)
    title = slide.shapes.title
    subtitle = slide.placeholders[1]
    title.text = "ASIR 專業分析報告"
    subtitle.text = "聲學-語義互動與推理架構 (Acoustic-Semantic Interaction & Reasoning)\n2026-03-27"

    # Slide 2: ASIR 的核心用意 (Purpose)
    add_slide(prs, "ASIR 的核心用意", [
        {"text": "解決使用者主觀感受與助聽器 DSP 參數之間的溝通斷層。", "level": 0},
        {"text": "Shannon 切割 (Shannon Cut) 機制：", "level": 0},
        {"text": "物理世界 (L1-L3)：處理原始音訊與聲學特徵 (確定性演算法)。", "level": 1},
        {"text": "語義世界 (L4-L7)：處理感知、場景、策略與意圖 (LLM 驅動)。", "level": 1},
        {"text": "將人類語言翻譯為機器懂的精確參數調整。", "level": 0},
    ])

    # Slide 3: ASIR 七層架構說明
    add_slide(prs, "ASIR 七層架構說明", [
        {"text": "L7 意圖與偏好：偵測物理疼痛與長期偏好更新。", "level": 0},
        {"text": "L6 策略生成：診斷問題並生成臨床調整建議。", "level": 0},
        {"text": "L5 場景理解：識別具體 CoSS 場景 (如餐廳、交通工具)。", "level": 0},
        {"text": "L4 感知描述：結構化使用者主觀描述 (噪音、感知、情緒)。", "level": 0},
        {"text": "L3-L1 物理基礎：聲學特徵提取、信號處理與感測。", "level": 0},
    ])

    # Slide 4: 對專案的具體幫助 (1/2)
    add_slide(prs, "精度大幅提升與臨床專業性", [
        {"text": "精度優化：結合 LLM 推理與「硬性守門員」，達成 >95% 場景分類正確度。", "level": 0},
        {"text": "DSPy 優化：精確控制模型輸出格式與邏輯邊界，大幅降低幻覺。", "level": 0},
        {"text": "臨床導向：遵循 NAL-NL2 規範，建立「診斷優先樹」。", "level": 0},
        {"text": "可解釋性：每一層調整均提供完整「臨床理由」，確保透明度。", "level": 1},
    ])

    # Slide 5: 對專案的具體幫助 (2/2)
    add_slide(prs, "安全性保障與個性化適應", [
        {"text": "安全性協議 (Security First)：", "level": 0},
        {"text": "極嚴格檢測「物理疼痛」，一旦判定為 #19 即進入緊急模式。", "level": 1},
        {"text": "強制執行安全增益調整，跳過繁複推論，保護使用者。", "level": 1},
        {"text": "個性化學習：", "level": 0},
        {"text": "利用 Persistent Store 追蹤歷史紀錄與偏好。", "level": 1},
        {"text": "隨使用時間增加，調整建議將越來越貼合個人主觀細節。", "level": 1},
    ])

    # Slide 6: 未來開發方向
    add_slide(prs, "未來展望：優化與小型化", [
        {"text": "MIPRO/GEPA 編譯優化：自動生成最佳 Few-shot 範例。", "level": 0},
        {"text": "提升邊緣案例處理的穩定性與魯棒性。", "level": 1},
        {"text": "本地端小型化：", "level": 0},
        {"text": "研究將 L4 感知層遷移至本地小型模型。", "level": 1},
        {"text": "在保障隱私的同時，實現更快的反應速度與離線處理能力。", "level": 1},
    ])

    # Slide 7: 結語
    add_slide(prs, "結語", [
        {"text": "ASIR 標誌著專案正式邁向「模組化推理管道」的新階段。", "level": 0},
        {"text": "從單一 Prompt 推論進化為精密的聲學語義翻譯系統。", "level": 0},
        {"text": "未來將持續深化臨床 AI 的精準度與安全性。", "level": 0},
    ])

    ppt_filename = "ASIR_Analysis_Report.pptx"
    prs.save(ppt_filename)
    print(f"Presentation saved as {ppt_filename}")

if __name__ == "__main__":
    main()
