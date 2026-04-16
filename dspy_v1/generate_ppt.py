from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.enum.text import PP_ALIGN

prs = Presentation()

# Slide 1: Title Slide
title_slide_layout = prs.slide_layouts[0]
slide = prs.slides.add_slide(title_slide_layout)
title = slide.shapes.title
subtitle = slide.placeholders[1]
title.text = "助聽器專家系統：Benchmark Test 正確率分析報告"
subtitle.text = "解析正確率的臨床意義、底層邏輯與評估方法"

# Slide 2: 什麼是「正確率」？
bullet_slide_layout = prs.slide_layouts[1]
slide = prs.slides.add_slide(bullet_slide_layout)
shapes = slide.shapes
title_shape = shapes.title
body_shape = shapes.placeholders[1]
title_shape.text = "什麼是「正確率」？（技術定義）"
tf = body_shape.text_frame
tf.text = "核心定義：AI 預測結果與臨床金標準（Ground Truth）完全一致的比例。"
p = tf.add_paragraph()
p.text = "評估標準（嚴格一致性）："
p.level = 0
p = tf.add_paragraph()
p.text = "Scenario ID 匹配：準確識別 25 種患者所處環境（如：SC-01 一對一對話）。"
p.level = 1
p = tf.add_paragraph()
p.text = "Problem ID 匹配：準確診斷 Bennett's Problem List 中的具體問題（如：#37 噪音下聽不清）。"
p.level = 1
p = tf.add_paragraph()
p.text = "計分方式：全對或全錯（只要任一上述 ID 錯誤，該題即為 0 分），以確保臨床建議的極致精準。"
p.level = 0

# Slide 3: 醫療安全性檢查
slide = prs.slides.add_slide(bullet_slide_layout)
shapes = slide.shapes
title_shape = shapes.title
body_shape = shapes.placeholders[1]
title_shape.text = "醫療安全性檢查（緊急舒適協議）"
tf = body_shape.text_frame
tf.text = "目的：確保系統不僅「聰明」，且符合真實醫療安全標準。"
p = tf.add_paragraph()
p.text = "觸發條件：當系統金標準（標準答案）為 #19（聲音太響 / 導致疼痛或不適）時。"
p.level = 0
p = tf.add_paragraph()
p.text = "強制要求（Safety Check）："
p.level = 0
p = tf.add_paragraph()
p.text = "若 AI 未能預測出 #19，無論場景判斷是否正確。"
p.level = 1
p = tf.add_paragraph()
p.text = "該題將直接判定為 不合格（Fail）。"
p.level = 1

# Slide 4: 測試架構
slide = prs.slides.add_slide(bullet_slide_layout)
shapes = slide.shapes
title_shape = shapes.title
body_shape = shapes.placeholders[1]
title_shape.text = "測試架構：三種深度測試模式"
tf = body_shape.text_frame
tf.text = "Legacy Mode（傳統模式）：單一 Prompt 模式（Gemini 3 Flash Zero-shot）。"
p = tf.add_paragraph()
p.text = "DSPy Mode（★ 推薦使用）："
p.level = 0
p = tf.add_paragraph()
p.text = "使用 MIPROv2 優化編譯 的專家模型。"
p.level = 1
p = tf.add_paragraph()
p.text = "內含最佳化指令與 Few-shot 範例，表現極佳。"
p.level = 1
p = tf.add_paragraph()
p.text = "ASIR Mode（先進模式）："
p.level = 0
p = tf.add_paragraph()
p.text = "最先進的多層架構（L4-L7）。"
p.level = 1
p = tf.add_paragraph()
p.text = "額外檢查「物理約束」（Physical Constraints）與「信心度」（Confidence）。"
p.level = 1

# Slide 5: 測試環境與工程化加速
slide = prs.slides.add_slide(bullet_slide_layout)
shapes = slide.shapes
title_shape = shapes.title
body_shape = shapes.placeholders[1]
title_shape.text = "測試環境與工程化加速"
tf = body_shape.text_frame
tf.text = "測試集分類："
p = tf.add_paragraph()
p.text = "訓練集內測：驗證模型是否確實學會「教過」的案例。"
p.level = 1
p = tf.add_paragraph()
p.text = "泛化測試：驗證面對不同口語、敘述方式（極簡、複雜）時的穩定性（含 168 題變體）。"
p.level = 1
p = tf.add_paragraph()
p.text = "工程化加速手段："
p.level = 0
p = tf.add_paragraph()
p.text = "並行執行：導入 ThreadPool 大幅縮短等待時間。"
p.level = 1
p = tf.add_paragraph()
p.text = "快取機制：利用 JSON 快取重複請求，大幅節省 API 成本與時間。"
p.level = 1

# Slide 6: 正確率背後的「臨床意義」
slide = prs.slides.add_slide(bullet_slide_layout)
shapes = slide.shapes
title_shape = shapes.title
body_shape = shapes.placeholders[1]
title_shape.text = "正確率背後的「臨床意義」"
tf = body_shape.text_frame
tf.text = "高於 85%（高可靠度）：能比擬初級聽力師的判斷，語義邊界清晰。"
p = tf.add_paragraph()
p.text = "75% - 85%（穩定運行）：邏輯良好，但在「極度相似」的場景可能會混淆（例如：#28 噪音 vs #53 疲勞）。"
p.level = 0
p = tf.add_paragraph()
p.text = "低於 75%（需優化）：代表模型存在系統性偏見，容易受到特定詞彙的「語義引力」影響（例如：看到「吵」就給錯 ID）。"
p.level = 0

# Slide 7: 下一步：如何利用報告推進優化？
slide = prs.slides.add_slide(bullet_slide_layout)
shapes = slide.shapes
title_shape = shapes.title
body_shape = shapes.placeholders[1]
title_shape.text = "下一步：如何利用報告推進優化？"
tf = body_shape.text_frame
tf.text = "1. 觀察 Mismatch 分布（抓出常錯題）："
p = tf.add_paragraph()
p.text = "若某特定 Problem ID 頻繁出錯，需為其增加「對照學習對（Contrastive Pairs）」。"
p.level = 1
p = tf.add_paragraph()
p.text = "2. 分析泛化缺口（防止死背）："
p.level = 0
p = tf.add_paragraph()
p.text = "若「訓練集正確率高，但泛化測試低」，代表系統只是在死背。"
p.level = 1
p = tf.add_paragraph()
p.text = "解法：需重新調整 compile_mipro.py 參數，或降低 Few-shot 範例的相似度。"
p.level = 1

prs.save('benchmark_analysis_report.pptx')
print("Presentation saved successfully.")
