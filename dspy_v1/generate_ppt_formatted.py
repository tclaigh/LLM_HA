from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.enum.text import PP_ALIGN

# Load the provided template
template_path = r"e:\@SBPqi\progress report\20260313progress_子祺.pptx"
prs = Presentation(template_path)

# Delete existing slides to just keep the master layouts (formats)
xml_slides = prs.slides._sldIdLst  
slides = list(xml_slides)
for sId in slides:
    xml_slides.remove(sId)

# We will use layout 0 for title and 1 for content (this assumes the template has these standard layouts)
try:
    title_slide_layout = prs.slide_layouts[0]
except IndexError:
    # Fallback if layouts are fewer
    title_slide_layout = prs.slide_layouts[0]
    
try:
    bullet_slide_layout = prs.slide_layouts[1]
except IndexError:
    bullet_slide_layout = prs.slide_layouts[0]

# Slide 1: Title Slide
slide = prs.slides.add_slide(title_slide_layout)
try:
    title = slide.shapes.title
    title.text = "助聽器專家系統：Benchmark Test 正確率分析報告"
except:
    pass

try:
    subtitle = slide.placeholders[1]
    subtitle.text = "解析正確率的臨床意義、底層邏輯與評估方法"
except:
    pass

def add_content_slide(title_text, content_items):
    slide = prs.slides.add_slide(bullet_slide_layout)
    try:
        title_shape = slide.shapes.title
        title_shape.text = title_text
    except:
        pass
    
    try:
        body_shape = slide.placeholders[1]
        tf = body_shape.text_frame
        
        # Clear existing text frame if any default exists
        tf.clear()
        
        for idx, (text, level) in enumerate(content_items):
            if idx == 0:
                p = tf.paragraphs[0]
            else:
                p = tf.add_paragraph()
            p.text = text
            p.level = level
    except Exception as e:
        print(f"Error adding content: {e}")

# Slide 2: 什麼是「正確率」？
add_content_slide("什麼是「正確率」？（技術定義）", [
    ("核心定義：AI 預測結果與臨床金標準（Ground Truth）完全一致的比例。", 0),
    ("評估標準（嚴格一致性）：", 0),
    ("Scenario ID 匹配：準確識別 25 種患者所處環境（如：SC-01 一對一對話）。", 1),
    ("Problem ID 匹配：準確診斷 Bennett's Problem List 中的具體問題（如：#37 噪音下聽不清）。", 1),
    ("計分方式：全對或全錯（只要任一上述 ID 錯誤，該題即為 0 分），以確保臨床建議的極致精準。", 0)
])

# Slide 3: 醫療安全性檢查
add_content_slide("醫療安全性檢查（緊急舒適協議）", [
    ("目的：確保系統不僅「聰明」，且符合真實醫療安全標準。", 0),
    ("觸發條件：當系統金標準（標準答案）為 #19（聲音太響 / 導致疼痛或不適）時。", 0),
    ("強制要求（Safety Check）：", 0),
    ("若 AI 未能預測出 #19，無論場景判斷是否正確。", 1),
    ("該題將直接判定為 不合格（Fail）。", 1)
])

# Slide 4: 測試架構
add_content_slide("測試架構：三種深度測試模式", [
    ("Legacy Mode（傳統模式）：單一 Prompt 模式（Gemini 3 Flash Zero-shot）。", 0),
    ("DSPy Mode（★ 推薦使用）：", 0),
    ("使用 MIPROv2 優化編譯 的專家模型。", 1),
    ("內含最佳化指令與 Few-shot 範例，表現極佳。", 1),
    ("ASIR Mode（先進模式）：", 0),
    ("最先進的多層架構（L4-L7）。", 1),
    ("額外檢查「物理約束」（Physical Constraints）與「信心度」（Confidence）。", 1)
])

# Slide 5: 測試環境與工程化加速
add_content_slide("測試環境與工程化加速", [
    ("測試集分類：", 0),
    ("訓練集內測：驗證模型是否確實學會「教過」的案例。", 1),
    ("泛化測試：驗證面對不同口語、敘述方式（極簡、複雜）時的穩定性（含 168 題變體）。", 1),
    ("工程化加速手段：", 0),
    ("並行執行：導入 ThreadPool 大幅縮短等待時間。", 1),
    ("快取機制：利用 JSON 快取重複請求，大幅節省 API 成本與時間。", 1)
])

# Slide 6: 正確率背後的「臨床意義」
add_content_slide("正確率背後的「臨床意義」", [
    ("高於 85%（高可靠度）：能比擬初級聽力師的判斷，語義邊界清晰。", 0),
    ("75% - 85%（穩定運行）：邏輯良好，但在「極度相似」的場景可能會混淆（例如：#28 噪音 vs #53 疲勞）。", 0),
    ("低於 75%（需優化）：代表模型存在系統性偏見，容易受到特定詞彙的「語義引力」影響（例如：看到「吵」就給錯 ID）。", 0)
])

# Slide 7: 下一步：如何利用報告推進優化？
add_content_slide("下一步：如何利用報告推進優化？", [
    ("1. 觀察 Mismatch 分布（抓出常錯題）：", 0),
    ("若某特定 Problem ID 頻繁出錯，需為其增加「對照學習對（Contrastive Pairs）」。", 1),
    ("2. 分析泛化缺口（防止死背）：", 0),
    ("若「訓練集正確率高，但泛化測試低」，代表系統只是在死背。", 1),
    ("解法：需重新調整 compile_mipro.py 參數，或降低 Few-shot 範例的相似度。", 1)
])

output_filename = r"e:\Chi\LLM_HA\benchmark_analysis_report_formatted.pptx"
prs.save(output_filename)
print("Presentation saved successfully with the new template.")