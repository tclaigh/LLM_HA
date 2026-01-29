# -*- coding: utf-8 -*-
"""
DSPy Modules for Hearing Aid Expert System

此模組定義了 DSPy Signatures 和 Modules 用於助聽器調整推論。
使用 BootstrapFewShot 編譯後可自動優化 Prompt 和 Few-Shot 範例。
"""

import dspy
import json
from pathlib import Path
from typing import Optional

# 取得專案路徑
BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent if BASE_DIR.name == "voice_to_json_app" else BASE_DIR


# ============================================================================
# DSPy Signatures - 定義輸入/輸出 Schema
# ============================================================================

class HearingAidAnalysisSignature(dspy.Signature):
    """你是一位專業聽力師 AI 助手。根據使用者描述的聽力問題，識別場景和問題類型，並提供參數調整建議。
    
    ## 場景庫
    {scenario_library}
    
    ## 調整規則
    {adjustment_rules}
    """
    
    # 輸入欄位
    user_input: str = dspy.InputField(
        desc="使用者描述的聽力問題或抱怨，可能是中文或英文"
    )
    
    # 輸出欄位 - 將規則下放到 desc 中
    scenario_id: str = dspy.OutputField(
        desc="""識別的 CoSS 場景 ID (如 SC-02, SC-07)。
        規則：
        - SC-02：餐廳/吵雜環境中的一對一對話
        - SC-07：雞尾酒會/派對/群體對話
        - Global：僅用於極短且高度負面的輸入 (中文≤10字，英文≤5詞)
        若無法識別則使用 'Global'"""
    )
    
    problem_id: str = dspy.OutputField(
        desc="""識別的 Bennett 問題 ID，須以 # 開頭。
        關鍵區分規則：
        - #4 (Soft sounds too loud)：安靜環境 + 微弱持續機械聲 (時鐘、冰箱) = 增益過高
        - #28 (Unwanted sounds)：吵雜環境 + 環境噪音遮蔽語音 = 噪音問題
        - #37 (Speech in noise)：社交場合聽不清語音
        - #5 (Specific person)：僅用於個人語音特徵問題 (聲音太輕、口音)
        - #19 (Too loud/Pain)：整體過大、疼痛、緊急舒適需求
        回音處理：大空間回音歸類為 #37，非 #5"""
    )
    
    emotion: str = dspy.OutputField(
        desc="偵測到的使用者情緒 (Frustrated, Neutral, Pain, Angry)。若表達極端負面情緒（痛、爛透了），應優先考慮 #19"
    )
    
    reasoning: str = dspy.OutputField(
        desc="""Chain-of-Thought 推論過程。必須包含：
        1. 環境判斷：安靜 or 吵雜
        2. 聲源分析：機械音/環境噪音/語音
        3. 說話者分析：一對一 or 群體
        4. 衝突檢查：是否有矛盾需求"""
    )
    
    adjustment_json: str = dspy.OutputField(
        desc="JSON 格式的參數調整建議，包含 action_summary 和 parameters 欄位"
    )


# ============================================================================
# 資源載入函式
# ============================================================================

def load_scenario_library() -> str:
    """載入 DSPy 場景庫內容"""
    scenario_path = PROJECT_ROOT / "dspy_scenario_library.md"
    if scenario_path.exists():
        return scenario_path.read_text(encoding="utf-8")
    return "Scenario library not found."


def load_adjustment_rules() -> dict:
    """載入調整規則 JSON"""
    rules_path = BASE_DIR / "adjustment_rules.json"
    if BASE_DIR.name != "voice_to_json_app":
        rules_path = PROJECT_ROOT / "voice_to_json_app" / "adjustment_rules.json"
    
    if rules_path.exists():
        return json.loads(rules_path.read_text(encoding="utf-8"))
    return {"mappings": {}}


def load_knowledge_base() -> str:
    """載入臨床知識庫"""
    kb_content = ""
    kb_files = [
        "knowledge_base/clinical_guidelines/AAA_guidelines.md",
        "knowledge_base/parameter_standards/mpo_standards.md",
    ]
    for file_rel_path in kb_files:
        full_path = PROJECT_ROOT / file_rel_path
        if full_path.exists():
            kb_content += f"\n### {full_path.name}\n{full_path.read_text(encoding='utf-8')}\n"
    return kb_content


# 預載入資源 (模組匯入時執行一次)
SCENARIO_LIBRARY = load_scenario_library()
ADJUSTMENT_RULES = load_adjustment_rules()
KNOWLEDGE_BASE = load_knowledge_base()


# ============================================================================
# DSPy Module - 封裝推論邏輯
# ============================================================================

class HearingAidExpert(dspy.Module):
    """助聽器專家 DSPy Module
    
    使用 Chain-of-Thought 進行推論，識別場景和問題，並提供調整建議。
    規則指引已分散到各 OutputField 的 desc 中以提高輸出完整性。
    """
    
    def __init__(self):
        super().__init__()
        
        # 注入場景庫和調整規則到 docstring
        formatted_doc = HearingAidAnalysisSignature.__doc__.format(
            scenario_library=SCENARIO_LIBRARY,
            adjustment_rules=json.dumps(list(ADJUSTMENT_RULES.get("mappings", {}).keys()), ensure_ascii=False)
        )
        
        # 定義詳細的 Field desc (從 HearingAidAnalysisSignature 複製)
        scenario_desc = """識別的 CoSS 場景 ID (如 SC-02, SC-07)。
        規則：
        - SC-02：餐廳/吵雜環境中的一對一對話
        - SC-07：雞尾酒會/派對/群體對話
        - Global：僅用於極短且高度負面的輸入 (中文≤10字，英文≤5詞)
        若無法識別則使用 'Global'"""
        
        problem_desc = """識別的 Bennett 問題 ID，須以 # 開頭。
        關鍵區分規則：
        - #4 (Soft sounds too loud)：僅限「安靜環境」+「微弱持續機械聲」(如時鐘、冰箱) 令人煩躁。若為「聽不見小聲語音」，請選 #5 或 #78。
        - #2 (Sudden Loud)：突發、短暫的巨大聲響 (如喇叭聲、關門聲) 導致嚇一跳 (Startle)。
        - #28 (Unwanted sounds)：吵雜環境 + 環境噪音遮蔽語音 = 噪音問題
        - #37 (Speech in noise)：社交場合聽不清語音
        - #5 (Specific person)：僅用於個人語音特徵問題 (聲音太輕、口音)
        - #19 (Too loud/Pain)：持續性的整體聲音過大或物理疼痛。若為突發聲響請選 #2。
        回音處理：大空間回音歸類為 #37，非 #5"""
        
        reasoning_desc = """Chain-of-Thought 推論過程。必須包含：
        1. 環境判斷：安靜 or 吵雜
        2. 聲源分析：機械音/環境噪音/語音
        3. 關鍵字陷阱檢查：
           - "Soft sounds" 是指 "太吵"(#4) 還是 "聽不到"(#5/#78)？
           - "Loud" 是指 "突發嚇一跳"(#2) 還是 "持續太大聲"(#19)？
        4. 衝突檢查：是否有矛盾需求"""
        
        # 建立包含 Context 的新 Signature
        signature_with_context = type(
            'HearingAidAnalysisSignatureWithContext',
            (dspy.Signature,),
            {
                '__doc__': formatted_doc,
                '__annotations__': {
                    'user_input': str,
                    'scenario_id': str,
                    'problem_id': str,
                    'emotion': str,
                    'reasoning': str,
                    'adjustment_json': str,
                },
                'user_input': dspy.InputField(desc="使用者描述的聽力問題或抱怨，可能是中文或英文"),
                'scenario_id': dspy.OutputField(desc=scenario_desc),
                'problem_id': dspy.OutputField(desc=problem_desc),
                'emotion': dspy.OutputField(desc="偵測到的使用者情緒 (Frustrated, Neutral, Pain, Angry)。若表達極端負面情緒，應優先考慮 #19"),
                'reasoning': dspy.OutputField(desc=reasoning_desc),
                'adjustment_json': dspy.OutputField(desc="JSON 格式的參數調整建議，包含 action_summary 和 parameters 欄位"),
            }
        )
        
        # 使用包含 Context 的 Signature
        self.analyzer = dspy.ChainOfThought(signature_with_context)
        
        # 儲存規則對照表
        self.rules = ADJUSTMENT_RULES.get("mappings", {})
    
    def forward(self, user_input: str) -> dspy.Prediction:
        """執行助聽器問題分析
        
        Args:
            user_input: 使用者輸入的問題描述（純文本，不包含 Context）
            
        Returns:
            dspy.Prediction 包含 scenario_id, problem_id, emotion, reasoning, adjustment_json
        
        重要：Context 已在 Signature 的 docstring 中，此處只傳遞純 user_input。
        這確保 Few-Shot 範例中不會重複包含 Context，大幅縮減 Prompt 長度。
        """
        # 直接執行分析，Context 已在 Signature 中
        result = self.analyzer(user_input=user_input)
        
        # 後處理：若 problem_id 在規則表中，使用規則表的 adjustment
        problem_id = result.problem_id.strip()
        if problem_id in self.rules:
            rule_adjustment = self.rules[problem_id]["adjustment"]
            result.adjustment_json = json.dumps(rule_adjustment, ensure_ascii=False, indent=2)
        
        return result
    
    def to_api_response(self, prediction: dspy.Prediction) -> dict:
        """將 DSPy Prediction 轉換為 API 回應格式
        
        Args:
            prediction: DSPy 預測結果
            
        Returns:
            API 格式的 dict
        """
        # 解析 adjustment_json
        try:
            adjustment = json.loads(prediction.adjustment_json)
        except (json.JSONDecodeError, AttributeError):
            adjustment = {
                "action_summary": "無法解析調整建議",
                "parameters": {},
                "clinical_notes": str(prediction.adjustment_json)
            }
        
        return {
            "analysis": {
                "transcript": prediction.user_input if hasattr(prediction, 'user_input') else "",
                "emotion": prediction.emotion,
                "detected_scenario": {
                    "id": prediction.scenario_id,
                    "description": ""
                },
                "detected_problem": {
                    "id": prediction.problem_id,
                    "description": ""
                }
            },
            "thought_process": {
                "thinking_content": prediction.reasoning
            },
            "adjustment": adjustment
        }


# ============================================================================
# 工廠函式 - 用於載入編譯後的模組
# ============================================================================

def load_compiled_expert(compiled_path: Optional[Path] = None) -> HearingAidExpert:
    """載入編譯後的 HearingAidExpert Module
    
    Args:
        compiled_path: 編譯檔案路徑，預設為 PROJECT_ROOT/compiled_expert.json
        
    Returns:
        載入權重的 HearingAidExpert 實例
    """
    if compiled_path is None:
        compiled_path = PROJECT_ROOT / "compiled_expert.json"
    
    expert = HearingAidExpert()
    
    if compiled_path.exists():
        expert.load(str(compiled_path))
        print(f"[DSPy] Loaded compiled expert from {compiled_path}")
    else:
        print(f"[DSPy] No compiled expert found at {compiled_path}, using uncompiled module")
    
    return expert


# ============================================================================
# 測試用主程式
# ============================================================================

if __name__ == "__main__":
    # 簡單測試
    print("Testing HearingAidExpert Module...")
    print(f"Scenario Library loaded: {len(SCENARIO_LIBRARY)} chars")
    print(f"Adjustment Rules loaded: {len(ADJUSTMENT_RULES.get('mappings', {}))} rules")
    print(f"Knowledge Base loaded: {len(KNOWLEDGE_BASE)} chars")
    
    # 注意：實際執行需要先設定 dspy.configure(lm=...)
    print("\nModule structure test passed!")
