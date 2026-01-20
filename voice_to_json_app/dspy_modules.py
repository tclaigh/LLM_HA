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
    """你是一位專業聽力師 AI 助手。
    
    根據使用者描述的聽力問題，識別場景 (CoSS Scenario) 和問題類型 (Bennett Problem)，
    並提供具體的助聽器參數調整建議。
    
    ## 場景庫 (CoSS Scenarios)
    使用以下場景庫來識別使用者的情境：
    {scenario_library}
    
    ## 調整規則
    當識別到以下 Problem ID 時，必須使用對應的參數：
    {adjustment_rules}
    
    ## 臨床知識
    {knowledge_base}
    
    ## 緊急舒適規則
    ⚠️ CRITICAL: 若使用者表達極端負面情緒（痛、爛透了、受不了、要哭了），
    強制使用 #19 (Too Loud/Painful)，立即降低 MPO 和增益以確保安全。
    """
    
    # 輸入欄位
    user_input: str = dspy.InputField(
        desc="使用者描述的聽力問題或抱怨，可能是中文或英文"
    )
    
    # 輸出欄位
    scenario_id: str = dspy.OutputField(
        desc="識別的 CoSS 場景 ID，例如 'SC-02' 表示吵雜公共環境。若無法識別則使用 'Global'"
    )
    problem_id: str = dspy.OutputField(
        desc="識別的 Bennett 問題 ID，例如 '#37' 表示噪音環境困難。須以 # 符號開頭"
    )
    emotion: str = dspy.OutputField(
        desc="偵測到的使用者情緒，例如 'Frustrated', 'Neutral', 'Pain', 'Angry'"
    )
    reasoning: str = dspy.OutputField(
        desc="Chain-of-Thought 推論過程，解釋為何選擇該場景和問題"
    )
    adjustment_json: str = dspy.OutputField(
        desc="JSON 格式的參數調整建議，包含 action_summary, parameters, clinical_notes"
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
    可透過 BootstrapFewShot 編譯以自動優化。
    
    重要：Context 已整合到 Signature docstring 中，forward() 只傳遞純 user_input。
    """
    
    def __init__(self):
        super().__init__()
        
        # 動態建立包含完整 Context 的 Signature
        # 將 Context 注入 Signature docstring 的佔位符
        signature_with_context = type(
            'HearingAidAnalysisSignatureWithContext',
            (dspy.Signature,),
            {
                '__doc__': HearingAidAnalysisSignature.__doc__.format(
                    scenario_library=SCENARIO_LIBRARY,
                    adjustment_rules=json.dumps(list(ADJUSTMENT_RULES.get("mappings", {}).keys()), ensure_ascii=False),
                    knowledge_base=KNOWLEDGE_BASE
                ),
                'user_input': dspy.InputField(desc="使用者描述的聽力問題或抱怨，可能是中文或英文"),
                'scenario_id': dspy.OutputField(desc="識別的 CoSS 場景 ID，例如 'SC-02' 表示吵雜公共環境。若無法識別則使用 'Global'"),
                'problem_id': dspy.OutputField(desc="識別的 Bennett 問題 ID，例如 '#37' 表示噪音環境困難。須以 # 符號開頭"),
                'emotion': dspy.OutputField(desc="偵測到的使用者情緒，例如 'Frustrated', 'Neutral', 'Pain', 'Angry'"),
                'reasoning': dspy.OutputField(desc="Chain-of-Thought 推論過程，解釋為何選擇該場景和問題"),
                'adjustment_json': dspy.OutputField(desc="JSON 格式的參數調整建議，包含 action_summary, parameters, clinical_notes")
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
