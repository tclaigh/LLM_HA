# -*- coding: utf-8 -*-
"""
DSPy Modules 單元測試

測試 HearingAidExpert Module 的基本功能
"""

import pytest
import sys
from pathlib import Path

# Add voice_to_json_app to path
sys.path.insert(0, str(Path(__file__).parent / "voice_to_json_app"))

def test_dspy_modules_import():
    """測試能否成功匯入 dspy_modules"""
    from dspy_modules import HearingAidExpert, HearingAidAnalysisSignature
    assert HearingAidExpert is not None
    assert HearingAidAnalysisSignature is not None


def test_dspy_resources_loading():
    """測試資源載入"""
    from dspy_modules import SCENARIO_LIBRARY, ADJUSTMENT_RULES, KNOWLEDGE_BASE
    
    assert len(SCENARIO_LIBRARY) > 0, "Scenario library should be loaded"
    assert len(ADJUSTMENT_RULES.get("mappings", {})) > 0, "Adjustment rules should have mappings"
    # Knowledge base may be empty if files not found, so we just check it exists
    assert KNOWLEDGE_BASE is not None


def test_hearing_aid_expert_instantiation():
    """測試 HearingAidExpert 能否正常實例化"""
    from dspy_modules import HearingAidExpert
    
    expert = HearingAidExpert()
    assert expert is not None
    assert hasattr(expert, 'analyzer')
    assert hasattr(expert, 'rules')
    assert len(expert.rules) > 0


def test_to_api_response_format():
    """測試 to_api_response 的輸出格式"""
    from dspy_modules import HearingAidExpert
    import dspy
    
    expert = HearingAidExpert()
    
    # 建立模擬的 Prediction
    mock_prediction = dspy.Prediction(
        user_input="測試輸入",
        scenario_id="SC-02",
        problem_id="#37",
        emotion="Frustrated",
        reasoning="測試推論過程",
        adjustment_json='{"action_summary": "測試", "parameters": {"test": 1}}'
    )
    
    result = expert.to_api_response(mock_prediction)
    
    # 驗證結構
    assert "analysis" in result
    assert "thought_process" in result
    assert "adjustment" in result
    
    assert result["analysis"]["emotion"] == "Frustrated"
    assert result["analysis"]["detected_scenario"]["id"] == "SC-02"
    assert result["analysis"]["detected_problem"]["id"] == "#37"
    assert result["thought_process"]["thinking_content"] == "測試推論過程"
    assert result["adjustment"]["action_summary"] == "測試"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
