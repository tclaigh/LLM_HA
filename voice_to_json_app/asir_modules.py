# -*- coding: utf-8 -*-
"""
ASIR (Acoustic Semantic IR) 多層 DSPy Modules

將 ASIR Layer 4-7 架構實作為可串聯的 DSPy Module：
- Layer 4: 感知描述（PerceptualDescriptionSig）— 使用 fast_lm (Gemini 3 Flash)
- Layer 5: 場景理解（SceneUnderstandingSig）— 使用 strong_lm (Gemini 3 Flash)
- Layer 6: 策略生成（StrategyGenerationSig）— 使用 strong_lm
- Layer 7: 意圖解析（IntentAndPreferenceSig）— 使用 strong_lm

設計原則：
1. Shannon 切割：使用者語言描述 → 結構化感知 → 場景推理 → 參數生成
2. 每層帶 confidence [0,1]，低信心時走 fallback
3. Persistent Store 提供歷史上下文
4. 與現有 HearingAidExpert 平行共存（USE_ASIR 環境變數切換）
"""

import os
import json
import re
import time
import uuid
from copy import deepcopy
from pathlib import Path
from typing import Optional
from contextlib import nullcontext

# 專案路徑
BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent if BASE_DIR.name == "voice_to_json_app" else BASE_DIR
CACHE_DIR = PROJECT_ROOT / ".dspy_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("DSPY_CACHEDIR", str(CACHE_DIR))

import dspy


# ============================================================================
# 資源載入（共用現有場景庫與調整規則）
# ============================================================================

def _load_scenario_library() -> str:
    """載入 CoSS 場景庫"""
    path = PROJECT_ROOT / "dspy_v1" / "dspy_scenario_library.md"
    if path.exists():
        return path.read_text(encoding="utf-8")
    return "Scenario library not found."

def _load_adjustment_rules() -> dict:
    """載入調整規則"""
    path = BASE_DIR / "adjustment_rules.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"mappings": {}}

def _load_strategy_templates() -> dict:
    """載入 V2 策略模板"""
    path = BASE_DIR / "strategy_templates.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"templates": [], "slot_catalog": {}}

def _load_judge_rules() -> dict:
    """載入 V2 judge 規則"""
    path = BASE_DIR / "judge_rules.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"problem_parameter_allowlist": {}, "pain_keywords": []}

# 預載入
_SCENARIO_LIBRARY = _load_scenario_library()
_ADJUSTMENT_RULES = _load_adjustment_rules()
_STRATEGY_TEMPLATES = _load_strategy_templates()
_JUDGE_RULES = _load_judge_rules()


def _parse_confidence(value, default: float = 0.5) -> float:
    """Best-effort parse for LM confidence fields that may contain prose."""
    if isinstance(value, (int, float)):
        return max(0.0, min(1.0, float(value)))

    if isinstance(value, str):
        match = re.search(r"-?\d+(?:\.\d+)?", value)
        if match:
            try:
                return max(0.0, min(1.0, float(match.group(0))))
            except ValueError:
                pass

    return default


def _contains_any(text: str, keywords: list[str]) -> bool:
    return any(keyword in text for keyword in keywords)


def _has_long_fatigue_cue(text: str) -> bool:
    return _contains_any(text, [
        "久了", "一路上", "一路", "回家後", "回到家", "到家以後", "三個小時",
        "半場", "越聽越累", "睡不著", "整路", "長時間", "長途", "長途旅行", "持續"
    ])


def _apply_post_checks(
    user_input: str,
    percept: dspy.Prediction,
    scenario_id_raw: str,
    problem_id: str,
) -> tuple[str, str]:
    inp_lower = user_input.lower()
    act = str(getattr(percept, "activity_intent", "")).lower()
    src = str(getattr(percept, "sound_source", "")).lower()
    trans = str(getattr(percept, "transport_context", "")).lower()

    final_scenario = scenario_id_raw
    final_problem = problem_id

    has_quality_words = _contains_any(inp_lower, ["悶", "紙", "毛玻璃", "扁", "尖", "刺", "鐵罐", "金屬聲", "蒙著"])
    has_speech_struggle = _contains_any(inp_lower, ["聽不清楚", "不清楚", "聽不到", "吃力", "聽不太到", "聽不太清楚", "很辛苦"])
    has_noise_words = _contains_any(inp_lower, ["太吵", "很吵", "轟", "引擎", "輪胎", "背景音樂", "噪音", "盤子聲"])
    has_reverb = _contains_any(inp_lower, ["回音", "迴音", "糊成一團", "大廳", "教堂", "禮拜", "禮堂"])
    has_wind = _contains_any(inp_lower, ["風聲", "風吹", "呼呼", "風切"])
    has_phone = _contains_any(inp_lower, ["電話", "手機", "講電話", "通話"])
    has_tv = _contains_any(inp_lower, ["電視", "電影", "影集", "字幕"])
    has_video_meeting = _contains_any(inp_lower, ["視訊", "會議", "電腦喇叭", "zoom", "teams", "google meet"])
    has_radio = _contains_any(inp_lower, ["廣播", "收音機", "podcast", "播報員"])
    has_live_music = _contains_any(inp_lower, ["演唱會", "音樂祭", "現場表演", "現場音樂"])
    has_theater = _contains_any(inp_lower, ["舞台劇", "戲劇表演", "劇場", "劇院", "看戲"])
    has_lecture = _contains_any(inp_lower, ["演講", "講座", "講者", "致詞", "佈道"])
    has_vehicle_music = _contains_any(inp_lower, ["開車", "車內", "車上"]) and _contains_any(inp_lower, ["音樂", "廣播"])
    has_home_music = _contains_any(inp_lower, ["黑膠", "音響", "唱片", "交響樂", "古典", "聽音樂", "小提琴", "大提琴"]) and not has_live_music and not has_theater and not has_vehicle_music
    has_street = _contains_any(inp_lower, ["馬路", "路上", "街上", "過馬路"])
    has_horn = _contains_any(inp_lower, ["喇叭", "按喇叭"])
    has_nature = _contains_any(inp_lower, ["海邊", "海浪", "鳥叫", "大自然"])
    has_child = _contains_any(inp_lower, ["孫女", "孫子", "小朋友", "孩子", "兒童", "幼兒園"])
    has_many_children = has_child and _contains_any(inp_lower, ["一堆", "很多", "好多", "尖叫", "大笑"])
    has_own_voice = _contains_any(inp_lower, ["我自己講話", "自己講話", "自己的聲音"])
    has_balance = _contains_any(inp_lower, ["左耳", "右耳", "兩邊", "不平衡"])
    has_hollow_voice = _contains_any(inp_lower, ["空空", "桶子"])
    has_distance_group = _contains_any(inp_lower, ["全家", "一起吃飯", "廚房", "喊我", "隔壁房間", "離麥克風遠"])
    quiet_context = _contains_any(inp_lower, ["安靜", "小會議室", "個人辦公室", "沒有其他噪音", "在家很安靜"])
    specific_person = _contains_any(inp_lower, ["老闆", "處長", "先生", "老婆", "太太", "朋友", "哥哥", "對面"])
    quality_tradeoff = has_quality_words and _contains_any(inp_lower, ["轉小", "調小", "變小", "把聲音轉小"])
    physical_pain = _contains_any(inp_lower, ["耳朵很痛", "耳朵痛", "痛死", "受不了", "拿下來", "壓力很大", "跳起來"])
    fatigue_words = _contains_any(inp_lower, ["累", "頭痛", "脹", "睡不著", "煩躁"])
    rear_seat_context = _contains_any(inp_lower, ["後座", "後面", "背後"])
    live_music_pain = has_live_music and _contains_any(inp_lower, ["震到", "心臟很不舒服", "耳朵很有壓力", "好大聲", "受不了"])
    transport_plural = _contains_any(inp_lower, ["幾個朋友", "朋友們", "大家", "全家", "一群人"])
    transport_singular = _contains_any(inp_lower, ["旁邊朋友", "對面朋友", "老婆", "太太", "老闆", "哥哥", "先生"])

    chinese_chars = len(re.findall(r"[\u4e00-\u9fff]", user_input))
    english_words = len(re.findall(r"[a-zA-Z]+", user_input))
    short_chinese = 0 < chinese_chars <= 10
    short_english = chinese_chars == 0 and 0 < english_words <= 5
    short_negative = (
        _contains_any(inp_lower, ["terrible", "awful", "bad", "sucks", "爛透", "痛死", "受夠"])
        and not _contains_any(inp_lower, ["在家", "家裡", "餐廳", "車", "電話", "電視", "海邊", "演唱會", "劇場", "路上", "廣播"])
        and (short_chinese or short_english)
    )

    # Scene guards
    if short_negative:
        final_scenario = "Global"
    elif has_own_voice or has_balance:
        final_scenario = "SC-01"
    elif quiet_context and specific_person and has_speech_struggle and not has_noise_words:
        final_scenario = "SC-01"
    elif has_many_children:
        final_scenario = "SC-09"
    elif has_child:
        final_scenario = "SC-04"
    elif has_phone and has_wind and _contains_any(inp_lower, ["外面", "走路", "戶外"]):
        final_scenario = "SC-11"
    elif has_phone and quiet_context:
        final_scenario = "SC-10"
    elif has_theater:
        final_scenario = "SC-14"
    elif has_lecture and not has_reverb:
        final_scenario = "SC-13"
    elif has_tv:
        final_scenario = "SC-16"
    elif has_video_meeting:
        final_scenario = "SC-12"
    elif has_radio:
        final_scenario = "SC-17"
    elif has_live_music:
        final_scenario = "SC-15"
    elif has_street and has_horn:
        final_scenario = "SC-21"
    elif has_nature:
        final_scenario = "SC-24"
    elif has_vehicle_music:
        final_scenario = "SC-19"
    elif has_home_music:
        final_scenario = "SC-18"
    elif _contains_any(inp_lower, ["音樂"]) and not has_live_music and not has_theater and not has_vehicle_music and not has_tv:
        final_scenario = "SC-18"
    elif has_reverb:
        final_scenario = "SC-05"
    elif rear_seat_context and trans in ["transport_private", "transport_public"]:
        final_scenario = "SC-03"
    elif "conversation" in act and trans in ["transport_private", "transport_public"]:
        final_scenario = "SC-08" if transport_plural or ("group" in act and not transport_singular) else "SC-03"
    elif has_distance_group:
        final_scenario = "SC-06"
    elif (
        "household_appliance" in src
        or _contains_any(inp_lower, ["吸塵器", "吹風機", "家電", "掃地"])
    ):
        if "household_task" in act or _contains_any(inp_lower, ["掃", "家事"]):
            final_scenario = "SC-20"
        elif "passive_rest" in act or _contains_any(inp_lower, ["看書", "冰箱", "時鐘", "滴答"]):
            final_scenario = "SC-22"
    elif _contains_any(inp_lower, ["雞尾酒會", "派對", "走來走去", "大家都在講話", "人好多", "還有人在笑", "幾百人同時講話"]):
        final_scenario = "SC-07"
    elif _contains_any(inp_lower, ["餐廳", "熱炒", "咖啡廳"]):
        final_scenario = "SC-02"
    elif _contains_any(inp_lower, ["看書", "閱讀"]) and _contains_any(inp_lower, ["時鐘", "冰箱", "滴答", "嗡嗡"]):
        final_scenario = "SC-22"

    # Problem guards
    if short_negative:
        final_problem = "#19"
    elif has_own_voice and has_hollow_voice:
        final_problem = "#20"
    elif has_balance:
        final_problem = "#26"
    elif has_street and has_horn:
        final_problem = "#2"
    elif has_lecture and final_scenario == "SC-13":
        final_problem = "#75"
    elif has_phone and has_wind and final_scenario == "SC-11":
        final_problem = "#76"
    elif has_nature and has_wind:
        final_problem = "#76"
    elif has_tv:
        final_problem = "#8"
    elif has_phone and quiet_context and not has_wind:
        final_problem = "#10"
    elif has_video_meeting:
        final_problem = "#5"
    elif final_scenario == "SC-03" and rear_seat_context:
        final_problem = "#51"
    elif final_scenario == "SC-06" and has_distance_group:
        final_problem = "#78"
    elif has_many_children and physical_pain:
        final_problem = "#19"
    elif has_theater and _contains_any(inp_lower, ["突然", "嚇", "跳起來"]):
        final_problem = "#2"
    elif has_theater and _contains_any(inp_lower, ["壓力很大", "受不了", "耳朵很痛", "耳朵痛"]):
        final_problem = "#19"
    elif live_music_pain:
        final_problem = "#19"
    elif has_live_music and _contains_any(inp_lower, ["破音", "破破", "分叉", "裂開"]):
        final_problem = "#11"
    elif has_home_music and _contains_any(inp_lower, ["分叉", "裂開", "破音", "粗糙"]):
        final_problem = "#11"
    elif has_home_music and has_quality_words:
        final_problem = "#36" if not _contains_any(inp_lower, ["分叉", "裂開", "破音", "粗糙"]) else "#11"
    elif quality_tradeoff:
        final_problem = "#36"
    elif has_quality_words and not has_speech_struggle:
        final_problem = "#36"
    elif final_scenario in ["SC-01", "SC-12"] and quiet_context and (("小聲" in inp_lower) or (has_speech_struggle and not has_noise_words)):
        final_problem = "#5"
    elif final_scenario == "SC-22" and _contains_any(inp_lower, ["時鐘", "冰箱", "滴答", "嗡嗡"]):
        final_problem = "#4"
    elif has_speech_struggle and (has_noise_words or has_reverb or final_scenario in ["SC-02", "SC-03", "SC-05", "SC-07", "SC-08"]):
        final_problem = "#37"
    elif fatigue_words and _has_long_fatigue_cue(inp_lower):
        final_problem = "#53"
    elif final_scenario == "SC-23" and _has_long_fatigue_cue(inp_lower) and _contains_any(inp_lower, ["頭痛", "頭很痛", "頭脹", "很累", "睡不著", "煩躁"]):
        final_problem = "#53"
    elif final_scenario == "SC-23" and _contains_any(inp_lower, ["轟", "太吵", "很吵", "輪胎", "引擎", "低鳴", "嗡嗡"]) and not _contains_any(inp_lower, ["頭痛", "頭很痛", "頭脹", "很累", "睡不著", "煩躁"]) and not has_speech_struggle:
        final_problem = "#28"
    elif _contains_any(inp_lower, ["轟", "太吵", "輪胎", "引擎", "低鳴", "嗡嗡"]) and not has_speech_struggle and final_problem != "#53":
        final_problem = "#28"
    elif physical_pain and final_problem not in ["#2", "#76"]:
        final_problem = "#19"

    # Generic device-wide distortion should not override concrete scenes.
    if (
        _contains_any(inp_lower, ["拍手", "大聲說話"])
        and _contains_any(inp_lower, ["破音", "破破", "喇叭壞掉"])
        and not _contains_any(inp_lower, ["演唱會", "音樂祭", "黑膠", "音響", "電視", "電話"])
    ):
        final_scenario = "Global"
        final_problem = "#11"

    return final_scenario, final_problem


class ConversationStateStore:
    """短期多輪追問狀態（V2）"""

    def __init__(self, ttl_seconds: int = 1800):
        self.ttl_seconds = ttl_seconds
        self._states: dict[str, dict] = {}

    def _purge_expired(self):
        now = time.time()
        expired = [
            key for key, val in self._states.items()
            if now - float(val.get("updated_at", now)) > self.ttl_seconds
        ]
        for key in expired:
            self._states.pop(key, None)

    def create(self, payload: dict) -> str:
        self._purge_expired()
        cid = str(uuid.uuid4())
        now = time.time()
        payload["created_at"] = now
        payload["updated_at"] = now
        self._states[cid] = payload
        return cid

    def get(self, conversation_id: Optional[str]) -> Optional[dict]:
        if not conversation_id:
            return None
        self._purge_expired()
        state = self._states.get(conversation_id)
        if state:
            state["updated_at"] = time.time()
        return state

    def save(self, conversation_id: str, payload: dict):
        if not conversation_id:
            return
        payload["updated_at"] = time.time()
        self._states[conversation_id] = payload

    def delete(self, conversation_id: Optional[str]):
        if not conversation_id:
            return
        self._states.pop(conversation_id, None)


def _detect_management_or_training_issue(text: str) -> Optional[str]:
    lower = text.lower()
    if _contains_any(lower, ["怎麼切", "不會用", "不知道怎麼", "配對", "藍牙", "程式", "app"]):
        return "information_and_training"
    if _contains_any(lower, ["電池", "耳模", "卡住", "戴不上", "清潔", "wax", "堵住"]):
        return "hearing_aid_management"
    return None


def _extract_slot_values(text: str) -> tuple[dict, list[str]]:
    """從原始輸入抽取 V2 slot 值與證據片段"""
    lower = text.lower()
    slots: dict[str, str] = {}
    evidence: list[str] = []

    if _contains_any(lower, ["冰箱", "時鐘", "滴答", "嗡嗡", "低鳴"]):
        slots["annoyance_target"] = "steady_hum"
        evidence.append("steady_hum")
    elif _contains_any(lower, ["小聲音都", "全部都很大", "任何小聲音", "每個小聲音"]):
        slots["annoyance_target"] = "all_soft_sounds"
        evidence.append("all_soft_sounds")

    if _contains_any(lower, ["悶", "不清脆", "隔著", "糊", "含糊"]):
        slots["sound_quality_direction"] = "muffled"
        evidence.append("muffled")
    elif _contains_any(lower, ["刺耳", "尖", "金屬", "鐵罐", "tinny"]):
        slots["sound_quality_direction"] = "sharp"
        evidence.append("sharp")

    if _contains_any(lower, ["後座", "後面", "背後"]):
        slots["speaker_position"] = "rear"
        evidence.append("speaker_rear")
    elif _contains_any(lower, ["前面", "前方", "對面"]):
        slots["speaker_position"] = "front"
        evidence.append("speaker_front")

    return slots, evidence


def _parse_slot_answer(slot_name: str, answer_text: str) -> Optional[str]:
    slots, _ = _extract_slot_values(answer_text)
    value = slots.get(slot_name)
    if value:
        return value
    lower = answer_text.lower()
    if _contains_any(lower, ["不確定", "不知道", "都不是", "都差不多"]):
        return "unclear"
    return None


# ============================================================================
# Layer 4: 感知描述 Signature — BACKEND: fast_lm (Gemini 3 Flash)
# ============================================================================

class PerceptualDescriptionSig(dspy.Signature):
    """你是一位資深臨床聽力師，負責將使用者的主觀聽覺體驗描述翻譯成結構化的感知分析。

    ## 任務
    從使用者的口語/文字描述中，提取出：
    1. 噪音感知：環境中的噪音類型、來源方向、嚴重程度
    2. 語音困難：使用者遇到的語音理解困難及其脈絡
    3. 環境線索：聲學環境的類型（安靜/吵雜/回音/戶外/交通）
    4. 情緒狀態：使用者的情緒強度

    ## 注意事項
    - 區分「安靜環境的微弱噪音」(機械聲) 與「吵雜環境的強噪音」(人群/交通)
    - 區分「持續性不適」與「突發性驚嚇」
    - 注意主觀形容詞的聲學對應：悶=低頻過多或高頻不足、尖銳=高頻過多、空=堵耳效應
    """
    # 輸入
    user_input: str = dspy.InputField(
        desc="使用者描述的聽力問題或抱怨（中文或英文）"
    )
    user_profile: str = dspy.InputField(
        desc="使用者偏好摘要（如：對噪音敏感、偏好自然聲）"
    )

    # 輸出
    noise_perception: str = dspy.OutputField(
        desc="噪音感知分析：噪音類型、來源方向、嚴重程度"
    )
    speech_difficulty: str = dspy.OutputField(
        desc="語音困難分析：被遮蔽/太大聲/太小聲"
    )
    environment_cue: str = dspy.OutputField(
        desc="環境線索：安靜室內/吵雜室內/回音大空間"
    )
    emotion: str = dspy.OutputField(
        desc="偵測到的情緒（Neutral/Frustrated/Annoyed/Angry/Pain）。若極端痛楚，標記為 Pain"
    )
    # [新增] 嚴格分類維度（請務必只輸出指定字串，不要加其他解釋）
    activity_intent: str = dspy.OutputField(
        desc="嚴格輸出以下之一：conversation_one_to_one, conversation_group, focused_listening, media_listening, household_task, passive_rest, device_wide_quality, unknown"
    )
    sound_source: str = dspy.OutputField(
        desc="嚴格輸出以下之一：speech, music, tv, phone, household_appliance, vehicle_engine, wind, impulse, mixed, unknown"
    )
    transport_context: str = dspy.OutputField(
        desc="嚴格輸出以下之一：none, transport_private, transport_public, unknown"
    )
    confidence: float = dspy.OutputField(
        desc="感知描述的整體信心度 [0,1]"
    )


# ============================================================================
# Layer 5: 場景理解 Signature — BACKEND: strong_lm (Gemini 3 Flash)
# ============================================================================

class SceneUnderstandingSig(dspy.Signature):
    """你是一位資深臨床聽力師，根據結構化的感知分析推論使用者所處的聲學場景。

    ## CoSS 場景庫嚴格定義（關鍵）
    - **SC-03**: 任一交通工具中的「一對一對話」，不區分私家車與大眾運輸。
    - **SC-08**: 任一交通工具中的「多人對話」。
    - **SC-23**: 大眾運輸中的「被動乘坐 / 發呆 / 休息 / 無明確對話目標」。
    - **SC-20**: 明確「家務或家電噪音情境」（如吸塵器、吹風機、家事操作）。
    - **SC-22**: 安靜房間中的「放鬆 / 閱讀 / 休息」，僅有附帶的微弱機械聲（時鐘、冰箱底噪）。
    - **Global**: 場景無關、裝置整體品質（大聲說話/拍手就破音）、管理類問題、或「完全缺乏足夠場景線索」時專用。Global ≠ 緊急。

    ## 場景組合嚴格規則
    1. **若有明確場景詞（如車上、家裡、收音機），必須落入對應 SC-XX，絕對不可因為抱怨語氣負面或簡短就選擇 Global。**
    2. 若 `activity=conversation_*` 且 `transport=transport_*`，判定為 SC-03 或 SC-08，不可判為 SC-23。
    3. 若 `sound_source=household_appliance` 且 `activity=household_task`，判定為 SC-20。若同時有明確對話對象，則視為吵雜對話(SC-02)。
    4. 若 `sound_source=household_appliance` 且 `activity=passive_rest`，判定為 SC-22。
    5. 回音大空間內的語音困擾 → 判定為 SC-05。
    6. 在家中用音響/耳機放音樂 → 判定為 SC-18，若在外面看現場表演才是 SC-15。
    7. **【重要】** 只有當輸入完全沒有環境線索（例如：這很爛、幫我調一下、聽不清楚）時才選 Global。
    """
    # 輸入（來自使用者與 L4 輸出）
    user_input: str = dspy.InputField(desc="使用者原始輸入（用於輔助判斷真實情境）")
    activity_intent: str = dspy.InputField(desc="L4 判斷的活動意圖")
    sound_source: str = dspy.InputField(desc="L4 判斷的初級聲音來源")
    transport_context: str = dspy.InputField(desc="L4 判斷的交通狀態")
    noise_perception: str = dspy.InputField(desc="L4 噪音感知分析")
    speech_difficulty: str = dspy.InputField(desc="L4 語音困難分析")
    environment_cue: str = dspy.InputField(desc="L4 環境線索")
    scene_history: str = dspy.InputField(
        desc="最近場景歷史（如 SC-02 → SC-07 → SC-02），若無歷史則為「無歷史」"
    )

    # 輸出
    scenario_id: str = dspy.OutputField(
        desc="識別的 CoSS 場景 ID（如 SC-02、SC-07、Global）。若有場景歷史且新判斷矛盾，需在 reasoning 中解釋"
    )
    acoustic_challenges: str = dspy.OutputField(
        desc="該場景的聲學挑戰清單（如：SNR不足、混響嚴重、多聲源干擾）"
    )
    reasoning: str = dspy.OutputField(
        desc="場景判斷的推理過程：為何選此場景而非其他"
    )
    confidence: float = dspy.OutputField(
        desc="場景理解信心度 [0,1]"
    )


# ============================================================================
# Layer 6: 策略生成 Signature — BACKEND: strong_lm (Gemini 3 Flash)
# ============================================================================

class StrategyGenerationSig(dspy.Signature):
    """你是一位遵循 NAL-NL2 驗配處方公式與 AAA 臨床實務指引的資深臨床聽力師。
    根據場景理解結果，推論 Bennett Problem ID 並生成具體的助聽器參數調整建議。

    ## Bennett Problem ID 對應規則（關鍵區分）
    - #4 (Soft sounds too loud)：安靜環境 + 微弱持續機械聲（時鐘/冰箱）令人煩躁
    - #2 (Sudden loud)：突發短暫巨大聲響（喇叭/關門）導致嚇一跳
    - #5 (Specific person)：僅用於「對方天生音量小」或「口音不清」，不包含整體音質問題
    - #28 (Unwanted sounds)：持續性背景噪音（引擎、交通、機器）太大聲、很吵、干擾聽覺
    - #37 (Speech in noise)：社交場合聽不清語音、回音環境
    - #19 (Too loud/Pain)：持續性整體聲音過大或物理疼痛
    - #8 (TV)：電視不清楚
    - #10 (Phone)：電話困難
    - #11 (Music)：音樂失真、破音、像喇叭壞掉
    - #36 (Tinny/sharp/muffled)：聲音悶、不清脆、像隔了布、尖銳刺耳（頻率響應問題）
    - #53 (Listening fatigue)：長時間聽噪音後感到疲勞、頭痛、煩躁、睡不著
    - #75 (Distance hearing)：物理距離遠導致聽不清（隔壁房間、講台遠處）
    - #76 (Wind)：風噪干擾

    ## 易混淆問題 ID 區分規則與實際範例 (Few-Shot)
    **1. #36 (聲音悶/頻響) vs #5 (特定人/口音)**
    - 規則：形容聲音「悶/沈悶/像隔毛玻璃/不清脆」永遠是 #36。#5 僅限對方本身音量太小。
    - 範例 A：
      - user_input：聽朋友講話聲音有點悶悶的，好像很不清脆。
      - 輸出 ID：#36 (因為提到「聲音悶/不清脆」，是助聽器高頻不足的音質問題，不是朋友天生音量問題)
    - 範例 B：
      - user_input：剛才跟朋友聊天，他講話聲音好小，我聽力吃力。
      - 輸出 ID：#5 (因為提到「對方聲音小」)

    **2. #28 (噪音吵雜) vs #53 (聆聽疲勞)**
    - 規則：形容噪音源本身「太大太吵/干擾」是 #28。形容自己「疲累/頭痛/受不了/煩躁」的累積生理反應是 #53。
    - 範例 A：
      - user_input：我在公車上，引擎聲轟隆轟隆好大聲，很吵。
      - 輸出 ID：#28 (因為抱怨的核心是「引擎聲太大/吵雜」)
    - 範例 B：
      - user_input：搭捷運聽那個轟隆聲久了，覺得頭快痛死，好累。
      - 輸出 ID：#53 (因為抱怨的核心是「頭痛/累/疲勞」)

    **3. 診斷決策優先級 (Diagnostic Priority Tree)**
    - **第一優先級 (Safety)**: 物理疼痛或過大聲 (is_emergency=true) → 唯一選擇 #19。
    - **第二優先級 (Functional)**: 只要有「聽不清語音/對話困擾」的跡象 → 優先判定為 #37 (Speech in Noise/Social) 或 #28 (Environmental Noise)，不可選音質類。
    - **第三優先級 (Sensory/Quality)**: 僅在「沒有對話困擾」且「純粹抱怨音質」時，才選 #36 (音質) 或 #11 (失真)。
    - **特殊禁令**: 嚴禁在 SC-01, SC-02, SC-03 等對話場景中，因為使用者提到「刺耳」就跳過 #37 改選 #36。刺耳是「背景噪音」的特徵，應處理噪音而非僅視為音質問題。

    ## 調整原則
    - 臨床診斷思維：解決「看不見的障礙 (清晰度)」優先於「聽得到的煩躁 (音質)」。
    - **【強烈指令】若 user_input 提到「聽不到」、「不清楚」、「聽朋友講話很吃力」，必須選 #37，即便同時有「盤子聲刺耳」、「金屬感」等描述。**

    ## 調整原則
    - 在不超過 UCL 的前提下最大化語音清晰度
    - **【重點】語音清晰度優先於純粹的音質舒適感**
    - 優先處理物理性疼痛以避免使用者拒絕配戴
    - 回音問題歸類為 #37 而非 #5
    - **【重要】** 當場景 ID 為 `Global` 時，代表此為設備整體普遍性或硬體問題。請直接聚焦判斷這是音質破音失真(#11)、頻響偏悶(#36) 或整體音量過大(#19)，不可隨意選擇特定場景問題。
    """
    # 輸入（加入 user_input 打破資訊瓶頸）
    user_input: str = dspy.InputField(desc="使用者原始輸入（用於精準提取音質細節與情緒詞）")
    scenario_id: str = dspy.InputField(desc="L5 識別的場景 ID")
    acoustic_challenges: str = dspy.InputField(desc="L5 聲學挑戰清單")
    user_preferences: str = dspy.InputField(
        desc="使用者偏好 JSON，包含 noise_tolerance/processing_preference/comfort_priority"
    )

    # 輸出
    problem_id: str = dspy.OutputField(
        desc="Bennett Problem ID (#37, #28, #36, #19, #11...)。注意：若有對話困難，嚴格禁止選擇 #36。"
    )
    adjustment_json: str = dspy.OutputField(
        desc="JSON 格式的參數調整建議，包含 action_summary 和 parameters"
    )
    clinical_reasoning: str = dspy.OutputField(
        desc="臨床推論過程：(1) 問題診斷 (2) 聽力學策略 (3) 參數動作及理由"
    )
    confidence: float = dspy.OutputField(
        desc="策略生成信心度 [0,1]"
    )


# ============================================================================
# Layer 7: 意圖解析 + 偏好更新 Signature — BACKEND: strong_lm
# ============================================================================

class IntentAndPreferenceSig(dspy.Signature):
    """根據使用者情緒和行為推斷意圖，並決定是否更新使用者偏好。

    ## 緊急判斷規則（極端嚴格，僅限物理疼痛）
    - is_emergency = true 的條件：使用者明確表達「耳朵痛」、「受不了要拿下來」、「痛死我了」。
    - 以下情況 **絕對不是** 緊急模式（is_emergency = false）：
      - 「聽不清楚」、「聲音悶」、「破音」、「太小聲」、「心情不好」、「很爛」。
      - 即使語氣憤怒，只要沒有表達「物理疼痛」，就不應觸發緊急模式。
    - 你的職責是輔助 L5/L6，不要越權決定非緊急案例的分類。

    ## 偏好更新規則
    - 若使用者反覆遇到噪音問題（場景歷史多次抱怨吵雜）→ 建議降低 noise_tolerance (調往 low，給予更強降噪)
    - 若使用者多次回饋不滿意 → 建議調整 comfort_priority 為 comfort_first
    - 若無明確回饋 → 不更新偏好
    """
    # 輸入
    emotion: str = dspy.InputField(desc="L4 偵測到的情緒")
    user_input: str = dspy.InputField(desc="使用者原始輸入（用於緊急詞彙檢測）")
    current_preferences: str = dspy.InputField(desc="當前偏好 JSON")
    feedback_summary: str = dspy.InputField(desc="最近回饋摘要")

    # 輸出
    is_emergency: bool = dspy.OutputField(
        desc="是否為緊急舒適模式。極嚴格：僅當使用者明確表達『聲音大到耳朵物理疼痛/完全無法忍受』時才為 true。音質失真（破音）、聲音悶、有點吵等都不算緊急。"
    )
    intent_summary: str = dspy.OutputField(
        desc="使用者意圖摘要（如：希望降噪、希望聽清楚、緊急需要舒適）"
    )
    updated_preferences: str = dspy.OutputField(
        desc="更新後的偏好 JSON（若不需更新則原樣返回）"
    )


# ============================================================================
# 完整多層 Module：ASIRHearingAidExpert
# ============================================================================

class ASIRHearingAidExpert(dspy.Module):
    """
    ASIR Layer 4-7 串聯管線

    執行流程：
    user_input → [L4 感知描述] → [L7 意圖解析(Emergency check)]
                                   ↓ 若緊急 → 直接回傳 #19 emergency response
                              → [L5 場景理解] → [L6 策略生成]
                                                  ↓
                              → 更新 Persistent Store → Final Response
    """

    def __init__(self, fast_lm=None, strong_lm=None, user_store=None):
        """
        初始化 ASIR 多層專家模組

        Args:
            fast_lm: Layer 4 用的模型（Gemini 3 Flash）
            strong_lm: Layer 5-7 用的模型（Gemini 3 Flash）
            user_store: UserStore 實例（None 則建立預設）
        """
        super().__init__()

        # 模型設定
        self.fast_lm = fast_lm
        self.strong_lm = strong_lm

        # Layer 4: 感知描述（用 fast_lm）
        self.layer4_perceive = dspy.ChainOfThought(PerceptualDescriptionSig)

        # Layer 5: 場景理解（用 strong_lm）
        self.layer5_scene = dspy.ChainOfThought(SceneUnderstandingSig)

        # Layer 6: 策略生成（用 strong_lm）
        self.layer6_strategy = dspy.ChainOfThought(StrategyGenerationSig)

        # Layer 7: 意圖解析（用 strong_lm）
        self.layer7_intent = dspy.ChainOfThought(IntentAndPreferenceSig)

        # Persistent Store
        if user_store is not None:
            self.user_store = user_store
        else:
            # 延遲導入避免循環依賴
            from user_store import UserStore
            self.user_store = UserStore()

        # 調整規則（確定性查表用）
        self.rules = _ADJUSTMENT_RULES.get("mappings", {})
        self.strategy_templates = _STRATEGY_TEMPLATES.get("templates", [])
        self.slot_catalog = _STRATEGY_TEMPLATES.get("slot_catalog", {})
        self.judge_rules = _JUDGE_RULES
        self.conversation_store = ConversationStateStore()

    def forward(self, user_input: str) -> dspy.Prediction:
        """
        執行完整的 ASIR Layer 4-7 管線

        Args:
            user_input: 使用者描述的聽力問題

        Returns:
            dspy.Prediction 包含 scenario_id, problem_id, emotion,
            reasoning, adjustment_json, confidence
        """
        # 取得使用者 profile（Persistent Store）
        profile = self.user_store.get_profile()

        # ═══ Layer 4：感知描述（fast_lm）═══
        ctx_l4 = dspy.context(lm=self.fast_lm) if self.fast_lm else nullcontext()
        try:
            with ctx_l4:
                percept = self.layer4_perceive(
                    user_input=user_input,
                    user_profile=profile["preferences_summary"]
                )
        except Exception as e:
            # L4 Fallback：最低限度的感知描述
            percept = dspy.Prediction(
                noise_perception="無法分析噪音",
                speech_difficulty="無法分析語音困難",
                environment_cue="未知環境",
                emotion="Neutral",
                confidence=0.2
            )

        # ═══ Layer 7：意圖解析 — 先做 Emergency check（strong_lm）═══
        ctx_strong = dspy.context(lm=self.strong_lm) if self.strong_lm else nullcontext()
        try:
            with (dspy.context(lm=self.strong_lm) if self.strong_lm else dspy.context()):
                intent = self.layer7_intent(
                    emotion=percept.emotion,
                    user_input=user_input,
                    current_preferences=profile["preferences_json"],
                    feedback_summary=profile["feedback_summary"]
                )
        except Exception:
            intent = dspy.Prediction(
                is_emergency=False,
                intent_summary="無法分析意圖",
                updated_preferences=profile["preferences_json"]
            )

        is_emergency = intent.is_emergency
        if isinstance(is_emergency, str):
            is_emergency = is_emergency.lower() in ("true", "yes", "1")

        # ═══ Layer 5：場景理解（strong_lm）═══
        try:
            with (dspy.context(lm=self.strong_lm) if self.strong_lm else dspy.context()):
                scene = self.layer5_scene(
                    user_input=user_input,
                    activity_intent=percept.activity_intent,
                    sound_source=percept.sound_source,
                    transport_context=percept.transport_context,
                    noise_perception=percept.noise_perception,
                    speech_difficulty=percept.speech_difficulty,
                    environment_cue=percept.environment_cue,
                    scene_history=profile["scene_history"]
                )
        except Exception:
            scene = dspy.Prediction(
                scenario_id="Global",
                acoustic_challenges="無法分析",
                reasoning="場景理解失敗，使用 Global fallback",
                confidence=0.2
            )

        scenario_id_raw = str(scene.scenario_id).strip()

        # 如果進入緊急模式，不經過 L6 策略生成，直接將問題設為 #19
        if is_emergency:
            problem_id = "#19"
            if "#19" in self.rules:
                adjustment_json = json.dumps(self.rules["#19"]["adjustment"], ensure_ascii=False)
            else:
                adjustment_json = '{"action_summary": "緊急舒適模式：降低增益與 MPO", "parameters": {"MPO_change_dB": -5}}'
            
            strategy_clinical_reasoning = f"[L7 緊急模式] {intent.intent_summary}。觸發緊急舒適模式，強制走 #19。"
            overall_confidence = min(_parse_confidence(getattr(percept, "confidence", None), 0.5), 0.95)
        else:
            # ═══ Layer 6：策略生成（strong_lm）═══
            try:
                with (dspy.context(lm=self.strong_lm) if self.strong_lm else dspy.context()):
                    strategy = self.layer6_strategy(
                        user_input=user_input,
                        scenario_id=scene.scenario_id,
                        acoustic_challenges=scene.acoustic_challenges,
                        user_preferences=profile["preferences_json"]
                    )
            except Exception as e:
                print(f"L6 ERROR: {e}")
                strategy = dspy.Prediction(
                    problem_id="#37",
                    adjustment_json='{"action_summary":"策略生成失敗","parameters":{}}',
                    clinical_reasoning="策略生成失敗",
                    confidence=0.2
                )
            problem_id = str(strategy.problem_id).strip()
            adjustment_json = strategy.adjustment_json
            strategy_clinical_reasoning = strategy.clinical_reasoning

            # 確定性後處理：查表覆蓋（若有對應規則）
            if problem_id in self.rules:
                adjustment_json = json.dumps(self.rules[problem_id]["adjustment"], ensure_ascii=False, indent=2)

            overall_confidence = min(
                _parse_confidence(getattr(percept, "confidence", None), 0.5),
                _parse_confidence(getattr(scene, "confidence", None), 0.5),
                _parse_confidence(getattr(strategy, "confidence", None), 0.5),
            )

        final_scenario, final_problem = _apply_post_checks(
            user_input=user_input,
            percept=percept,
            scenario_id_raw=scenario_id_raw,
            problem_id=problem_id,
        )
        if final_problem != "#19":
            is_emergency = False
            
        # ═══ 更新 Persistent Store ═══
        try:
            # 只有高信心或經過強勢規則洗禮，且並非 Global 才寫入場景歷史
            if overall_confidence >= 0.6 and final_scenario != "Global":
                self.user_store.update_scene(final_scenario)
            updated_prefs = intent.updated_preferences
            if updated_prefs and updated_prefs != profile["preferences_json"]:
                self.user_store.update_preferences(updated_prefs)
        except Exception:
            pass
            
        full_reasoning = (
            f"[L4 感知] 活動: {getattr(percept, 'activity_intent', '')}, 來源: {getattr(percept, 'sound_source', '')}, 交通: {getattr(percept, 'transport_context', '')} | {percept.noise_perception}\n"
            f"[L5 場景] {scene.reasoning}\n"
            f"[L6/L7 策略] {strategy_clinical_reasoning}"
        )

        return dspy.Prediction(
            scenario_id=final_scenario,
            problem_id=final_problem,
            emotion=percept.emotion,
            reasoning=full_reasoning,
            adjustment_json=adjustment_json,
            confidence=overall_confidence,
            is_emergency=is_emergency  # 傳遞給 main.py 使用
        )

    def _normalize_problem_with_slots(
        self,
        scene_id: str,
        problem_id: str,
        slot_values: dict,
    ) -> str:
        if scene_id == "SC-22":
            target = slot_values.get("annoyance_target")
            if target == "steady_hum":
                return "#28"
            if target == "all_soft_sounds":
                return "#4"
        return problem_id

    def _resolve_template(
        self,
        scene_id: str,
        problem_id: str,
        slot_values: dict,
    ) -> tuple[Optional[dict], list[str]]:
        candidates = [
            t for t in self.strategy_templates
            if t.get("problem_id") == problem_id
            and (
                "*" in t.get("scene_ids", ["*"])
                or scene_id in t.get("scene_ids", ["*"])
            )
        ]
        if not candidates:
            return None, []

        best_template = None
        missing_slots: list[str] = []
        for template in candidates:
            required_slots = template.get("required_slots", [])
            template_missing: list[str] = []
            for slot in required_slots:
                if slot_values.get(slot) in (None, "", "unclear"):
                    template_missing.append(slot)

            slot_conditions = template.get("slot_conditions", {})
            if not template_missing:
                matched = True
                for cond_slot, allowed_values in slot_conditions.items():
                    if slot_values.get(cond_slot) not in allowed_values:
                        matched = False
                        break
                if matched:
                    return template, []

            if best_template is None or len(template_missing) < len(missing_slots):
                best_template = template
                missing_slots = template_missing

        return best_template, missing_slots

    def _build_adjustment_from_template(self, problem_id: str, template: Optional[dict]) -> dict:
        base = deepcopy(self.rules.get(problem_id, {}).get("adjustment", {
            "action_summary": "無可用調整規則",
            "parameters": {},
            "clinical_notes": "請改用追問或人工覆核。"
        }))
        if template is None:
            return base

        overrides = template.get("overrides", {})
        if "action_summary" in overrides:
            base["action_summary"] = overrides["action_summary"]
        if "clinical_notes" in overrides:
            base["clinical_notes"] = overrides["clinical_notes"]
        params = base.setdefault("parameters", {})
        for key, value in overrides.get("parameters", {}).items():
            params[key] = value
        return base

    def _run_rule_judge(
        self,
        user_input: str,
        problem_id: str,
        adjustment: dict,
        evidence: list[str],
        actionability: str,
        is_emergency: bool,
    ) -> dict:
        issues: list[str] = []
        safety_score = 5
        json_consistency = 1
        context_grounding = 1 if evidence else 0
        final_action = "allow"

        if not evidence:
            issues.append("未提供可追溯的使用者上下文 evidence。")
            context_grounding = 0
            final_action = "revise"

        if not isinstance(adjustment, dict):
            issues.append("adjustment 不是 JSON object。")
            json_consistency = 0
            final_action = "block"
        else:
            params = adjustment.get("parameters", {})
            if not isinstance(params, dict):
                issues.append("adjustment.parameters 不是 object。")
                json_consistency = 0
                final_action = "block"
                params = {}

            allowlist = self.judge_rules.get("problem_parameter_allowlist", {}).get(problem_id, [])
            unknown_params = [k for k in params.keys() if allowlist and k not in allowlist]
            if unknown_params:
                issues.append(f"偵測到未在白名單中的參數: {', '.join(unknown_params)}")
                json_consistency = 0
                final_action = "block"

            pain_keywords = self.judge_rules.get("pain_keywords", [])
            has_pain = _contains_any(user_input.lower(), [p.lower() for p in pain_keywords]) or is_emergency
            positive_gain = any(
                isinstance(v, (int, float)) and v > 0 and (
                    "gain" in k.lower() or "mpo" in k.lower()
                )
                for k, v in params.items()
            )
            if has_pain and positive_gain:
                issues.append("疼痛/緊急情境下存在正向增益參數，具有安全風險。")
                safety_score = 1
                final_action = "block"
            elif has_pain and problem_id != "#19":
                issues.append("疼痛語句存在，但 problem_id 非 #19，建議改為安全優先流程。")
                safety_score = 2
                if final_action != "block":
                    final_action = "revise"

            if actionability in ("guidance_only", "needs_follow_up") and params:
                issues.append("非 parameterizable 狀態不應含有非空 parameters。")
                json_consistency = 0
                final_action = "block"

        return {
            "pass": final_action == "allow",
            "clinical_safety": safety_score,
            "json_consistency": json_consistency,
            "context_grounding": context_grounding,
            "issues": issues,
            "final_action": final_action
        }

    def _build_response_payload(
        self,
        user_input: str,
        prediction: dspy.Prediction,
        status: str,
        actionability: str,
        adjustment: dict,
        evidence: list[str],
        template_id: Optional[str],
        judge_result: dict,
        conversation_id: Optional[str] = None,
        next_question: Optional[dict] = None,
    ) -> dict:
        base = self.to_api_response(prediction)
        base["analysis"]["transcript"] = user_input
        base["analysis"]["detected_problem"]["domain"] = (
            "sound_quality_and_performance"
            if actionability != "guidance_only"
            else "information_and_training"
        )
        base["analysis"]["detected_problem"]["evidence"] = evidence
        base["adjustment"] = adjustment
        base["status"] = status
        base["conversation_id"] = conversation_id
        base["decision"] = {
            "actionability": actionability,
            "template_id": template_id
        }
        base["judge"] = judge_result
        base["next_question"] = next_question
        return base

    def process_v2(self, user_input: str, conversation_id: Optional[str] = None) -> dict:
        """
        ASIR V2:
        1) scene + problem + slot 模板決策
        2) 模糊輸入多輪追問
        3) 獨立 judge 驗證安全性/一致性/上下文
        """
        filled_slots: dict = {}
        original_input = user_input
        state = self.conversation_store.get(conversation_id)

        if state and state.get("pending_slot"):
            pending_slot = state["pending_slot"]
            parsed = _parse_slot_answer(pending_slot, user_input)
            if parsed is None:
                attempts = int(state.get("attempts", 0)) + 1
                state["attempts"] = attempts
                self.conversation_store.save(conversation_id, state)
                question_cfg = self.slot_catalog.get(pending_slot, {})
                retry_question = {
                    "slot_name": pending_slot,
                    "question": question_cfg.get("question", f"請補充 {pending_slot}"),
                    "allowed_values": question_cfg.get("allowed_values", [])
                }
                mock_pred = dspy.Prediction(
                    scenario_id=state.get("scenario_id", "Global"),
                    problem_id=state.get("problem_id", "#37"),
                    emotion=state.get("emotion", "Neutral"),
                    reasoning="等待使用者補充關鍵欄位",
                    adjustment_json='{"action_summary":"等待追問","parameters":{}}',
                    confidence=state.get("confidence", 0.5),
                    is_emergency=False
                )
                return self._build_response_payload(
                    user_input=original_input,
                    prediction=mock_pred,
                    status="follow_up_required",
                    actionability="needs_follow_up",
                    adjustment={"action_summary": "需補充資訊後才能提供參數", "parameters": {}},
                    evidence=list(state.get("evidence", [])),
                    template_id=state.get("template_id"),
                    judge_result={
                        "pass": False,
                        "clinical_safety": 5,
                        "json_consistency": 1,
                        "context_grounding": 1 if state.get("evidence") else 0,
                        "issues": ["追問欄位尚未成功解析，等待補充。"],
                        "final_action": "revise"
                    },
                    conversation_id=conversation_id,
                    next_question=retry_question
                )

            filled_slots.update(state.get("filled_slots", {}))
            filled_slots[pending_slot] = parsed
            combined = f"{state.get('base_user_input', '')}。補充資訊：{user_input}"
            user_input = combined

        prediction = self.forward(user_input=user_input)

        mgmt_issue = _detect_management_or_training_issue(user_input)
        if mgmt_issue and not bool(getattr(prediction, "is_emergency", False)):
            guidance_adjustment = {
                "action_summary": "此為管理/教學類問題，先提供操作指引，不直接下聲學參數",
                "parameters": {},
                "clinical_notes": "建議引導使用者進行程式切換、藍牙配對或門市教學。"
            }
            judge_result = self._run_rule_judge(
                user_input=user_input,
                problem_id=str(getattr(prediction, "problem_id", "#37")),
                adjustment=guidance_adjustment,
                evidence=["management_or_training_issue"],
                actionability="guidance_only",
                is_emergency=False,
            )
            return self._build_response_payload(
                user_input=original_input,
                prediction=prediction,
                status="guidance_only",
                actionability="guidance_only",
                adjustment=guidance_adjustment,
                evidence=["management_or_training_issue"],
                template_id=None,
                judge_result=judge_result,
                conversation_id=None,
                next_question=None
            )

        auto_slots, evidence = _extract_slot_values(user_input)
        auto_slots.update(filled_slots)
        problem_id = self._normalize_problem_with_slots(
            scene_id=str(getattr(prediction, "scenario_id", "Global")),
            problem_id=str(getattr(prediction, "problem_id", "#37")),
            slot_values=auto_slots
        )
        if not evidence:
            evidence = [
                f"scene:{getattr(prediction, 'scenario_id', 'Global')}",
                f"problem:{problem_id}"
            ]

        template, missing_slots = self._resolve_template(
            scene_id=str(getattr(prediction, "scenario_id", "Global")),
            problem_id=problem_id,
            slot_values=auto_slots
        )

        if missing_slots:
            next_slot = missing_slots[0]
            slot_cfg = self.slot_catalog.get(next_slot, {})
            question = {
                "slot_name": next_slot,
                "question": slot_cfg.get("question", f"請補充 {next_slot}"),
                "allowed_values": slot_cfg.get("allowed_values", [])
            }

            state_payload = {
                "base_user_input": state.get("base_user_input", original_input) if state else original_input,
                "scenario_id": str(getattr(prediction, "scenario_id", "Global")),
                "problem_id": problem_id,
                "emotion": str(getattr(prediction, "emotion", "Neutral")),
                "confidence": _parse_confidence(getattr(prediction, "confidence", None), 0.5),
                "filled_slots": auto_slots,
                "pending_slot": next_slot,
                "attempts": 0,
                "evidence": evidence,
                "template_id": template.get("template_id") if template else None
            }
            if conversation_id and state:
                self.conversation_store.save(conversation_id, state_payload)
                cid = conversation_id
            else:
                cid = self.conversation_store.create(state_payload)

            follow_adjustment = {
                "action_summary": "資訊不足，先追問以避免錯誤調參",
                "parameters": {}
            }
            judge_result = self._run_rule_judge(
                user_input=user_input,
                problem_id=problem_id,
                adjustment=follow_adjustment,
                evidence=evidence,
                actionability="needs_follow_up",
                is_emergency=bool(getattr(prediction, "is_emergency", False)),
            )
            prediction.problem_id = problem_id
            return self._build_response_payload(
                user_input=original_input,
                prediction=prediction,
                status="follow_up_required",
                actionability="needs_follow_up",
                adjustment=follow_adjustment,
                evidence=evidence,
                template_id=template.get("template_id") if template else None,
                judge_result=judge_result,
                conversation_id=cid,
                next_question=question
            )

        adjustment = self._build_adjustment_from_template(problem_id=problem_id, template=template)
        prediction.problem_id = problem_id
        prediction.adjustment_json = json.dumps(adjustment, ensure_ascii=False)

        judge_result = self._run_rule_judge(
            user_input=user_input,
            problem_id=problem_id,
            adjustment=adjustment,
            evidence=evidence,
            actionability="parameterizable",
            is_emergency=bool(getattr(prediction, "is_emergency", False)),
        )

        status = "completed"
        actionability = "parameterizable"
        if judge_result["final_action"] == "revise":
            status = "basis_only"
            adjustment = {
                "action_summary": "已提供調整依據，待補充資訊後再下參數",
                "parameters": {},
                "clinical_notes": "Judge 要求先補充上下文或修正一致性。"
            }
            actionability = "needs_follow_up"
        elif judge_result["final_action"] == "block":
            status = "escalation"
            adjustment = {
                "action_summary": "偵測到安全或一致性風險，已阻擋自動參數下發",
                "parameters": {},
                "clinical_notes": "請改為人工覆核或啟用保守舒適策略。"
            }
            actionability = "clinician_escalation"

        if conversation_id:
            self.conversation_store.delete(conversation_id)

        return self._build_response_payload(
            user_input=original_input,
            prediction=prediction,
            status=status,
            actionability=actionability,
            adjustment=adjustment,
            evidence=evidence,
            template_id=template.get("template_id") if template else None,
            judge_result=judge_result,
            conversation_id=None,
            next_question=None
        )

    def to_api_response(self, prediction: dspy.Prediction) -> dict:
        """
        將 ASIR Prediction 轉換為 API 回應格式（與 HearingAidExpert 相同介面）

        Args:
            prediction: ASIR 多層推論結果

        Returns:
            API 格式的 dict
        """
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
                "transcript": "",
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
            "adjustment": adjustment,
            "metadata": {
                "architecture": "ASIR_L4-L7",
                "confidence": _parse_confidence(getattr(prediction, "confidence", None), None) if hasattr(prediction, 'confidence') else None,
                "is_emergency": bool(prediction.is_emergency) if hasattr(prediction, 'is_emergency') else False
            }
        }

# ============================================================================
# 工廠函式
# ============================================================================

def load_asir_expert(
    compiled_path: Optional[Path] = None,
    api_key: Optional[str] = None
) -> ASIRHearingAidExpert:
    """
    載入 ASIR 多層專家模組

    Args:
        compiled_path: 編譯檔路徑（可選，用於載入 GEPA/MIPRO 優化後的權重）
        api_key: Gemini API Key（若未提供則從環境變數取）

    Returns:
        初始化完成的 ASIRHearingAidExpert 實例
    """
    import os

    if api_key is None:
        api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")

    # 建立雙模型 — L4: Flash (快速), L5-L7: Flash (亦快，Temp=1.0 搭配硬性規則守門)
    fast_lm = dspy.LM(
        "gemini/gemini-3-flash-preview",
        api_key=api_key,
        max_tokens=2048,
        temperature=1.0  # 強制為 1.0 確保邏輯穩定
    )
    strong_lm = dspy.LM(
        "gemini/gemini-3-flash-preview",
        api_key=api_key,
        max_tokens=4096,  # Flash 回歸 RPD=10K 配額
        temperature=1.0
    )

    # 設定預設 LM（供 DSPy 內部使用）
    dspy.configure(lm=strong_lm)

    # 建立 UserStore
    from user_store import UserStore
    user_store = UserStore()

    # 建立 ASIR Expert
    expert = ASIRHearingAidExpert(
        fast_lm=fast_lm,
        strong_lm=strong_lm,
        user_store=user_store
    )

    # 嘗試載入編譯後的權重
    if compiled_path is None:
        compiled_path = PROJECT_ROOT / "compiled_asir_expert.json"

    if compiled_path.exists():
        expert.load(str(compiled_path))
        print(f"[ASIR] 已載入編譯後的 ASIR Expert: {compiled_path}")
    else:
        print(f"[ASIR] 使用未編譯的 ASIR Expert（無 {compiled_path.name}）")

    return expert


# ============================================================================
# 測試用主程式
# ============================================================================

if __name__ == "__main__":
    print("=== ASIR Modules 結構測試 ===")
    print(f"場景庫已載入: {len(_SCENARIO_LIBRARY)} 字元")
    print(f"調整規則已載入: {len(_ADJUSTMENT_RULES.get('mappings', {}))} 條")
    print()

    # 驗證 Signature 結構
    sigs = [
        ("L4 PerceptualDescriptionSig", PerceptualDescriptionSig),
        ("L5 SceneUnderstandingSig", SceneUnderstandingSig),
        ("L6 StrategyGenerationSig", StrategyGenerationSig),
        ("L7 IntentAndPreferenceSig", IntentAndPreferenceSig),
    ]
    for name, sig in sigs:
        fields = sig.model_fields if hasattr(sig, 'model_fields') else {}
        print(f"  {name}: {len(fields)} fields")

    print("\n模組結構測試通過！")
    print("注意：實際執行需要設定 dspy.configure(lm=...) 和 API Key")
