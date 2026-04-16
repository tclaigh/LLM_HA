# -*- coding: utf-8 -*-
"""
ASIR Persistent Store — 使用者偏好與場景歷史持久化

對應 ASIR 架構中的 Persistent Store 子系統：
- scene_history:   最近 N 個場景 ID，供 Layer 5 做連續性推理
- preferences:     使用者噪音容忍度、處理偏好等
- feedback_log:    回饋記錄，供 Layer 7 學習偏好漂移

設計為全域單一用戶模式（本地 JSON 檔）。
"""

import json
from pathlib import Path
from typing import Optional


# 預設偏好範本
DEFAULT_PREFERENCES = {
    "noise_tolerance": "medium",        # low / medium / high
    "processing_preference": "natural", # natural / balanced / maximal_clarity
    "comfort_priority": "balanced",     # comfort_first / balanced / clarity_first
    "known_situations": []              # 已知場景的歷史偏好
}

DEFAULT_PROFILE = {
    "preferences": DEFAULT_PREFERENCES.copy(),
    "scene_history": [],        # 最近 N 個場景 ID
    "feedback_log": [],         # 回饋紀錄 [{scene_id, feedback, timestamp}]
    "session_count": 0          # 使用次數
}


class UserStore:
    """
    ASIR Persistent Store — 跨請求保留使用者偏好與場景歷史

    用法：
        store = UserStore()
        profile = store.get_profile()
        store.update_scene("SC-02")
        store.update_preferences({"noise_tolerance": "low"})
        store.record_feedback("dissatisfied", "SC-02")
    """

    def __init__(self, store_path: Optional[str] = None, max_history: int = 10):
        """
        初始化 Persistent Store

        Args:
            store_path: JSON 檔路徑，預設為 voice_to_json_app/user_profile.json
            max_history: 場景歷史最大保留數量
        """
        if store_path is None:
            store_path = str(Path(__file__).resolve().parent / "user_profile.json")
        self.store_path = Path(store_path)
        self.max_history = max_history
        self._profile = self._load()

    def _load(self) -> dict:
        """從磁碟載入 profile，不存在則建立預設"""
        if self.store_path.exists():
            try:
                data = json.loads(self.store_path.read_text(encoding="utf-8"))
                # 確保所有必要欄位存在（向前相容）
                for key, default_val in DEFAULT_PROFILE.items():
                    if key not in data:
                        data[key] = default_val
                return data
            except (json.JSONDecodeError, Exception):
                pass
        return DEFAULT_PROFILE.copy()

    def _save(self):
        """將 profile 寫入磁碟"""
        self.store_path.write_text(
            json.dumps(self._profile, ensure_ascii=False, indent=2),
            encoding="utf-8"
        )

    def get_profile(self) -> dict:
        """
        取得完整格式化的 profile，供 ASIR Module 使用

        Returns:
            dict 包含：
            - preferences_json:   偏好 JSON 字串（供 L6/L7 InputField）
            - preferences_summary: 偏好摘要文字（供 L4 InputField）
            - scene_history:       最近場景歷史字串（供 L5 InputField）
            - feedback_summary:    回饋摘要（供 L7 InputField）
        """
        prefs = self._profile.get("preferences", DEFAULT_PREFERENCES)
        scenes = self._profile.get("scene_history", [])
        feedbacks = self._profile.get("feedback_log", [])

        # 偏好摘要（自然語言，讓 L4 能理解使用者特性）
        pref_summary_parts = []
        if prefs.get("noise_tolerance") == "low":
            pref_summary_parts.append("使用者對噪音敏感")
        elif prefs.get("noise_tolerance") == "high":
            pref_summary_parts.append("使用者對噪音容忍度較高")

        if prefs.get("processing_preference") == "natural":
            pref_summary_parts.append("偏好自然聲音")
        elif prefs.get("processing_preference") == "maximal_clarity":
            pref_summary_parts.append("偏好最大清晰度")

        if prefs.get("comfort_priority") == "comfort_first":
            pref_summary_parts.append("舒適度優先")

        if prefs.get("known_situations"):
            pref_summary_parts.append(
                f"歷史場景偏好: {', '.join(prefs['known_situations'][-3:])}"
            )

        preferences_summary = "；".join(pref_summary_parts) if pref_summary_parts else "預設偏好（首次使用）"

        # 場景歷史（最近 N 筆，供 L5 連續性推理）
        scene_history_str = " → ".join(scenes[-5:]) if scenes else "無歷史"

        # 回饋摘要（最近 3 筆）
        recent_feedbacks = feedbacks[-3:]
        feedback_parts = [
            f"{fb.get('scene_id', '?')}: {fb.get('feedback', '?')}"
            for fb in recent_feedbacks
        ]
        feedback_summary = " | ".join(feedback_parts) if feedback_parts else "無回饋"

        return {
            "preferences_json": json.dumps(prefs, ensure_ascii=False),
            "preferences_summary": preferences_summary,
            "scene_history": scene_history_str,
            "feedback_summary": feedback_summary,
        }

    def update_scene(self, scene_id: str):
        """記錄新的場景到歷史"""
        self._profile["scene_history"].append(scene_id)
        if len(self._profile["scene_history"]) > self.max_history:
            self._profile["scene_history"] = self._profile["scene_history"][-self.max_history:]
        self._profile["session_count"] += 1
        self._save()

    def update_preferences(self, new_prefs: dict):
        """
        更新偏好設定（合併式更新，不覆蓋未提供的欄位）

        Args:
            new_prefs: 要更新的偏好欄位（只需提供要變更的）
        """
        if isinstance(new_prefs, str):
            try:
                new_prefs = json.loads(new_prefs)
            except json.JSONDecodeError:
                return
        if isinstance(new_prefs, dict):
            self._profile["preferences"].update(new_prefs)
            self._save()

    def record_feedback(self, feedback: str, scene_id: str):
        """
        記錄使用者回饋

        Args:
            feedback: 回饋內容（如 "dissatisfied", "satisfied", 或自然語言）
            scene_id: 回饋發生時的場景 ID
        """
        from datetime import datetime
        self._profile["feedback_log"].append({
            "scene_id": scene_id,
            "feedback": feedback,
            "timestamp": datetime.now().isoformat()
        })
        # 最多保留 50 筆回饋
        if len(self._profile["feedback_log"]) > 50:
            self._profile["feedback_log"] = self._profile["feedback_log"][-50:]
        self._save()

    def reset(self):
        """重置為預設 profile"""
        self._profile = DEFAULT_PROFILE.copy()
        self._profile["preferences"] = DEFAULT_PREFERENCES.copy()
        self._save()


# ============================================================================
# 測試用主程式
# ============================================================================

if __name__ == "__main__":
    import tempfile
    import os

    # 使用臨時檔案測試
    tmp_path = os.path.join(tempfile.gettempdir(), "test_user_profile.json")
    store = UserStore(store_path=tmp_path)

    print("=== UserStore 單元測試 ===")

    # 測試 1: 初始 profile
    profile = store.get_profile()
    assert profile["scene_history"] == "無歷史", f"Expected '無歷史', got '{profile['scene_history']}'"
    # 預設 processing_preference=natural → 摘要包含「自然聲音」
    assert "自然聲音" in profile["preferences_summary"], f"Unexpected summary: {profile['preferences_summary']}"
    print("✅ 測試 1: 初始 profile 正確")

    # 測試 2: 場景歷史追加
    store.update_scene("SC-02")
    store.update_scene("SC-07")
    store.update_scene("SC-02")
    profile = store.get_profile()
    assert "SC-02" in profile["scene_history"]
    assert "SC-07" in profile["scene_history"]
    print(f"✅ 測試 2: 場景歷史 = {profile['scene_history']}")

    # 測試 3: 偏好更新
    store.update_preferences({"noise_tolerance": "low", "processing_preference": "maximal_clarity"})
    profile = store.get_profile()
    assert "噪音敏感" in profile["preferences_summary"]
    assert "最大清晰度" in profile["preferences_summary"]
    print(f"✅ 測試 3: 偏好摘要 = {profile['preferences_summary']}")

    # 測試 4: 回饋記錄
    store.record_feedback("dissatisfied", "SC-02")
    profile = store.get_profile()
    assert "SC-02: dissatisfied" in profile["feedback_summary"]
    print(f"✅ 測試 4: 回饋摘要 = {profile['feedback_summary']}")

    # 測試 5: 場景歷史上限
    for i in range(15):
        store.update_scene(f"SC-{i:02d}")
    profile = store.get_profile()
    assert len(store._profile["scene_history"]) <= store.max_history
    print(f"✅ 測試 5: 場景歷史上限 = {len(store._profile['scene_history'])} (max={store.max_history})")

    # 測試 6: preferences_json 可被正常 parse
    prefs = json.loads(profile["preferences_json"])
    assert prefs["noise_tolerance"] == "low"
    print(f"✅ 測試 6: preferences_json 可正常 parse")

    # 清理
    os.remove(tmp_path)
    print("\n=== 全部測試通過 ===")
