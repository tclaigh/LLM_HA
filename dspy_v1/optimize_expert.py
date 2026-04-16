# -*- coding: utf-8 -*-
"""
Optimize compiled_expert.json
1. Minify adjustment_json
2. Shorten action_summary and clinical_notes
"""
import json
import sys
from pathlib import Path

# 設定 Console 輸出為 UTF-8
if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')

# 精簡對照表 - 將冗長描述替換為簡短版
SUMMARY_MAP = {
    "最大化降噪並聚焦前方方向性": "最大化降噪，聚焦前方",
    "擴展麥克風拾音範圍至後方": "擴展拾音至後方",
    "緊急舒適模式：降低 MPO 與高音量增益": "緊急舒適：降低 MPO",
    "降低高頻增益以減少尖銳感": "降低高頻",
}

NOTES_MAP = {
    "適用於餐廳、派對等多說話者環境。若仍有困難，考慮遠端麥克風配件。": "適用吵雜環境，可配遠端麥克風。",
    "車內環境特殊，需平衡引擎噪音與後座語音。可考慮專用 Car Program。": "車內環境，可用 Car Program。",
    "適用於交通、工地等持續性噪音。安靜環境機械聲應用 #4。": "適用持續性噪音。",
    "新用戶適應期常見。2-4 週後可逐步恢復目標增益。": "新用戶適應期，2-4週後可恢復。",
    "符合 AAA 緊急舒適指引。若持續不適，建議重測 UCL (Uncomfortable Loudness Level)。": "AAA 舒適指引。若不適，重測 UCL。",
    "雙耳平衡應透過臨床雙耳響度平衡測試 (Binaural Loudness Balancing) 確定。": "需臨床雙耳平衡測試確定。",
    "常見於磗盤碰撞、關門聲。需確認 MPO 設定是否過高。": "確認 MPO 設定。",
}

def optimize():
    path = LEGACY_ROOT / 'compiled_expert.json'
    original_size = path.stat().st_size
    
    data = json.loads(path.read_text(encoding='utf-8'))
    demos = data['analyzer.predict']['demos']
    
    for demo in demos:
        # Parse adjustment_json
        try:
            adj = json.loads(demo['adjustment_json'])
        except:
            continue
            
        # Shorten action_summary
        if 'action_summary' in adj:
            for old, new in SUMMARY_MAP.items():
                if adj['action_summary'] == old:
                    adj['action_summary'] = new
                    break
        
        # Shorten clinical_notes
        if 'clinical_notes' in adj:
            for old, new in NOTES_MAP.items():
                if adj['clinical_notes'] == old:
                    adj['clinical_notes'] = new
                    break
        
        # Minify JSON (compact separators)
        demo['adjustment_json'] = json.dumps(adj, ensure_ascii=False, separators=(',', ':'))
        
        # Fix emotion for angry user
        if "我真的受夠了" in demo.get('user_input', ''):
            demo['emotion'] = "Angry"

    # Save optimized file
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    
    new_size = path.stat().st_size
    reduction = (1 - new_size / original_size) * 100
    print(f"優化完成！")
    print(f"  原始大小: {original_size:,} bytes")
    print(f"  優化後:   {new_size:,} bytes")
    print(f"  縮減:     {reduction:.1f}%")

if __name__ == "__main__":
    optimize()
LEGACY_ROOT = Path(__file__).resolve().parent
