# -*- coding: utf-8 -*-
"""
Benchmark Test for Hearing Aid Expert System

此腳本用於測試助聽器調整系統的準確率。
支持兩種模式：
1. Legacy Mode: 直接使用 Gemini API + System Prompt
2. DSPy Mode: 使用統一的 HearingAidExpert 模組 (推薦)
"""
import os
import json
import re
import logging
import time
import argparse
import hashlib
from dotenv import load_dotenv
import sys
from types import ModuleType
from pathlib import Path

# 1. 強制將輸出編碼設為 UTF-8 (解決 Windows cp950 問題)
if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')
if sys.stderr.encoding != 'utf-8':
    sys.stderr.reconfigure(encoding='utf-8')

# 2. 嘗試關閉 DSPy 的顏色與進度條 (如果 dspy 支援這些設定)
os.environ["DSPY_DISPLAY_PROGRESS"] = "False" 
os.environ["TQDM_DISABLE"] = "1"  # 關閉 tqdm 進度條

# Configure Logging
logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("Benchmark")

# Project Root
PROJECT_ROOT = Path(__file__).resolve().parent

# Mock dspy to avoid installing the package just for reading data
mock_dspy = ModuleType("dspy")
class Example:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)
    def with_inputs(self, *args):
        return self

mock_dspy.Example = Example
sys.modules["dspy"] = mock_dspy

# Load trainset or testset based on command line argument
import argparse
temp_parser = argparse.ArgumentParser(add_help=False)
temp_parser.add_argument("--testset", type=str, default=None, help="Path to external test set file")
temp_args, _ = temp_parser.parse_known_args()

if temp_args.testset:
    # Load external test set
    testset_path = Path(temp_args.testset)
    if not testset_path.is_absolute():
        testset_path = PROJECT_ROOT / testset_path
    
    if not testset_path.exists():
        logger.error(f"Test set file not found: {testset_path}")
        exit(1)
    
    # Import the test set dynamically
    import importlib.util
    spec = importlib.util.spec_from_file_location("testset_module", testset_path)
    testset_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(testset_module)
    trainset = testset_module.testset
    logger.info(f"Loaded external test set from {testset_path} ({len(trainset)} examples)")
else:
    # Load default trainset
    from dspy_trainset import trainset
    logger.info(f"Loaded default trainset ({len(trainset)} examples)")

# Load Environment Variables from subfolder
dotenv_path = PROJECT_ROOT / "voice_to_json_app" / ".env"
if dotenv_path.exists():
    load_dotenv(dotenv_path, override=True)
    logger.info(f"Loaded .env from {dotenv_path}")
else:
    logger.warning(f"Could not find .env at {dotenv_path}")

API_KEY = os.getenv("GEMINI_API_KEY")
if not API_KEY:
    API_KEY = os.getenv("GOOGLE_API_KEY")
if not API_KEY:
    logger.error("GEMINI_API_KEY or GOOGLE_API_KEY not set. Exiting.")
    exit(1)

# Ensure GOOGLE_API_KEY is also set for SDK consistency
os.environ["GOOGLE_API_KEY"] = API_KEY

# ============================================================================
# Legacy Mode: Direct Gemini API (for backwards compatibility)
# ============================================================================
from google import genai

MODEL_NAME = "gemini-2.5-flash"
client = genai.Client(api_key=API_KEY)

# Load Scenario Library
SCENARIO_LIBRARY_PATH = PROJECT_ROOT / "dspy_scenario_library.md"
try:
    SCENARIO_LIBRARY_CONTENT = SCENARIO_LIBRARY_PATH.read_text(encoding="utf-8")
except FileNotFoundError:
    logger.error("dspy_scenario_library.md not found.")
    exit(1)

# Legacy System Prompt (kept for reference, but no longer used in DSPy mode)
LEGACY_SYSTEM_PROMPT = f"""
You are an expert Audiologist AI Assistant. Your task is to analyze user text input regarding their hearing aid experience and convert it into a structured JSON format for parameter adjustment.

You have access to the following 'DSPy Scenario Library' which defines Common Sound Scenarios (CoSS) and Bennett's Problem List:

<DSPY_SCENARIO_LIBRARY>
{SCENARIO_LIBRARY_CONTENT}
</DSPY_SCENARIO_LIBRARY>

**Instructions:**
1. **Analyze Input**: Read the user's text input. Detect the user's emotion.
2. **Identify Context**: Identify the most likely 'Scenario ID' (e.g., SC-02).
3. **Identify Problem**: Identify the specific 'Bennett Problem ID' (e.g., #37).
    - **CRITICAL DISTINCTION**:
        - Use **#4 (Soft sounds too loud)** for QUIET ENVIRONMENTS where SOFT, CONTINUOUS mechanical sounds (clock ticking, fridge hum) are ANNOYING due to OVER-AMPLIFICATION. The issue is the GAIN for soft sounds is too high.
        - Use **#28 (Unwanted sounds)** for NON-SPEECH constant mechanical/environmental noise in MODERATE-TO-LOUD environments (e.g., fan, engine, road noise, wind, clicking) that MASKS speech or is INTRUSIVE.
        - KEY DIFFERENCE: #4 = "Too loud (soft sounds in quiet)", #28 = "Unwanted (covering speech or loud intrusive)"
        - Use **#37 (NOISY_ENV)** ONLY when the difficulty is specifically about *hearing speech* in a crowd/babble/social setting.
    - **Reverberation Handling**:
        - If the user mentions "echo" (回音) or "blur" (糊成一團) in LARGE SPACES (church, hall), classify as **#37** (Speech in Noise/Environmental degradation), NOT #5 (Specific person).
        - #5 is for individual voice characteristics (soft voice, accent), NOT environmental issues.
    - **Special Scenario**:
        - Use **"Global"** as scenario_id ONLY if the input is EXTREMELY SHORT AND highly negative emotion ("爛透了", "Terrible", "Awful", "Sucks"):
            - For Chinese: ≤ 10 characters
            - For English/other languages: ≤ 5 words
        - In such cases, ALWAYS map to #19 (Too Loud) to activate Emergency Comfort Mode, regardless of the literal complaint.
4. **Determine Adjustments**: Propose specific hearing aid parameter adjustments.

**Chain of Thought Analysis (REQUIRED):**
Before generating the JSON, you must output your reasoning process in a `<thinking>` block.
1. **Speaker Count Analysis**: Explicitly determine if the user is trying to listen to ONE specific person or MULTIPLE people/general group.
   - If ONE person in noise -> prioritize SC-02 (Narrow Directionality).
   - If GROUP in noise -> prioritize SC-07 (Split/Omni Directionality).
   - If CONFLICT scenario (e.g., "sound is sharp BUT can't hear in noise") -> Still identify PRIMARY scenario based on context clues (e.g., "對面朋友" = SC-02, "開會" = SC-06).
2. **Conflict Analysis**: Check if the user has competing needs (e.g. "Too sharp" but "Can't hear speech").
   - If CONFLICT detected: Propose a trade-off (e.g., lower gain at specific sharp frequencies but keep mid-frequencies for speech).

5. **Output JSON**: Return the JSON object AFTER the `<thinking>` block. The JSON should be wrapped in ```json ... ``` code block.

**JSON Structure:**
{{
  "analysis": {{
    "transcript": "User text",
    "emotion": "Detected emotion",
    "detected_scenario": {{ "id": "SC-XX", "description": "..." }},
    "detected_problem": {{ "id": "#XX", "description": "..." }}
  }},
  "adjustment": {{
    "action_summary": "Summary",
    "parameters": {{
      "key": "value"
    }}
  }}
}}"""

# ============================================================================
# DSPy Mode: Use Unified HearingAidExpert Module
# ============================================================================

def init_dspy_expert():
    """初始化 DSPy Expert Module (需要真正的 dspy 套件)"""
    try:
        # 重新載入真正的 dspy
        if "dspy" in sys.modules:
            del sys.modules["dspy"]
        import dspy
        
        # 設定 LM (增加 max_tokens 確保輸出完整)
        lm = dspy.LM("gemini/gemini-2.5-flash", api_key=API_KEY, max_tokens=4096)
        dspy.configure(lm=lm)
        
        # 載入統一模組
        sys.path.insert(0, str(PROJECT_ROOT / "voice_to_json_app"))
        from dspy_modules import HearingAidExpert, load_compiled_expert
        
        # 使用 load_compiled_expert 自動嘗試載入編譯後的權重
        expert = load_compiled_expert()
        logger.info("[DSPy] HearingAidExpert Module initialized successfully")
        return expert
    except ImportError as e:
        logger.warning(f"[DSPy] Could not initialize DSPy Expert: {e}")
        logger.warning("[DSPy] Falling back to Legacy API mode")
        return None

# ============================================================================
# Cache Management
# ============================================================================

CACHE_FILE = PROJECT_ROOT / "benchmark_cache.json"

def load_cache():
    if CACHE_FILE.exists():
        try:
            return json.loads(CACHE_FILE.read_text(encoding="utf-8"))
        except:
            return {}
    return {}

def save_cache(cache):
    CACHE_FILE.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")

# ============================================================================
# Benchmark Runner
# ============================================================================

def run_benchmark():
    parser = argparse.ArgumentParser(description="Run Hearing Aid Benchmark")
    parser.add_argument("--filter", type=str, help="Filter by Scenario ID (e.g., SC-02) or Problem ID")
    parser.add_argument("--no-cache", action="store_true", help="Disable cache and force API calls")
    parser.add_argument("--delay", type=float, default=0.1, help="Delay in seconds between API calls (default: 0.1s)")
    parser.add_argument("--start-index", type=int, default=0, help="Start from specific example index (1-based)")
    parser.add_argument("--mode", type=str, choices=["dspy", "legacy"], default="dspy",
                        help="Benchmark mode: 'dspy' (use unified module) or 'legacy' (direct API)")
    parser.add_argument("--testset", type=str, default=None,
                        help="Path to external test set file (e.g., dspy_testset.py)")
    args = parser.parse_args()

    # Initialize based on mode
    dspy_expert = None
    if args.mode == "dspy":
        logger.info("🔧 Initializing DSPy Mode...")
        dspy_expert = init_dspy_expert()
        if dspy_expert is None:
            logger.info("⚠️ DSPy initialization failed, switching to Legacy mode")
            args.mode = "legacy"
    
    if args.mode == "legacy":
        logger.info("🔧 Using Legacy API Mode")

    cache = load_cache() if not args.no_cache else {}
    
    # Filter Trainset
    if args.filter:
        active_trainset = [ex for ex in trainset if args.filter in ex.scenario_id or args.filter in ex.problem_id]
        logger.info(f"Filtering: '{args.filter}' (Found {len(active_trainset)} examples)")
    else:
        active_trainset = trainset

    if args.start_index > 1:
        start_idx = args.start_index - 1
        if start_idx < len(active_trainset):
            active_trainset = active_trainset[start_idx:]
            logger.info(f"Resuming from Test Case {args.start_index}...")
        else:
            logger.warning("Start index out of range.")
            return

    if not active_trainset:
        logger.warning("No examples found matching the filter.")
        return

    logger.info(f"Starting Benchmark on {len(active_trainset)} examples (Parallel Mode)...")
    
    passed_format = 0
    passed_logic = 0
    results = []

    import concurrent.futures

    def process_example(item):
        i, example = item
        display_index = i + (args.start_index if args.start_index > 0 else 1)
        if args.filter:
            display_index = i + 1

        user_input = example.user_input
        expected_scenario = example.scenario_id
        expected_problem = example.problem_id
        
        # Generate Cache Key
        cache_key = hashlib.md5(f"{args.mode}:{user_input}".encode('utf-8')).hexdigest()
        
        cached_response = cache.get(cache_key)
        response_data = None
        is_cache_hit = False

        if cached_response and not args.no_cache:
            response_data = cached_response
            is_cache_hit = True
            log_msg = f"Test Case {display_index}: {expected_scenario} + {expected_problem} (⚡ Cache Hit)"
        else:
            # No sleep needed for parallel execution on Tier 1
            log_msg = f"Test Case {display_index}: {expected_scenario} + {expected_problem} (🌐 API Call)"
            
            try:
                if args.mode == "dspy" and dspy_expert:
                    # DSPy Mode
                    prediction = dspy_expert(user_input=user_input)
                    response_data = {
                        "scenario_id": prediction.scenario_id,
                        "problem_id": prediction.problem_id,
                        "emotion": prediction.emotion,
                        "reasoning": prediction.reasoning,
                        "adjustment_json": prediction.adjustment_json
                    }
                else:
                    # Legacy Mode
                    response = client.models.generate_content(
                        model=MODEL_NAME,
                        contents=[LEGACY_SYSTEM_PROMPT, f"User Input: {user_input}"],
                        config=genai.types.GenerateContentConfig(response_mime_type="application/json")
                    )
                    response_text = response.text.strip()
                    
                    # Parse JSON
                    json_match = re.search(r"```json\s*(\{.*?\})\s*```", response_text, re.DOTALL)
                    if json_match:
                        clean_text = json_match.group(1)
                    else:
                        start = response_text.find('{')
                        end = response_text.rfind('}')
                        if start != -1 and end != -1:
                            clean_text = response_text[start:end+1]
                        else:
                            raise ValueError("No JSON found")
                    
                    parsed = json.loads(clean_text)
                    analysis = parsed.get("analysis", {})
                    if isinstance(analysis, list):
                        analysis = analysis[0] if analysis else {}
                    
                    detected_scenario_obj = analysis.get("detected_scenario", {})
                    detected_problem_obj = analysis.get("detected_problem", {})
                    if isinstance(detected_scenario_obj, list):
                        detected_scenario_obj = detected_scenario_obj[0] if detected_scenario_obj else {}
                    if isinstance(detected_problem_obj, list):
                        detected_problem_obj = detected_problem_obj[0] if detected_problem_obj else {}
                    
                    response_data = {
                        "scenario_id": detected_scenario_obj.get("id", ""),
                        "problem_id": detected_problem_obj.get("id", ""),
                        "emotion": analysis.get("emotion", ""),
                        "reasoning": "",
                        "adjustment_json": json.dumps(parsed.get("adjustment", {}), ensure_ascii=False)
                    }
                
                # Update Cache (Thread-safe update)
                cache[cache_key] = response_data

            except Exception as e:
                error_str = str(e)
                logger.error(f"Test Case {display_index} Failed: {error_str}")
                return (False, False, f"❌ Validation Failed: {error_str}")

        if not response_data:
             return (False, False, "❌ No Response Data")

        # Validate Response
        try:
            # Construct a mock Prediction object
            class MockPrediction:
                def __init__(self, data):
                    self.scenario_id = data.get("scenario_id", "")
                    self.problem_id = data.get("problem_id", "")
                    self.problem_id = str(self.problem_id) # Ensure string
            
            prediction = MockPrediction(response_data)
            
            # Use shared metric
            from dspy_metrics import assess_hearing_aid_response
            is_correct = assess_hearing_aid_response(example, prediction)
            
            result_msg = f"--- {log_msg} ---\n"
            if is_correct:
                result_msg += "✅ Logic Match"
            else:
                result_msg += f"❌ Logic Mismatch: Exp({expected_scenario}, {expected_problem}) vs Act({prediction.scenario_id}, {prediction.problem_id})"
            
            return (True, is_correct, result_msg)
                
        except Exception as e:
            return (True, False, f"❌ Validation Error: {e}")

    # Run in Parallel
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as executor:
        # Prepare items with index
        items = list(enumerate(active_trainset))
        future_to_item = {executor.submit(process_example, item): item for item in items}
        
        for future in concurrent.futures.as_completed(future_to_item):
            try:
                is_valid_format, is_correct_logic, msg = future.result()
                if is_valid_format:
                    passed_format += 1
                if is_correct_logic:
                    passed_logic += 1
                logger.info(msg)
            except Exception as exc:
                logger.error(f"Task generated an exception: {exc}")

    # Save cache once at the end
    save_cache(cache)

    logger.info("\n" + "="*30)
    logger.info("測試結果報告")
    logger.info("="*30)
    logger.info(f"模式: {args.mode.upper()}")
    logger.info(f"總範例數: {len(active_trainset)}")
    if len(active_trainset) > 0:
        logger.info(f"JSON 結構有效性: {passed_format}/{len(active_trainset)} ({passed_format/len(active_trainset)*100:.1f}%)")
        logger.info(f"場景/問題 準確率: {passed_logic}/{len(active_trainset)} ({passed_logic/len(active_trainset)*100:.1f}%)")

if __name__ == "__main__":
    run_benchmark()