import os
import json
import re
import logging
import time
from google import genai
from dotenv import load_dotenv
import sys
from types import ModuleType

# Mock dspy to avoid installing the package just for reading data
mock_dspy = ModuleType("dspy")
class Example:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)
    def with_inputs(self, *args):
        return self

mock_dspy.Example = Example
sys.modules["dspy"] = mock_dspy

from dspy_trainset import trainset

# Configure Logging
logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("Benchmark")

# Load Environment Variables from subfolder
dotenv_path = os.path.join("voice_to_json_app", ".env")
if os.path.exists(dotenv_path):
    load_dotenv(dotenv_path, override=True)
    logger.info(f"Loaded .env from {dotenv_path}")
else:
    logger.warning(f"Could not find .env at {dotenv_path}")

API_KEY = os.getenv("GEMINI_API_KEY")
if not API_KEY:
    logger.error("GEMINI_API_KEY not set. Exiting.")
    exit(1)

# Ensure GOOGLE_API_KEY is also set for SDK consistency
os.environ["GOOGLE_API_KEY"] = API_KEY



# Use gemini-2.5-flash (stable production model)
MODEL_NAME = "gemini-2.5-flash" 
# Client Initialization
client = genai.Client(api_key=API_KEY)

# Load Scenario Library
try:
    with open("dspy_scenario_library.md", "r", encoding="utf-8") as f:
        SCENARIO_LIBRARY_CONTENT = f.read()
except FileNotFoundError:
    logger.error("dspy_scenario_library.md not found.")
    exit(1)

# Construct System Prompt (Adapted for Text Input)
SYSTEM_PROMPT = f"""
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
        - Use **#2 (Loud sounds make them jump)** ONLY for SINGLE, SUDDEN loud events (horn, door slam, clap) that cause a STARTLE response. Keyword: "嚇一跳", "jump", "startle".
        - Use **#19 (Everything sounds too loud)** for PERSISTENT overall loudness discomfort, OR wide dynamic range issues ("忽大忽小", soft sounds inaudible but loud sounds uncomfortable). Keyword: "too loud", "uncomfortable", "discomfort".
        - KEY DIFFERENCE: #2 = "Sudden event, startle", #19 = "Overall too loud, persistent discomfort, dynamic range"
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
}} """

import argparse
import hashlib

CACHE_FILE = "benchmark_cache.json"

def load_cache():
    if os.path.exists(CACHE_FILE):
        try:
            with open(CACHE_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except:
            return {}
    return {}

def save_cache(cache):
    with open(CACHE_FILE, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False, indent=2)

def run_benchmark():
    # Parse CLI Arguments
    parser = argparse.ArgumentParser(description="Run Hearing Aid Benchmark")
    parser.add_argument("--filter", type=str, help="Filter by Scenario ID (e.g., SC-02) or Problem ID")
    parser.add_argument("--no-cache", action="store_true", help="Disable cache and force API calls")
    parser.add_argument("--delay", type=float, default=7.0, help="Delay in seconds between API calls (default: 7.0s for 10 RPM)")
    parser.add_argument("--start-index", type=int, default=0, help="Start from specific example index (1-based)")
    args = parser.parse_args()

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

    logger.info(f"Starting Benchmark on {len(active_trainset)} examples...")
    
    passed_format = 0
    passed_logic = 0
    
    import time
    time.sleep(0.5) # Initial short delay

    for i, example in enumerate(active_trainset):
        # Adjust index for display if we skipped some
        display_index = i + (args.start_index if args.start_index > 0 else 1) 
        if args.filter: display_index = i + 1 # Reset matching logic if filtering by string

        user_input = example.user_input
        expected_scenario = example.scenario_id
        expected_problem = example.problem_id
        
        # Generache Cache Key (Hash of user input)
        input_hash = hashlib.md5(user_input.encode('utf-8')).hexdigest()
        
        cached_response = cache.get(input_hash)
        response_text = ""
        is_cache_hit = False

        if cached_response and not args.no_cache:
            response_text = cached_response
            is_cache_hit = True
            logger.info(f"\n--- Test Case {display_index}: {expected_scenario} + {expected_problem} (⚡ Cache Hit) ---")
        else:
            time.sleep(args.delay) # Use configured delay
            logger.info(f"\n--- Test Case {display_index}: {expected_scenario} + {expected_problem} (🌐 API Call) ---")
            
            # Retry loop for Rate Limiting and Server Errors
            max_retries = 5
            for attempt in range(max_retries):
                try:
                    response = client.models.generate_content(
                        model=MODEL_NAME,
                        contents=[SYSTEM_PROMPT, f"User Input: {user_input}"],
                        config=genai.types.GenerateContentConfig(response_mime_type="application/json")
                    )
                    response_text = response.text.strip()
                    
                    # Update Cache
                    cache[input_hash] = response_text
                    save_cache(cache)
                    
                    break # Success

                except Exception as e:
                    error_str = str(e)
                    if "429" in error_str or "503" in error_str:
                        wait_time = 30 * (attempt + 1)
                        if "503" in error_str: wait_time += 10 # Add extra buffer for overload
                        logger.warning(f"⚠️ API issues ({error_str[:50]})... Waiting {wait_time}s before retry ({attempt+1}/{max_retries})...")
                        time.sleep(wait_time)
                    else:
                        logger.error(f"API Error: {e}")
                        break
        
        if not response_text:
            continue

        # Validating Response
        try:
            # Clean JSON using Regex
            json_match = re.search(r"```json\s*(\{.*?\})\s*```", response_text, re.DOTALL)
            if json_match:
                clean_text = json_match.group(1)
            else:
                 # Fallback
                start = response_text.find('{')
                end = response_text.rfind('}')
                if start != -1 and end != -1:
                    clean_text = response_text[start:end+1]
                else:
                    raise ValueError("No JSON found")

            data = json.loads(clean_text)
            passed_format += 1
            
            # Logic Check
            analysis = data.get("analysis", {})
            if isinstance(analysis, list):
                logger.warning(f"⚠️ 'analysis' is a list, taking first item if available. Data: {analysis}")
                analysis = analysis[0] if analysis else {}
            
            detected_scenario_obj = analysis.get("detected_scenario", {})
            detected_problem_obj = analysis.get("detected_problem", {})

            if isinstance(detected_scenario_obj, list):
                 detected_scenario_obj = detected_scenario_obj[0] if detected_scenario_obj else {}
            if isinstance(detected_problem_obj, list):
                 detected_problem_obj = detected_problem_obj[0] if detected_problem_obj else {}

            detected_scenario = detected_scenario_obj.get("id")
            detected_problem = detected_problem_obj.get("id")
            
            # Flexible matching
            scenario_match = expected_scenario in detected_scenario if detected_scenario else False
            problem_match = expected_problem in detected_problem if detected_problem else False
            
            if scenario_match and problem_match:
                passed_logic += 1
                logger.info("✅ Logic Match")
            else:
                logger.info(f"❌ Logic Mismatch: Exp({expected_scenario}, {expected_problem}) vs Act({detected_scenario}, {detected_problem})")
                
        except json.JSONDecodeError:
            logger.info("❌ JSON Parse Failed")
            logger.debug(response_text)

    logger.info("\n" + "="*30)
    logger.info("BENCHMARKS RESULTS")
    logger.info("="*30)
    logger.info(f"Total Examples: {len(active_trainset)}")
    logger.info(f"JSON Structure Validity: {passed_format}/{len(active_trainset)} ({passed_format/len(active_trainset)*100:.1f}%)" if len(active_trainset) > 0 else "N/A")
    logger.info(f"Scenario/Problem Accuracy: {passed_logic}/{len(active_trainset)} ({passed_logic/len(active_trainset)*100:.1f}%)" if len(active_trainset) > 0 else "N/A")
    
if __name__ == "__main__":
    run_benchmark()