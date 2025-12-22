import os
import json
import logging
import time
import google.generativeai as genai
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

genai.configure(api_key=API_KEY)

# Use gemini-2.5-flash-lite as requested
MODEL_NAME = "gemini-2.5-flash-lite" 
model = genai.GenerativeModel(
    MODEL_NAME,
    generation_config={"response_mime_type": "application/json"}
)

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
4. **Determine Adjustments**: Propose specific hearing aid parameter adjustments.
5. **Output JSON**: Return ONLY a valid JSON object.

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
    args = parser.parse_args()

    cache = load_cache() if not args.no_cache else {}
    
    # Filter Trainset
    if args.filter:
        active_trainset = [ex for ex in trainset if args.filter in ex.scenario_id or args.filter in ex.problem_id]
        logger.info(f"Filtering: '{args.filter}' (Found {len(active_trainset)} examples)")
    else:
        active_trainset = trainset

    if not active_trainset:
        logger.warning("No examples found matching the filter.")
        return

    logger.info(f"Starting Benchmark on {len(active_trainset)} examples...")
    
    passed_format = 0
    passed_logic = 0
    
    import time
    time.sleep(0.5) # Initial short delay

    for i, example in enumerate(active_trainset):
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
            logger.info(f"\n--- Test Case {i+1}: {expected_scenario} + {expected_problem} (⚡ Cache Hit) ---")
        else:
            time.sleep(2) # Reduced delay for non-cached items, rely on retry logic
            logger.info(f"\n--- Test Case {i+1}: {expected_scenario} + {expected_problem} (🌐 API Call) ---")
            
            # Retry loop for Rate Limiting
            max_retries = 3
            for attempt in range(max_retries):
                try:
                    response = model.generate_content([SYSTEM_PROMPT, f"User Input: {user_input}"])
                    response_text = response.text.strip()
                    
                    # Update Cache
                    cache[input_hash] = response_text
                    save_cache(cache)
                    
                    break # Success

                except Exception as e:
                    if "429" in str(e):
                        wait_time = 60 * (attempt + 1)
                        logger.warning(f"⚠️ Rate Limit Hit. Waiting {wait_time}s before retry ({attempt+1}/{max_retries})...")
                        time.sleep(wait_time)
                    else:
                        logger.error(f"API Error: {e}")
                        break
        
        if not response_text:
            continue

        # Validating Response
        try:
            # Clean JSON
            clean_text = response_text
            if clean_text.startswith("```json"):
                clean_text = clean_text[7:]
            if clean_text.endswith("```"):
                clean_text = clean_text[:-3]

            data = json.loads(clean_text)
            passed_format += 1
            
            # Logic Check
            detected_scenario = data.get("analysis", {}).get("detected_scenario", {}).get("id")
            detected_problem = data.get("analysis", {}).get("detected_problem", {}).get("id")
            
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